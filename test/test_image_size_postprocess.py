from __future__ import annotations

import base64
import unittest
from io import BytesIO
from unittest.mock import patch

from PIL import Image

from services.protocol.conversation import (
    ConversationRequest,
    ImageOutput,
    ImageGenerationError,
    format_image_result,
    is_retryable_image_generation_error,
    normalize_native_image_size,
    parse_pixel_size,
    stream_image_outputs_with_pool,
)


def make_png(width: int, height: int) -> str:
    image = Image.new("RGB", (width, height), color=(32, 96, 160))
    output = BytesIO()
    image.save(output, format="PNG")
    return base64.b64encode(output.getvalue()).decode("ascii")


def image_size_from_b64(value: str) -> tuple[int, int]:
    with Image.open(BytesIO(base64.b64decode(value))) as image:
        return image.size


class NativeImageSizeTests(unittest.TestCase):
    def test_parse_pixel_size(self):
        self.assertEqual(parse_pixel_size("3840x2160"), (3840, 2160))
        self.assertEqual(parse_pixel_size("2160×3840"), (2160, 3840))
        self.assertIsNone(parse_pixel_size("16:9"))

    def test_normalize_native_image_size(self):
        self.assertEqual(normalize_native_image_size("3840x2160"), "3840x2160")
        self.assertEqual(normalize_native_image_size("2160×3840"), "2160x3840")
        self.assertEqual(normalize_native_image_size("16:9"), "2048x1152")
        self.assertEqual(normalize_native_image_size("auto"), "auto")

    def test_normalize_native_image_size_rejects_non_native_constraints(self):
        with self.assertRaises(ImageGenerationError):
            normalize_native_image_size("3841x2160")

    def test_format_image_result_does_not_resize_by_default(self):
        with patch("services.protocol.conversation.save_image_bytes", return_value="http://example.test/image.png"):
            result = format_image_result(
                [{"b64_json": make_png(320, 180)}],
                prompt="city skyline",
                response_format="b64_json",
                size="3840x2160",
            )

        self.assertEqual(image_size_from_b64(result["data"][0]["b64_json"]), (320, 180))

    def test_retryable_image_error_classification(self):
        self.assertTrue(is_retryable_image_generation_error(ImageGenerationError("response.failed")))
        self.assertFalse(is_retryable_image_generation_error(ImageGenerationError(
            "size edge length must be less than or equal to 3840px",
            status_code=400,
            error_type="invalid_request_error",
            code="invalid_size",
            param="size",
        )))

    def test_image_failover_retries_on_next_account(self):
        class FakeConfig:
            image_retry_attempts = 2
            image_retry_backoff_secs = 0

        class FakeAccountService:
            def __init__(self):
                self.marked = []

            def get_available_access_token(self, excluded_tokens=None):
                excluded = set(excluded_tokens or set())
                if "token-a" not in excluded:
                    return "token-a"
                if "token-b" not in excluded:
                    return "token-b"
                raise RuntimeError("no available image quota")

            def mark_image_result(self, token, success):
                self.marked.append((token, success))

            def remove_invalid_token(self, token, event):
                return False

        class FakeBackend:
            def __init__(self, access_token):
                self.access_token = access_token

        fake_accounts = FakeAccountService()

        def fake_stream(backend, request, index=1, total=1):
            if backend.access_token == "token-a":
                raise ImageGenerationError("response.failed")
            yield ImageOutput(
                kind="result",
                model=request.model,
                index=index,
                total=total,
                data=[{"url": "http://example.test/image.png"}],
            )

        with patch("services.protocol.conversation.config", FakeConfig()), \
                patch("services.protocol.conversation.account_service", fake_accounts), \
                patch("services.protocol.conversation.OpenAIBackendAPI", FakeBackend), \
                patch("services.protocol.conversation.stream_image_outputs", fake_stream):
            outputs = list(stream_image_outputs_with_pool(ConversationRequest(
                prompt="poster",
                model="gpt-image-2",
                n=1,
            )))

        self.assertEqual(outputs[-1].data[0]["url"], "http://example.test/image.png")
        self.assertEqual(fake_accounts.marked, [("token-a", False), ("token-b", True)])

    def test_image_failover_does_not_retry_invalid_size(self):
        class FakeConfig:
            image_retry_attempts = 2
            image_retry_backoff_secs = 0

        class FakeAccountService:
            def __init__(self):
                self.requests = 0
                self.marked = []

            def get_available_access_token(self, excluded_tokens=None):
                self.requests += 1
                return "token-a"

            def mark_image_result(self, token, success):
                self.marked.append((token, success))

            def remove_invalid_token(self, token, event):
                return False

        class FakeBackend:
            def __init__(self, access_token):
                self.access_token = access_token

        fake_accounts = FakeAccountService()

        with patch("services.protocol.conversation.config", FakeConfig()), \
                patch("services.protocol.conversation.account_service", fake_accounts), \
                patch("services.protocol.conversation.OpenAIBackendAPI", FakeBackend):
            with self.assertRaises(ImageGenerationError):
                list(stream_image_outputs_with_pool(ConversationRequest(
                    prompt="poster",
                    model="gpt-image-2",
                    n=1,
                    size="3841x2160",
                )))

        self.assertEqual(fake_accounts.requests, 0)
        self.assertEqual(fake_accounts.marked, [])


if __name__ == "__main__":
    unittest.main()

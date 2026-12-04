"""THOR Day 1 - tests for THOR/provider.py.

Concept: the provider is tested entirely offline. `urlopen` is mocked, so these
tests pin down the wire format, response parsing and retry policy without
spending tokens or needing credentials.

Design rules: no network, no third-party libraries, `time.sleep` always mocked.
"""
import io
import json
import os
import unittest
import urllib.error
from unittest import mock

from THOR import provider

URL = "https://example.test/m:generateContent"
KEY_ENV = {"THOR_API_KEY": "thor-secret", "GEMINI_API_KEY": "gemini-secret"}


def fake_response(payload: dict) -> mock.MagicMock:
    """Return a context-manager mock that behaves like urlopen's response."""
    resp = mock.MagicMock()
    resp.__enter__.return_value.read.return_value = json.dumps(payload).encode()
    return resp


def http_error(code: int, body: str = "boom") -> urllib.error.HTTPError:
    """Build an HTTPError with a readable body."""
    return urllib.error.HTTPError("u", code, "err", {}, io.BytesIO(body.encode()))


OK = {"candidates": [{"content": {"parts": [{"text": "hi"}]}}],
      "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 3}}


class ApiKeyTests(unittest.TestCase):
    def test_thor_key_takes_precedence(self):
        with mock.patch.dict(os.environ, KEY_ENV, clear=True):
            self.assertEqual(provider.api_key(), "thor-secret")

    def test_falls_back_to_gemini_key(self):
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "g"}, clear=True):
            self.assertEqual(provider.api_key(), "g")

    def test_missing_key_raises(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError) as ctx:
                provider.api_key()
            self.assertIn("THOR_API_KEY", str(ctx.exception))


class WireTests(unittest.TestCase):
    def test_user_message(self):
        self.assertEqual(provider._to_wire([{"role": "user", "text": "hey"}]),
                         [{"role": "user", "parts": [{"text": "hey"}]}])

    def test_assistant_message_with_ordered_calls_and_signature(self):
        msg = {"role": "assistant", "text": "rolling", "tool_calls": [
            {"name": "a", "args": {"x": 1}, "signature": "SIG=="},
            {"name": "b", "args": {}, "signature": None}]}
        parts = provider._to_wire([msg])[0]["parts"]
        self.assertEqual(provider._to_wire([msg])[0]["role"], "model")
        self.assertEqual(parts[0], {"text": "rolling"})
        self.assertEqual(parts[1], {"functionCall": {"name": "a", "args": {"x": 1}},
                                    "thoughtSignature": "SIG=="})
        self.assertEqual(parts[2], {"functionCall": {"name": "b", "args": {}}})

    def test_assistant_empty_text_has_no_text_part(self):
        msg = {"role": "assistant", "text": "", "tool_calls": [{"name": "a", "args": {}}]}
        self.assertEqual(len(provider._to_wire([msg])[0]["parts"]), 1)

    def test_tool_message(self):
        wire = provider._to_wire([{"role": "tool", "name": "roll", "text": "[4]"}])
        self.assertEqual(wire, [{"role": "user", "parts": [{"functionResponse": {
            "name": "roll", "response": {"result": "[4]"}}}]}])

    def test_signature_round_trip(self):
        data = {"candidates": [{"content": {"parts": [
            {"functionCall": {"name": "f", "args": {"n": 2}}, "thoughtSignature": "opaque/+=="}]}}]}
        reply = provider._parse(data)
        msg = {"role": "assistant", "text": reply["text"], "tool_calls": reply["tool_calls"]}
        part = provider._to_wire([msg])[0]["parts"][0]
        self.assertEqual(part["thoughtSignature"], "opaque/+==")


class ParseTests(unittest.TestCase):
    def test_text_concatenated_and_thoughts_skipped(self):
        data = {"candidates": [{"content": {"parts": [
            {"text": "secret plan", "thought": True}, {"text": "Hello "}, {"text": "world"}]}}]}
        self.assertEqual(provider._parse(data)["text"], "Hello world")

    def test_function_calls_parsed(self):
        data = {"candidates": [{"content": {"parts": [
            {"functionCall": {"name": "a", "args": {"k": 1}}, "thoughtSignature": "S"},
            {"functionCall": {"name": "b"}}]}}]}
        self.assertEqual(provider._parse(data)["tool_calls"], [
            {"name": "a", "args": {"k": 1}, "signature": "S"},
            {"name": "b", "args": {}, "signature": None}])

    def test_usage(self):
        self.assertEqual(provider._parse(OK)["usage"], {"input": 7, "output": 3})
        data = {"candidates": [{"content": {"parts": []}}]}
        self.assertEqual(provider._parse(data)["usage"], {"input": 0, "output": 0})

    def test_malformed_responses_raise(self):
        for bad in ({}, {"candidates": []}, {"candidates": [{"finishReason": "SAFETY"}]},
                    {"candidates": [{"content": {}}]}, []):
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                provider._parse(bad)


@mock.patch.dict(os.environ, KEY_ENV, clear=True)
@mock.patch("THOR.provider.time.sleep")
@mock.patch("THOR.provider.urllib.request.urlopen")
class PostTests(unittest.TestCase):
    def test_complete_builds_request(self, urlopen, sleep):
        urlopen.return_value = fake_response(OK)
        tool = {"schema": {"name": "t", "description": "d"}}
        out = provider.complete("m1", "sys", [{"role": "user", "text": "q"}], [tool])
        req = urlopen.call_args.args[0]
        body = json.loads(req.data)
        self.assertEqual(req.full_url, f"{provider.API_ROOT}/m1:generateContent")
        self.assertEqual(req.get_header("X-goog-api-key"), "thor-secret")
        self.assertEqual(req.get_header("Content-type"), "application/json")
        self.assertEqual(urlopen.call_args.kwargs["timeout"], 600)
        self.assertEqual(body["systemInstruction"], {"parts": [{"text": "sys"}]})
        self.assertEqual(body["generationConfig"], {"temperature": 0.4, "maxOutputTokens": 65536})
        self.assertEqual(body["tools"], [{"functionDeclarations": [tool["schema"]]}])
        self.assertEqual(out["text"], "hi")

    def test_no_tools_field_when_empty(self, urlopen, sleep):
        urlopen.return_value = fake_response(OK)
        provider.complete("m", "s", [{"role": "user", "text": "q"}], [])
        self.assertNotIn("tools", json.loads(urlopen.call_args.args[0].data))

    def test_retryable_codes_then_success(self, urlopen, sleep):
        for code in (429, 500, 502, 503):
            with self.subTest(code=code):
                urlopen.reset_mock(); sleep.reset_mock()
                urlopen.side_effect = [http_error(code), http_error(code), fake_response(OK)]
                self.assertEqual(provider._post(URL, {})["usageMetadata"]["promptTokenCount"], 7)
                self.assertEqual([c.args[0] for c in sleep.call_args_list], [2, 4])

    def test_retries_exhausted(self, urlopen, sleep):
        urlopen.side_effect = http_error(503, "overloaded")
        with self.assertRaises(RuntimeError) as ctx:
            provider._post(URL, {}, retries=5)
        self.assertEqual(urlopen.call_count, 6)  # initial request + five retries
        self.assertIn("503", str(ctx.exception))

    def test_non_retryable_error(self, urlopen, sleep):
        urlopen.side_effect = http_error(400, "x" * 1000)
        with self.assertRaises(RuntimeError) as ctx:
            provider._post(URL, {})
        msg = str(ctx.exception)
        self.assertIn("400", msg)
        self.assertIn("x" * 400, msg)
        self.assertNotIn("x" * 401, msg)
        self.assertNotIn("thor-secret", msg)
        self.assertEqual(urlopen.call_count, 1)
        sleep.assert_not_called()

    def test_url_error_and_timeout_retried(self, urlopen, sleep):
        urlopen.side_effect = [urllib.error.URLError("dns"), TimeoutError(), fake_response(OK)]
        provider._post(URL, {})
        self.assertEqual(urlopen.call_count, 3)
        urlopen.reset_mock()
        urlopen.side_effect = urllib.error.URLError("down")
        with self.assertRaises(RuntimeError) as ctx:
            provider._post(URL, {}, retries=2)
        self.assertEqual(urlopen.call_count, 3)
        self.assertNotIn("thor-secret", str(ctx.exception))

    def test_nvidia_request_and_response(self, urlopen, sleep):
        urlopen.return_value = fake_response({
            "choices": [{"message": {"content": None, "tool_calls": [
                {"id": "x", "function": {"name": "t", "arguments": '{"n": 1}'}}]}}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 4}})
        history = [{"role": "assistant", "text": "", "tool_calls": [{"name": "t", "args": {}}]},
                   {"role": "tool", "name": "t", "text": "ok"}]
        tool = {"schema": {"name": "t", "parameters": {
            "type": "OBJECT", "properties": {"n": {"type": "INTEGER"}}}}}
        out = provider.complete("vendor/m", "sys", history, [tool])
        req = urlopen.call_args.args[0]
        body = json.loads(req.data)
        self.assertEqual(req.full_url, provider.NVIDIA_URL)
        self.assertEqual(req.get_header("Authorization"), "Bearer thor-secret")
        self.assertIsNone(req.get_header("X-goog-api-key"))
        self.assertEqual(body["messages"][1]["tool_calls"][0]["id"],
                         body["messages"][2]["tool_call_id"])
        params = body["tools"][0]["function"]["parameters"]
        self.assertEqual(params["properties"]["n"]["type"], "integer")
        self.assertEqual(out["tool_calls"], [{"name": "t", "args": {"n": 1}, "signature": None}])
        self.assertEqual(out["usage"], {"input": 9, "output": 4})


if __name__ == "__main__":
    unittest.main()

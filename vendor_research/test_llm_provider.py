import json
import unittest
from unittest.mock import patch
import urllib.error

from vendor_research.llm_provider import (
    LLMError, OpenAICompatibleClient, OpenAICompatibleConfig
)

class FakeResponse:
    def __init__(self, payload): self.payload = json.dumps(payload).encode()
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def read(self, limit): return self.payload[:limit]

class ProviderTests(unittest.TestCase):
    def config(self, **kw):
        values = dict(base_url="https://api.provider.test/v1", model="ember-test")
        values.update(kw)
        return OpenAICompatibleConfig(**values)

    def test_env_configuration_and_secret_header(self):
        payload = {"choices":[{"message":{"content":"NEXUS answer"}}]}
        with patch("urllib.request.urlopen", return_value=FakeResponse(payload)) as call:
            client = OpenAICompatibleClient(api_key="secret", config=self.config())
            answer = client.generate("hello", system="careful", max_output_tokens=77)
        self.assertEqual(answer, "NEXUS answer")
        req = call.call_args.args[0]
        self.assertEqual(req.full_url, "https://api.provider.test/v1/chat/completions")
        self.assertEqual(req.get_header("Authorization"), "Bearer secret")
        sent = json.loads(req.data)
        self.assertEqual(sent["model"], "ember-test")
        self.assertEqual(sent["max_tokens"], 77)
        self.assertEqual([m["role"] for m in sent["messages"]], ["system","user"])

    def test_missing_endpoint_or_model_requires_official_configuration(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(LLMError): OpenAICompatibleClient(api_key="x")

    def test_missing_key_is_reported(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(LLMError, "EMBER_API_KEY"):
                OpenAICompatibleClient(config=self.config())

    def test_only_https_endpoints(self):
        with self.assertRaises(ValueError):
            self.config(base_url="http://insecure.test/v1")

    def test_prompt_and_output_limits(self):
        cfg = self.config(max_prompt_chars=4, max_output_tokens=10)
        client = OpenAICompatibleClient(api_key="x", config=cfg)
        with self.assertRaises(ValueError): client.generate("too long")
        with self.assertRaises(ValueError): client.generate("ok", max_output_tokens=11)

    def test_http_error_does_not_leak_key(self):
        err = urllib.error.HTTPError("https://api.provider.test",401,"no",None,None)
        with patch("urllib.request.urlopen", side_effect=err):
            client = OpenAICompatibleClient(api_key="secret",config=self.config())
            with self.assertRaises(LLMError) as caught: client.generate("hello")
        self.assertNotIn("secret",str(caught.exception))
        self.assertIn("401",str(caught.exception))

    def test_bad_response_is_rejected(self):
        with patch("urllib.request.urlopen", return_value=FakeResponse({"unexpected":[]})):
            client=OpenAICompatibleClient(api_key="x",config=self.config())
            with self.assertRaises(LLMError): client.generate("hello")

if __name__ == "__main__": unittest.main()

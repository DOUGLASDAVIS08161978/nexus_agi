import unittest

from omega_codegen_v2.providers.provider_router import (
    ProviderConfigurationError,
    available_providers,
    build_provider_config,
    redact_config,
)


class ProviderRouterTests(unittest.TestCase):
    def test_lists_only_fully_configured_providers(self):
        env = {"GROQ_API_KEY": "secret", "OMEGA_GROQ_MODEL": "model-a",
               "OPENAI_API_KEY": "secret-only"}
        self.assertEqual(available_providers(env), ["groq"])

    def test_builds_groq_config_from_allowlisted_endpoint(self):
        cfg = build_provider_config("GROQ", {
            "GROQ_API_KEY": "test-secret", "OMEGA_GROQ_MODEL": "llama-test"
        })
        self.assertEqual(cfg["base_url"], "https://api.groq.com/openai/v1")
        self.assertEqual(cfg["model"], "llama-test")
        self.assertEqual(cfg["api_key"], "test-secret")

    def test_rejects_unknown_provider_and_missing_key(self):
        with self.assertRaises(ProviderConfigurationError):
            build_provider_config("custom", {})
        with self.assertRaises(ProviderConfigurationError):
            build_provider_config("openai", {"OMEGA_OPENAI_MODEL": "x"})

    def test_redaction_never_returns_secret(self):
        safe = redact_config({"provider": "groq", "api_key": "secret", "model": "x"})
        self.assertEqual(safe["api_key"], "[REDACTED]")
        self.assertNotIn("secret", repr(safe))


if __name__ == "__main__":
    unittest.main()

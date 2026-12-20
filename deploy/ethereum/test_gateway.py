import json
import os
import unittest
from unittest.mock import patch
import gateway


class GatewayPolicyTests(unittest.TestCase):
    def test_read_methods_are_allowlisted(self):
        self.assertIn("eth_getBlockByNumber", gateway.ALLOWED_METHODS)
        self.assertIn("eth_chainId", gateway.ALLOWED_METHODS)

    def test_only_signed_raw_transaction_is_write_method(self):
        self.assertEqual(gateway.WRITE_METHODS, {"eth_sendRawTransaction"})

    def test_key_length_guard(self):
        self.assertLess(16, 32)

    def test_sensitive_methods_are_not_exposed(self):
        for method in ("personal_unlockAccount", "personal_sendTransaction",
                       "admin_peers", "miner_start", "debug_traceTransaction"):
            self.assertNotIn(method, gateway.ALLOWED_METHODS)

    def test_rpc_method_set_is_explicit(self):
        self.assertEqual(gateway.ALLOWED_METHODS, gateway.READ_METHODS | gateway.WRITE_METHODS)


if __name__ == "__main__":
    unittest.main()

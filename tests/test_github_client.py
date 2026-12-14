"""Unit tests for the quota logic of src/github_client.py (no network access needed)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from github_client import retry_decision  # noqa: E402

NOW = 1_000_000.0


class TestRetryDecision(unittest.TestCase):

    def test_primary_limit_waits_until_reset(self):
        headers = {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": str(NOW + 600)}
        self.assertEqual(retry_decision(403, headers, "API rate limit exceeded", 0, NOW),
                         ("wait_reset", NOW + 600))

    def test_primary_limit_with_429(self):
        headers = {"x-ratelimit-remaining": "0", "x-ratelimit-reset": str(NOW + 30)}
        self.assertEqual(retry_decision(429, headers, "", 0, NOW)[0], "wait_reset")

    def test_secondary_limit_honours_retry_after(self):
        action, seconds = retry_decision(403, {"Retry-After": "20", "X-RateLimit-Remaining": "4000"},
                                         "You have exceeded a secondary rate limit", 0, NOW)
        self.assertEqual(action, "wait")
        self.assertGreaterEqual(seconds, 20)

    def test_secondary_limit_without_hint_backs_off_exponentially(self):
        first = retry_decision(403, {"X-RateLimit-Remaining": "100"}, "secondary rate limit", 0, NOW)
        second = retry_decision(403, {"X-RateLimit-Remaining": "100"}, "secondary rate limit", 1, NOW)
        self.assertEqual(first[0], "wait")
        self.assertGreater(second[1], first[1])

    def test_backoff_is_capped(self):
        self.assertLessEqual(retry_decision(429, {}, "", 20, NOW)[1], 900)

    def test_permission_error_is_not_retried(self):
        # The case Ziyad's version handled and ours did not: 403 with budget left = permission problem.
        headers = {"X-RateLimit-Remaining": "4999"}
        self.assertEqual(retry_decision(403, headers, '{"message": "Resource not accessible by integration"}', 0, NOW),
                         ("fail", 0))

    def test_server_error_is_retried(self):
        action, seconds = retry_decision(502, {}, "Bad Gateway", 0, NOW)
        self.assertEqual(action, "wait")
        self.assertGreater(seconds, 0)

    def test_client_errors_are_not_retried(self):
        for status in (401, 404, 422):
            self.assertEqual(retry_decision(status, {}, "", 0, NOW)[0], "fail", status)

    def test_headers_are_case_insensitive(self):
        a = retry_decision(403, {"X-RATELIMIT-REMAINING": "0", "X-RATELIMIT-RESET": "5"}, "", 0, NOW)
        b = retry_decision(403, {"x-ratelimit-remaining": "0", "x-ratelimit-reset": "5"}, "", 0, NOW)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()

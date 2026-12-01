import unittest

from src.core.login_throttle import (
    BASE_LOCKOUT_SECONDS,
    FORGET_AFTER_SECONDS,
    FREE_ATTEMPTS,
    MAX_LOCKOUT_SECONDS,
    LoginThrottle,
)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class TestLoginThrottle(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = Clock()
        self.throttle = LoginThrottle(self.clock)

    def fail(self, times: int, key: str = "ip:1") -> None:
        for _ in range(times):
            self.throttle.record_failure([key])

    def test_free_attempts_do_not_lock(self) -> None:
        self.fail(FREE_ATTEMPTS)
        self.assertEqual(self.throttle.retry_after(["ip:1"]), 0)

    def test_the_next_failure_locks_then_backs_off(self) -> None:
        self.fail(FREE_ATTEMPTS + 1)
        self.assertEqual(
            self.throttle.retry_after(["ip:1"]), int(BASE_LOCKOUT_SECONDS) + 1
        )
        self.clock.now += BASE_LOCKOUT_SECONDS + 1
        self.assertEqual(self.throttle.retry_after(["ip:1"]), 0)
        self.fail(1)
        self.assertEqual(
            self.throttle.retry_after(["ip:1"]), int(BASE_LOCKOUT_SECONDS * 2) + 1
        )

    def test_lockout_is_capped(self) -> None:
        self.fail(FREE_ATTEMPTS + 30)
        self.assertEqual(
            self.throttle.retry_after(["ip:1"]), int(MAX_LOCKOUT_SECONDS) + 1
        )

    def test_success_clears_the_key(self) -> None:
        self.fail(FREE_ATTEMPTS + 1)
        self.throttle.record_success(["ip:1"])
        self.assertEqual(self.throttle.retry_after(["ip:1"]), 0)
        self.fail(FREE_ATTEMPTS)
        self.assertEqual(self.throttle.retry_after(["ip:1"]), 0)

    def test_keys_are_independent_and_the_longest_wait_wins(self) -> None:
        self.fail(FREE_ATTEMPTS + 1, "ip:1")
        self.assertEqual(self.throttle.retry_after(["ip:2"]), 0)
        self.assertGreater(self.throttle.retry_after(["ip:2", "ip:1"]), 0)

    def test_a_quiet_period_forgets_old_failures(self) -> None:
        self.fail(FREE_ATTEMPTS)
        self.clock.now += FORGET_AFTER_SECONDS
        self.fail(1)
        self.assertEqual(self.throttle.retry_after(["ip:1"]), 0)


if __name__ == "__main__":
    unittest.main()

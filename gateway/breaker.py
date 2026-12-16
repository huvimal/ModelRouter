"""Circuit breaker: stop calling a target that keeps failing, then let one request test it."""
from __future__ import annotations

import time


class Breaker:
    def __init__(self, failures: int, seconds: float, clock=time.monotonic):
        self.limit, self.seconds, self.clock = failures, seconds, clock
        self.failures, self.opened_at, self.testing = 0, None, False

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "half-open" if self.clock() - self.opened_at >= self.seconds else "open"

    def allow(self) -> bool:
        """Call once before each attempt. In the half-open state only one caller gets through."""
        state = self.state
        if state == "half-open" and not self.testing:
            self.testing = True
            return True
        return state == "closed"

    def success(self):
        self.failures, self.opened_at, self.testing = 0, None, False

    def failure(self):
        self.failures += 1
        if self.testing or self.failures >= self.limit:
            self.opened_at = self.clock()
        self.testing = False

    def cancel(self):
        """The attempt ended without saying anything about the target's health."""
        self.testing = False

"""Process-local rolling request budgets for the optional paid AI provider."""
import os
from collections import deque
from threading import Lock
from time import monotonic


class RequestBudget:
    def __init__(self, clock=monotonic):
        self.clock = clock
        self.attempts = deque()
        self.lock = Lock()

    def reserve(self, per_minute, per_day):
        if not 0 <= per_minute <= 1000 or not 0 <= per_day <= 100000:
            raise ValueError("Invalid provider request budget")
        with self.lock:
            now = self.clock()
            while self.attempts and self.attempts[0] <= now - 86400:
                self.attempts.popleft()
            if len(self.attempts) >= per_day:
                return False
            if sum(t > now - 60 for t in reversed(self.attempts)) >= per_minute:
                return False
            self.attempts.append(now)
            return True


provider_budget = RequestBudget()


def reserve_provider_request():
    return provider_budget.reserve(
        int(os.getenv("GEMINI_REQUESTS_PER_MINUTE", "10")),
        int(os.getenv("GEMINI_REQUESTS_PER_DAY", "100")),
    )

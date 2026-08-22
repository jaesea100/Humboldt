"""Shared DeepSeek cost meter for the extraction passes (pass1/2/3).

Captures real cache-aware usage from response.usage so the pipeline reports a
MEASURED dollar cost instead of an assumed one — same mechanism validated for the
ingest relevance filter (PLAN_relevance_filter_cost_test_2026-07-04.md). Pricing is
deepseek-chat / deepseek-v4-flash non-thinking as of 2026-07-04:
cache-hit $0.0028/M, cache-miss $0.14/M, output $0.28/M.
"""

import threading

_CACHE_HIT_USD_PER_M = 0.0028
_CACHE_MISS_USD_PER_M = 0.14
_OUTPUT_USD_PER_M = 0.28


class CostMeter:
    def __init__(self):
        self.hit = 0
        self.miss = 0
        self.comp = 0
        self.calls = 0
        # Thread-safe: passes may call record() from concurrent workers, and undercounting
        # spend (lost += updates) would be a budget-safety bug, so the accumulate is locked.
        self._lock = threading.Lock()

    def record(self, response):
        """Accumulate one chat.completions response's usage. Safe if usage is absent."""
        u = getattr(response, "usage", None)
        if not u:
            return
        hit = getattr(u, "prompt_cache_hit_tokens", 0) or 0
        miss = getattr(u, "prompt_cache_miss_tokens", 0) or 0
        comp = getattr(u, "completion_tokens", 0) or 0
        with self._lock:
            self.hit += hit
            self.miss += miss
            self.comp += comp
            self.calls += 1

    @property
    def cost(self):
        return (self.hit * _CACHE_HIT_USD_PER_M
                + self.miss * _CACHE_MISS_USD_PER_M
                + self.comp * _OUTPUT_USD_PER_M) / 1e6

    def summary(self, label="DeepSeek"):
        tot_in = self.hit + self.miss
        ratio = self.hit / tot_in if tot_in else 0.0
        per_call = self.cost / self.calls if self.calls else 0.0
        return (f"{label} cost: ${self.cost:.4f} over {self.calls} calls "
                f"(${per_call:.6f}/call) | cache-hit {ratio:.0%} | "
                f"{self.hit} hit / {self.miss} miss / {self.comp} out tok")

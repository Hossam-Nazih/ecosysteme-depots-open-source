"""
Quota-aware GitHub API client.

GitHub limits (authenticated, personal access token):
  * REST "core"   : 5,000 requests / hour
  * REST "search" : 30 requests / minute, max 1,000 results per query
  * GraphQL       : 5,000 points / hour (a query's cost depends on its size)

What this client does about it:
  1. Reads the rate-limit headers / fields returned by EVERY call and sleeps
     until the reset time when the remaining budget is exhausted.
  2. Spaces search calls (>= 2.1 s apart) to stay under 30/min.
  3. Retries transient errors (5xx, timeouts, secondary rate limits) with
     exponential backoff, honouring the Retry-After header. A 403 that is a
     permission error (not a rate limit) stops immediately instead of being
     retried; see retry_decision(), which is unit-tested in tests/.
  4. Supports several tokens (one per team member): when one token is
     exhausted it switches to the other instead of sleeping.
  5. Logs each call (endpoint, status, remaining quota) to the database so
     the report can describe the real cost of the collection.
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timezone

import requests

import config


RATE_LIMIT_WORDS = ("rate limit", "abuse detection", "secondary rate")


def retry_decision(status: int, headers, body: str, attempt: int, now: float | None = None):
    """
    Decide what to do with a failed (non-200) response. Pure function -> unit-tested.

    Returns (action, value):
      ("wait_reset", epoch) primary quota exhausted: no budget until the reset time `epoch`
      ("wait", seconds)     secondary limit or server error: sleep, then retry
      ("fail", 0)           retrying cannot help (permission denied, not found, bad query)

    Why it matters: GitHub answers 403 BOTH for "rate limited" and for "permission denied".
    Only the first one should be retried; retrying the second just wastes time.
    """
    now = time.time() if now is None else now
    h = {str(k).lower(): str(v) for k, v in dict(headers).items()}
    remaining, retry_after = h.get("x-ratelimit-remaining"), h.get("retry-after")
    text = (body or "").lower()

    if status in (403, 429):
        if remaining == "0":                                    # primary limit
            return "wait_reset", float(h.get("x-ratelimit-reset", now + 60))
        if retry_after is not None:                             # secondary limit with explicit wait
            return "wait", max(1.0, float(retry_after) + 1)
        if status == 429 or any(w in text for w in RATE_LIMIT_WORDS):
            return "wait", min(60.0 * 2 ** attempt, 900.0)      # secondary limit, no hint: back off
        return "fail", 0                                        # 403 = permission problem
    if status >= 500:                                           # GitHub-side error: transient
        return "wait", min(5.0 * 2 ** attempt, 300.0)
    return "fail", 0                                            # 401, 404, 422, ...


class RateLimitedClient:
    def __init__(self, tokens: list[str], logger=None):
        self.tokens = [t for t in tokens if t] or [None]   # None = unauthenticated
        self.idx = 0
        self.logger = logger                                # callable(dict) or None
        self.session = requests.Session()
        self.session.headers.update({
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "emsi-datamining-ecosystem-study",
        })
        self._last_search = 0.0
        # reset timestamps per (token index, resource) once a budget hits 0
        self._exhausted_until: dict[tuple[int, str], float] = {}

    # ------------------------------------------------------------ helpers
    @classmethod
    def from_env(cls, logger=None) -> "RateLimitedClient":
        raw = os.getenv("GITHUB_TOKENS") or os.getenv("GITHUB_TOKEN") or ""
        return cls([t.strip() for t in raw.split(",")], logger=logger)

    @property
    def authenticated(self) -> bool:
        return self.tokens[self.idx] is not None

    def _headers(self) -> dict:
        tok = self.tokens[self.idx]
        return {"Authorization": f"Bearer {tok}"} if tok else {}

    def _log(self, **row):
        if self.logger:
            row["ts"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            row["token_idx"] = self.idx
            self.logger(row)

    def _wait_for_budget(self, resource: str):
        """Pick a token that still has budget for `resource`, or sleep until one resets."""
        now = time.time()
        for _ in range(len(self.tokens)):
            until = self._exhausted_until.get((self.idx, resource), 0)
            if until <= now:
                return
            self.idx = (self.idx + 1) % len(self.tokens)
        # every token is exhausted -> sleep until the earliest reset
        wake = min(self._exhausted_until[(i, resource)] for i in range(len(self.tokens)))
        delay = max(0, wake - now) + 2
        print(f"  [quota] all tokens exhausted for '{resource}', sleeping {delay/60:.1f} min "
              f"(until {datetime.fromtimestamp(wake).strftime('%H:%M:%S')})")
        time.sleep(delay)

    def _mark_exhausted(self, resource: str, reset_epoch: float):
        self._exhausted_until[(self.idx, resource)] = reset_epoch
        if len(self.tokens) > 1:
            self.idx = (self.idx + 1) % len(self.tokens)

    # ---------------------------------------------------------------- REST
    def rest_get(self, path: str, params: dict | None = None, resource: str = "core") -> dict:
        url = path if path.startswith("http") else f"{config.REST_URL}{path}"
        backoff = 5
        for attempt in range(8):
            self._wait_for_budget(resource)
            if resource == "search":
                gap = config.SEARCH_MIN_INTERVAL if self.authenticated else 6.5  # 10/min anonymous
                wait = self._last_search + gap - time.time()
                if wait > 0:
                    time.sleep(wait)
                self._last_search = time.time()
            try:
                r = self.session.get(url, params=params, headers=self._headers(), timeout=30)
            except requests.RequestException as e:
                print(f"  [net] {e!r} -> retry in {backoff}s")
                time.sleep(backoff); backoff = min(backoff * 2, 300)
                continue

            remaining = int(r.headers.get("X-RateLimit-Remaining", -1))
            reset = float(r.headers.get("X-RateLimit-Reset", time.time() + 60))
            self._log(api="rest", resource=resource, endpoint=path, status=r.status_code,
                      remaining=remaining, reset_at=int(reset), cost=1)

            if r.status_code == 200:
                if remaining == 0:
                    self._mark_exhausted(resource, reset)
                return r.json()

            if self._handle_error(r, resource, attempt, f"{url} {params or ''}"):
                continue
        raise RuntimeError(f"giving up on {url} after repeated failures")

    def _handle_error(self, r, resource: str, attempt: int, what: str) -> bool:
        """Apply retry_decision() to a failed response: wait and return True (= retry), or raise."""
        action, value = retry_decision(r.status_code, r.headers, r.text, attempt)
        if action == "wait_reset":                     # primary limit: budget is empty until `value`
            self._mark_exhausted(resource, value)
            return True
        if action == "wait":                           # secondary limit or server error
            print(f"  [http {r.status_code}] waiting {value:.0f}s before retrying")
            time.sleep(value)
            return True
        # "fail": retrying cannot help (permission denied, not found, invalid query...)
        if r.status_code == 403:
            raise PermissionError(f"403 for {what}: {r.text[:300]} "
                                  "(check the token's permissions; this is not a rate limit)")
        if r.status_code == 422:
            raise ValueError(f"422 (invalid request) for {what}: {r.text[:300]}")
        r.raise_for_status()
        raise RuntimeError(f"unexpected HTTP {r.status_code} for {what}")

    # ------------------------------------------------------------- GraphQL
    def graphql(self, query: str, variables: dict | None = None) -> dict:
        """Run a GraphQL query. Returns the full JSON body ({'data':..., 'errors':...})."""
        if not self.authenticated:
            raise RuntimeError("GraphQL requires a token: set GITHUB_TOKEN in .env")
        backoff = 5
        for attempt in range(8):
            self._wait_for_budget("graphql")
            try:
                r = self.session.post(config.GRAPHQL_URL, json={"query": query, "variables": variables or {}},
                                      headers=self._headers(), timeout=90)
            except requests.RequestException as e:
                print(f"  [net] {e!r} -> retry in {backoff}s")
                time.sleep(backoff); backoff = min(backoff * 2, 300)
                continue

            if r.status_code == 200:
                try:
                    body = r.json()
                except ValueError:
                    # 200 with an empty/truncated body: happens on very heavy queries.
                    # Treat it like a timeout so the caller retries with a smaller batch.
                    self._log(api="graphql", resource="graphql", endpoint="graphql", status=200,
                              remaining=-1, reset_at=0, cost=0)
                    raise TimeoutError("GraphQL returned a non-JSON body")
                rl = (body.get("data") or {}).get("rateLimit") or {}
                remaining = rl.get("remaining", int(r.headers.get("X-RateLimit-Remaining", -1)))
                reset_iso = rl.get("resetAt")
                reset = (datetime.fromisoformat(reset_iso.replace("Z", "+00:00")).timestamp()
                         if reset_iso else float(r.headers.get("X-RateLimit-Reset", time.time() + 60)))
                self._log(api="graphql", resource="graphql", endpoint="graphql", status=200,
                          remaining=remaining, reset_at=int(reset), cost=rl.get("cost", 1))
                if remaining is not None and remaining < 50:
                    self._mark_exhausted("graphql", reset)
                return body

            self._log(api="graphql", resource="graphql", endpoint="graphql", status=r.status_code,
                      remaining=int(r.headers.get("X-RateLimit-Remaining", -1)),
                      reset_at=int(r.headers.get("X-RateLimit-Reset", 0) or 0), cost=0)
            if r.status_code >= 500:
                # 502/504 usually mean the query was too heavy: let the caller shrink the batch
                raise TimeoutError(f"GraphQL {r.status_code}")
            if self._handle_error(r, "graphql", attempt, "GraphQL query"):
                continue
        raise RuntimeError("GraphQL: giving up after repeated failures")

    def rate_limit_status(self) -> dict:
        """Free call (does not consume quota) showing every budget."""
        return self.rest_get("/rate_limit", resource="none")

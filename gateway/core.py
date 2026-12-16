"""One request through the gateway: cache, budget, routing, retry, fallback, escalation."""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import math
import random
import re
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, field

import httpx

from .breaker import Breaker
from .config import Client, Config, Route, Target
from .ledger import BudgetExceeded, Ledger

RETRYABLE = {408, 409, 425, 429, 500, 502, 503, 504, 529}


class GatewayError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


class AttemptFailed(Exception):
    def __init__(self, reason: str, retryable=True, healthy=False, maybe_billed=False, status=502):
        super().__init__(reason)
        self.reason, self.retryable, self.healthy, self.maybe_billed, self.status = reason, retryable, healthy, maybe_billed, status


@dataclass
class Trace:
    """What happened inside one request. Returned in headers and written to the ledger."""
    attempts: list = field(default_factory=list)
    cost: float = 0.0
    target: str | None = None
    cached: bool = False
    confidence: float | None = None
    escalated: bool = False


class Cache:
    """Exact-match cache, separate for each client."""

    def __init__(self, seconds: float, entries: int, clock=time.monotonic):
        self.seconds, self.entries, self.clock, self.data = seconds, entries, clock, OrderedDict()

    @staticmethod
    def key(client: str, body: dict) -> str | None:
        # A sampled answer is meant to differ between calls, so only temperature 0 is cached.
        if body.get("temperature") != 0 or body.get("stream") or body.get("n", 1) != 1:
            return None
        return hashlib.sha256(json.dumps([client, body], sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def get(self, key):
        if key is None or key not in self.data:
            return None
        expires, value = self.data[key]
        if expires <= self.clock():
            del self.data[key]
            return None
        self.data.move_to_end(key)
        return copy.deepcopy(value)

    def put(self, key, value):
        if key is None or self.seconds <= 0:
            return
        self.data[key] = (self.clock() + self.seconds, copy.deepcopy(value))
        self.data.move_to_end(key)
        while len(self.data) > self.entries:
            self.data.popitem(last=False)


def confidence(answer: dict) -> float | None:
    """Geometric mean probability of the answer's tokens, or None if the provider sent no log probabilities."""
    try:
        tokens = [t["logprob"] for t in answer["choices"][0]["logprobs"]["content"]]
        return math.exp(sum(tokens) / len(tokens))
    except (KeyError, IndexError, TypeError, ZeroDivisionError, OverflowError):
        return None


def well_formed(answer: dict, pattern: str | None) -> bool:
    if pattern is None:
        return True
    try:
        return re.fullmatch(pattern, answer["choices"][0]["message"]["content"].strip(), re.I | re.S) is not None
    except (KeyError, IndexError, TypeError, AttributeError):
        return False


def usage_of(answer: dict) -> tuple[int, int] | None:
    usage = answer.get("usage") if isinstance(answer, dict) else None
    if isinstance(usage, dict):
        numbers = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if all(type(n) is int and n >= 0 for n in numbers):
            return numbers
    return None


class Gateway:
    def __init__(self, config: Config, http: httpx.AsyncClient, ledger: Ledger | None = None):
        self.config, self.http = config, http
        self.ledger = ledger or Ledger(config.database)
        self.cache = Cache(config.cache_seconds, config.cache_entries)
        self.breakers = {t.name: Breaker(config.breaker_failures, config.breaker_seconds) for r in config.routes.values() for t in r.targets}
        self.counts: Counter = Counter()

    # --- cost ---------------------------------------------------------------------------------

    @staticmethod
    def estimate(target: Target, body: dict) -> float:
        """Deliberately high: one token for every two characters, and the full output limit."""
        return target.cost(len(json.dumps(body.get("messages"), ensure_ascii=False)) // 2 + 50, body["max_tokens"])

    def reserve(self, client: Client, route: Route, body: dict) -> int:
        # An escalation pays for two answers. A fallback normally pays for one.
        costs = [self.estimate(t, body) for t in route.targets]
        worst = costs[0] + costs[-1] if route.escalates else max(costs)
        try:
            return self.ledger.reserve(client.name, route.name, worst, client.daily_budget)
        except BudgetExceeded:
            self.counts["rejected_budget"] += 1
            raise GatewayError(429, "budget_exceeded", "This client has used its budget for today.") from None

    # --- one call to one provider --------------------------------------------------------------

    def _request(self, target: Target, body: dict, timeout: float) -> httpx.Request:
        headers = {"Authorization": f"Bearer {target.api_key}"} if target.api_key else {}
        return self.http.build_request("POST", target.base_url + "/chat/completions", json={**body, "model": target.model}, headers=headers,
                                       timeout=httpx.Timeout(timeout, connect=min(5, timeout)))

    @staticmethod
    def _check(response: httpx.Response):
        if response.status_code == 200:
            return
        retryable = response.status_code in RETRYABLE
        # A wrong key or an unknown model is a setup fault of this target: another target may still work.
        if response.status_code in (401, 403, 404):
            raise AttemptFailed(f"http_{response.status_code}", retryable=False)
        if retryable:
            raise AttemptFailed(f"http_{response.status_code}")
        raise GatewayError(400, "provider_rejected", f"The provider rejected the request (HTTP {response.status_code}).")

    async def _send(self, target: Target, body: dict, timeout: float, stream: bool):
        """Either the parsed answer, or for a stream the open response with its first chunk."""
        response = None
        try:
            async with asyncio.timeout(timeout):
                response = await self.http.send(self._request(target, body, timeout), stream=True)
                self._check(response)
                if stream:
                    chunks = response.aiter_bytes()
                    return response, await anext(chunks), chunks
                answer = json.loads(await response.aread())
            if not isinstance(answer, dict) or not answer.get("choices"):
                raise AttemptFailed("invalid_answer", maybe_billed=True)
            await response.aclose()
            return answer
        except BaseException as error:
            if response is not None:
                await response.aclose()
            if isinstance(error, (TimeoutError, httpx.TimeoutException)):
                raise AttemptFailed("timeout", maybe_billed=not isinstance(error, httpx.ConnectTimeout), status=504) from None
            if isinstance(error, httpx.HTTPError):
                raise AttemptFailed("connection") from None
            if isinstance(error, (ValueError, StopAsyncIteration)):
                raise AttemptFailed("invalid_answer", maybe_billed=True) from None
            raise

    # --- retries and fallbacks -----------------------------------------------------------------

    async def _first_success(self, targets: tuple[Target, ...], body: dict, trace: Trace, deadline: float, stream=False):
        last = None
        for position, target in enumerate(targets):
            breaker = self.breakers[target.name]
            for retry in range(self.config.retries + 1):
                left = deadline - time.monotonic()
                if left <= 0.01:
                    raise GatewayError(504, "deadline", "The request ran out of time.")
                if not breaker.allow():
                    trace.attempts.append((target.name, "skipped"))
                    self.counts["skipped", target.name] += 1
                    break
                try:
                    result = await self._send(target, body, min(left, self.config.timeout), stream)
                except AttemptFailed as error:
                    last = error
                    breaker.failure()
                    trace.attempts.append((target.name, error.reason))
                    self.counts["failed", target.name] += 1
                    if error.maybe_billed:
                        trace.cost += self.estimate(target, body)
                    if not error.retryable or retry == self.config.retries:
                        break
                    wait = self.config.backoff * 2 ** retry * random.uniform(0.5, 1.0)
                    if wait >= deadline - time.monotonic():
                        break
                    await asyncio.sleep(wait)
                except BaseException:  # the client's own bad request, or a client that hung up
                    breaker.cancel()
                    raise
                else:
                    breaker.success()
                    trace.attempts.append((target.name, "ok"))
                    trace.target = target.name
                    self.counts["answered", target.name] += 1
                    if position:
                        self.counts["fallback"] += 1
                    return target, result
        if last is None:
            raise GatewayError(503, "no_target_available", "Every model on this route is paused after repeated failures.")
        raise GatewayError(last.status, "all_targets_failed", "No model on this route could answer.")

    def _charge(self, target: Target, body: dict, answer: dict, trace: Trace) -> tuple[int, int]:
        usage = usage_of(answer)
        trace.cost += target.cost(*usage) if usage else self.estimate(target, body)
        return usage or (0, 0)

    # --- public entry points -------------------------------------------------------------------

    def prepare(self, body: dict) -> tuple[Route, dict]:
        route = self.config.routes.get(body.get("model"))
        if route is None:
            raise GatewayError(404, "unknown_model", "Unknown model. GET /v1/models lists the available routes.")
        limit = body.get("max_completion_tokens") or body.get("max_tokens") or self.config.max_tokens
        if type(limit) is not int or not 1 <= limit <= 32768:
            raise GatewayError(400, "bad_request", "max_tokens must be between 1 and 32768.")
        return route, {k: v for k, v in body.items() if k not in ("max_completion_tokens", "user")} | {"max_tokens": limit}

    async def complete(self, client: Client, body: dict) -> tuple[dict, Trace]:
        route, body = self.prepare(body)
        started, trace, key = time.monotonic(), Trace(), self.cache.key(client.name, body)
        saved = self.cache.get(key)
        if saved is not None:
            trace.cached, trace.target = True, saved.get("model")
            self.counts["cache_hit"] += 1
            row = self.ledger.reserve(client.name, route.name, 0.0, math.inf)
            self.ledger.settle(row, target=trace.target, status="ok", attempts=0, cost=0.0, ms=(time.monotonic() - started) * 1000, cached=True)
            return saved, trace
        row, status, tokens = self.reserve(client, route, body), "error", (0, 0)
        deadline = started + self.config.deadline
        try:
            if not route.escalates:
                target, answer = await self._first_success(route.targets, body, trace, deadline)
                tokens = self._charge(target, body, answer, trace)
            else:
                answer, tokens = await self._escalate(route, body, trace, deadline)
            status = "ok"
            answer["model"] = trace.target
            self.cache.put(key, answer)
            return answer, trace
        except GatewayError as error:
            status = error.code
            raise
        except asyncio.CancelledError:
            status, trace.cost = "cancelled", trace.cost + self.estimate(route.targets[0], body)
            raise
        finally:
            self.ledger.settle(row, target=trace.target, status=status, attempts=sum(r != "skipped" for _, r in trace.attempts), cost=trace.cost,
                               ms=(time.monotonic() - started) * 1000, prompt_tokens=tokens[0], completion_tokens=tokens[1])

    async def _escalate(self, route: Route, body: dict, trace: Trace, deadline: float):
        """Ask the first model. Keep its answer only if it has the right form and its token probabilities are high enough."""
        first = {**body, "logprobs": True} if route.min_confidence is not None else body
        target, answer = await self._first_success(route.targets, first, trace, deadline)
        tokens = self._charge(target, body, answer, trace)
        strong = route.targets[-1]
        if target is not strong:
            trace.confidence = confidence(answer)
            unsure = route.min_confidence is not None and (trace.confidence is None or trace.confidence < route.min_confidence)
            if unsure or not well_formed(answer, route.valid_answer):
                try:
                    target, better = await self._first_success((strong,), body, trace, deadline)
                except GatewayError:
                    pass  # an unsure answer is still better than an error
                else:
                    answer, trace.escalated = better, True
                    more = self._charge(target, body, better, trace)
                    tokens = tokens[0] + more[0], tokens[1] + more[1]
                    self.counts["escalated"] += 1
        if not body.get("logprobs"):
            answer["choices"][0].pop("logprobs", None)
        return answer, tokens

    async def stream(self, client: Client, body: dict):
        """Falls back like complete() until the first bytes arrive. After that the answer cannot be replaced."""
        route, body = self.prepare(body)
        body = {**body, "stream": True, "stream_options": {"include_usage": True}}
        row, started, trace = self.reserve(client, route, body), time.monotonic(), Trace()

        def settle(status, tokens=(0, 0)):
            self.ledger.settle(row, target=trace.target, status=status, attempts=sum(r != "skipped" for _, r in trace.attempts), cost=trace.cost,
                               ms=(time.monotonic() - started) * 1000, prompt_tokens=tokens[0], completion_tokens=tokens[1])
        try:
            # A stream cannot be judged before it is sent, so an escalating route goes straight to its strong model.
            targets = route.targets[::-1] if route.escalates else route.targets
            target, (response, first, rest) = await self._first_success(targets, body, trace, started + self.config.deadline, stream=True)
        except GatewayError as error:
            settle(error.code)
            raise
        except BaseException:
            settle("cancelled")
            raise

        async def relay():
            status, tail = "interrupted", b""
            try:
                yield first
                tail = first[-8192:]
                async for chunk in rest:
                    tail = (tail + chunk)[-8192:]
                    yield chunk
                status = "ok" if b"[DONE]" in tail else "interrupted"
            except httpx.HTTPError:
                self.breakers[target.name].failure()
            finally:
                await response.aclose()
                tokens = self._charge(target, body, last_usage(tail), trace)
                settle(status, tokens)
        return relay(), trace


def last_usage(tail: bytes) -> dict:
    for line in reversed(tail.decode("utf-8", "ignore").splitlines()):
        if line.startswith("data:") and '"usage"' in line:
            try:
                event = json.loads(line[5:])
            except ValueError:
                continue
            if usage_of(event):
                return event
    return {}

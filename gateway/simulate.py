"""Measure what retry, fallback and the circuit breaker each add, using simulated providers.

python -m gateway.simulate

The gateway code is the real one. Only the two providers are simulated, because real ones do not
fail on request. Each setup gets the same requests and the same random faults.
"""
from __future__ import annotations

import asyncio
import random
import statistics
import time
from pathlib import Path

import httpx

from .config import Client, Config, Route, Target
from .core import Gateway, GatewayError
from .ledger import Ledger

REQUESTS, PER_SECOND, OUTAGE = 2000, 100, (800, 1400)
PRIMARY = Target("primary", "a", "http://primary", "a", "", 0.15, 0.60)
BACKUP = Target("backup", "b", "http://backup", "b", "", 0.30, 1.20)
TIMEOUT = 0.5


def providers(seed=815, outage=OUTAGE):
    """primary: about 50 ms, 3% errors, 2% hangs, and a full outage. backup: about 80 ms, 1% errors."""
    async def handler(request: httpx.Request) -> httpx.Response:
        number = int(request.read().split(b"question ")[1].split(b'"')[0])
        name = request.url.host
        handler.calls[name] += 1
        # Retries of one request must not all share one fate, so each call to it has its own draw.
        tries = handler.tries[name, number] = handler.tries.get((name, number), 0) + 1
        rng = random.Random(f"{seed}-{name}-{number}-{tries}")
        fault, delay = rng.random(), rng.lognormvariate(0, 0.3) * (0.05 if name == "primary" else 0.08)
        down = name == "primary" and outage[0] <= number < outage[1]
        if (name == "primary" and fault < 0.02) or (down and fault < 0.5):
            await asyncio.sleep(10)
        await asyncio.sleep(delay)
        if down or fault > (0.97 if name == "primary" else 0.99):
            return httpx.Response(503)
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}], "usage": {"prompt_tokens": 200, "completion_tokens": 50}})
    handler.calls, handler.tries = {"primary": 0, "backup": 0}, {}
    return handler


SETUPS = {"one provider, no retry": ((PRIMARY,), 0, 10 ** 9), "one provider, 1 retry": ((PRIMARY,), 1, 10 ** 9),
          "1 retry and fallback": ((PRIMARY, BACKUP), 1, 10 ** 9), "1 retry, fallback and circuit breaker": ((PRIMARY, BACKUP), 1, 5)}


async def measure(targets, retries, breaker, requests=REQUESTS, rate=PER_SECOND, outage=OUTAGE):
    handler = providers(outage=outage)
    client = Client("test", "", 10 ** 6)
    config = Config({"r": Route("r", targets)}, (client,), timeout=TIMEOUT, deadline=3, retries=retries, backoff=0.05, breaker_failures=breaker, breaker_seconds=1, cache_seconds=0)
    results = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        gateway = Gateway(config, http, Ledger())

        async def one(number):
            await asyncio.sleep(number / rate)
            started = time.perf_counter()
            try:
                await gateway.complete(client, {"model": "r", "messages": [{"role": "user", "content": f"question {number}"}]})
                ok = True
            except GatewayError:
                ok = False
            results.append((number, ok, (time.perf_counter() - started) * 1000))
        await asyncio.gather(*(one(n) for n in range(requests)))
    during = [r for r in results if outage[0] <= r[0] < outage[1]]

    def share(rows):
        return 100 * sum(ok for _, ok, _ in rows) / len(rows)

    def p95(rows):
        return statistics.quantiles([ms for *_, ms in rows], n=20)[-1]
    return {"answered": share(results), "answered_outage": share(during), "p50": statistics.median(ms for *_, ms in results), "p95": p95(results), "p95_outage": p95(during), **handler.calls}


async def main():
    lines = ["# Retry, fallback and circuit breaker", "",
             f"{REQUESTS} requests at {PER_SECOND} per second. The primary provider is completely down for requests {OUTAGE[0]} to {OUTAGE[1]}. Simulated providers, real gateway code, {TIMEOUT} s timeout.", "",
             "| Setup | Answered | Answered during the outage | Median time | p95 time | p95 during the outage | Calls to primary | Calls to backup |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, setup in SETUPS.items():
        r = await measure(*setup)
        lines.append(f"| {name} | {r['answered']:.1f}% | {r['answered_outage']:.1f}% | {r['p50']:.0f} ms | {r['p95']:.0f} ms | {r['p95_outage']:.0f} ms | {r['primary']} | {r['backup']} |")
    text = "\n".join(lines)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/reliability.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    asyncio.run(main())

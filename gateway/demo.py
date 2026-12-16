"""Runs the gateway with two simulated providers and some traffic. No key and no model needed.

python -m gateway.demo     then open http://127.0.0.1:8505
"""
from __future__ import annotations

import asyncio
import random

import httpx
import uvicorn

from .app import create
from .config import Client, Config, Route, hash_key
from .simulate import BACKUP, PRIMARY, providers

KEYS = {"web": "demo-web", "batch": "demo-batch"}


async def traffic():
    await asyncio.sleep(1)
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8505") as http:
        for number in range(10 ** 9):
            name = random.choice(["web", "web", "batch"])
            # One in five requests repeats an earlier one, so the cache has something to do.
            shown = random.randrange(max(1, number)) if random.random() < 0.2 else number
            body = {"model": "support", "temperature": 0, "max_tokens": 200, "messages": [{"role": "user", "content": f"question {shown}"}]}
            await http.post("/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {KEYS[name]}"})
            await asyncio.sleep(0.05)


async def main():
    clients = tuple(Client(n, hash_key(k), b) for (n, k), b in zip(KEYS.items(), (0.5, 0.02), strict=True))
    config = Config({"support": Route("support", (PRIMARY, BACKUP))}, clients, timeout=0.5, deadline=3, breaker_seconds=5, database=":memory:")
    app = create(config, httpx.MockTransport(providers(outage=(150, 400))))
    print("Dashboard: http://127.0.0.1:8505  (simulated providers, the primary one fails for a while)")
    await asyncio.gather(uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=8505, log_level="warning")).serve(), traffic())


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass

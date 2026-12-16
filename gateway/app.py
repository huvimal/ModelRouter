"""HTTP API. Run: uvicorn gateway.app:app --host 127.0.0.1 --port 8505 (one worker: limits and breakers live in memory)"""
import hmac
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import httpx
from fastapi import Depends, FastAPI, Request
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    StreamingResponse,
)
from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from .config import Client, Config, hash_key, load
from .core import Gateway, GatewayError, Trace


class Message(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: Literal["system", "developer", "user", "assistant", "tool"]


class ChatRequest(BaseModel):
    """Only what the gateway itself needs. Everything else is passed on."""
    model_config = ConfigDict(extra="allow")
    model: str = Field(max_length=100)
    messages: list[Message] = Field(min_length=1, max_length=500)
    stream: bool = False


def failure(error: GatewayError) -> JSONResponse:
    return JSONResponse({"error": {"message": error.message, "type": "gateway_error", "code": error.code}}, error.status)


def headers(trace: Trace) -> dict:
    out = {"x-gateway-target": trace.target or "", "x-gateway-cache": "hit" if trace.cached else "miss",
           "x-gateway-attempts": ",".join(f"{t}={r}" for t, r in trace.attempts)}
    if trace.confidence is not None:
        out |= {"x-gateway-confidence": f"{trace.confidence:.4f}", "x-gateway-escalated": str(trace.escalated).lower()}
    return out


def create(config: Config | None = None, transport=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings = config or load()
        async with httpx.AsyncClient(transport=transport, limits=httpx.Limits(max_connections=200)) as http:
            app.state.gateway = Gateway(settings, http)
            yield

    app = FastAPI(title="ModelRouter", version=__version__, lifespan=lifespan)
    app.add_exception_handler(GatewayError, lambda request, error: failure(error))

    def client(request: Request) -> Client:
        given = hash_key(request.headers.get("authorization", "").removeprefix("Bearer ").strip())
        found = [c for c in request.app.state.gateway.config.clients if hmac.compare_digest(c.key_hash, given)]
        if not found:
            raise GatewayError(401, "bad_key", "Missing or unknown API key.")
        return found[0]

    Caller = Annotated[Client, Depends(client)]

    @app.post("/v1/chat/completions")
    async def chat(body: ChatRequest, caller: Caller, request: Request):
        gateway = request.app.state.gateway
        data = body.model_dump(exclude_unset=True)
        if body.stream:
            chunks, trace = await gateway.stream(caller, data)
            return StreamingResponse(chunks, media_type="text/event-stream", headers=headers(trace))
        answer, trace = await gateway.complete(caller, data)
        return JSONResponse(answer, headers=headers(trace))

    @app.get("/v1/models")
    def models(caller: Caller, request: Request):
        return {"object": "list", "data": [{"id": r, "object": "model", "owned_by": "gateway"} for r in request.app.state.gateway.config.routes]}

    @app.get("/v1/usage")
    def usage(caller: Caller, request: Request):
        gateway = request.app.state.gateway
        mine = [r for r in gateway.ledger.summary() if r["client"] == caller.name]
        return {"client": caller.name, "daily_budget_usd": caller.daily_budget, "spent_usd": gateway.ledger.spent(caller.name), "today": mine[0] if mine else None}

    @app.get("/health")
    def health(request: Request):
        return {"status": "ok", "targets": {n: b.state for n, b in request.app.state.gateway.breakers.items()}}

    # The two pages below show every client's usage. Keep them on an internal network.
    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics(request: Request):
        return render_metrics(request.app.state.gateway)

    @app.get("/status")
    def status(request: Request):
        gateway = request.app.state.gateway
        answered = {t["target"]: t for t in gateway.ledger.targets()}
        return {"clients": [{**row, "budget": next((c.daily_budget for c in gateway.config.clients if c.name == row["client"]), None)} for row in gateway.ledger.summary()],
                "targets": [{"target": n, "state": b.state, "answered": answered.get(n, {}).get("answered", 0), "mean_ms": answered.get(n, {}).get("mean_ms"),
                             "failed": gateway.counts["failed", n], "skipped": gateway.counts["skipped", n]} for n, b in gateway.breakers.items()]}

    @app.get("/", response_class=HTMLResponse)
    def dashboard():
        return Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")

    return app


def render_metrics(gateway: Gateway) -> str:
    """Prometheus text format."""
    def label(value):
        return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    lines = ["# TYPE gateway_calls_total counter"]
    for key, value in gateway.counts.items():
        if isinstance(key, tuple):
            lines.append(f'gateway_calls_total{{result="{key[0]}",target="{label(key[1])}"}} {value}')
    lines.append("# TYPE gateway_events_total counter")
    lines += [f'gateway_events_total{{event="{k}"}} {v}' for k, v in gateway.counts.items() if isinstance(k, str)]
    lines.append("# TYPE gateway_target_available gauge")
    lines += [f'gateway_target_available{{target="{label(n)}"}} {int(b.state != "open")}' for n, b in gateway.breakers.items()]
    lines.append("# TYPE gateway_spent_today_usd gauge")
    lines += [f'gateway_spent_today_usd{{client="{label(r["client"])}"}} {r["cost"]:.8f}' for r in gateway.ledger.summary()]
    return "\n".join(lines) + "\n"


app = create()

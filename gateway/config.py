"""Reads gateway.toml. Secrets stay in environment variables; the file only names them."""
from __future__ import annotations

import hashlib
import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Target:
    """One model at one provider. Prices are USD per million tokens."""
    name: str
    provider: str
    base_url: str
    model: str
    api_key: str
    input_price: float
    output_price: float

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.input_price + completion_tokens * self.output_price) / 1_000_000


@dataclass(frozen=True)
class Route:
    """What a client asks for by name. Targets are tried in order."""
    name: str
    targets: tuple[Target, ...]
    # Either of these sends a doubtful first answer on to the last target.
    min_confidence: float | None = None
    valid_answer: str | None = None  # regular expression the whole answer must match

    @property
    def escalates(self) -> bool:
        return self.min_confidence is not None or self.valid_answer is not None


@dataclass(frozen=True)
class Client:
    name: str
    key_hash: str
    daily_budget: float


@dataclass(frozen=True)
class Config:
    routes: dict[str, Route]
    clients: tuple[Client, ...]
    timeout: float = 30.0      # for one provider call
    deadline: float = 60.0     # for the whole request, including retries and fallbacks
    retries: int = 1           # extra tries on the same target
    backoff: float = 0.2
    breaker_failures: int = 5  # consecutive failures before a target is skipped
    breaker_seconds: float = 30.0
    cache_seconds: float = 300.0
    cache_entries: int = 1000
    max_tokens: int = 1024     # used when the client does not set a limit
    database: str = "usage.db"


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def parse(raw: dict, env=os.environ) -> Config:
    try:
        targets = {}
        for name, t in raw["targets"].items():
            provider = raw["providers"][t["provider"]]
            variable = provider.get("api_key_env")
            targets[name] = Target(name, t["provider"], (env.get(provider.get("base_url_env", "")) or provider["base_url"]).rstrip("/"), t["model"],
                                   env.get(variable, "") if variable else "", float(t["input_price"]), float(t["output_price"]))
        routes = {name: Route(name, tuple(targets[t] for t in r["targets"]), r.get("min_confidence"), r.get("valid_answer")) for name, r in raw["routes"].items()}
        clients = []
        for name, c in raw["clients"].items():
            key = env.get(c["key_env"], "")
            if key:
                clients.append(Client(name, hash_key(key), float(c["daily_budget"])))
        settings = raw.get("settings", {})
    except (KeyError, TypeError, ValueError) as error:
        raise ConfigError(f"gateway.toml: problem near {error}") from None
    for route in routes.values():
        if not route.targets:
            raise ConfigError(f"Route {route.name} has no targets")
        if route.escalates and len(route.targets) < 2:
            raise ConfigError(f"Route {route.name} needs a second target to escalate to")
        try:
            re.compile(route.valid_answer or "")
        except (re.error, TypeError):
            raise ConfigError(f"Route {route.name}: valid_answer is not a regular expression") from None
    if not clients:
        raise ConfigError("No client key is set. Set the variables named by key_env in gateway.toml.")
    if len({c.key_hash for c in clients}) < len(clients):
        raise ConfigError("Two clients have the same key, so their budgets could not be separated")
    try:
        return Config(routes, tuple(clients), **settings)
    except TypeError as error:
        raise ConfigError(f"gateway.toml [settings]: {error}") from None


def load(path: str | None = None) -> Config:
    with Path(path or os.environ.get("GATEWAY_CONFIG", "gateway.toml")).open("rb") as file:
        return parse(tomllib.load(file))

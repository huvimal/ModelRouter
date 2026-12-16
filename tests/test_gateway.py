import asyncio
import json
import tempfile
import unittest
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from gateway.app import create
from gateway.breaker import Breaker
from gateway.cascade_eval import choose, combine, label, report
from gateway.config import (
    Client,
    Config,
    ConfigError,
    Route,
    Target,
    hash_key,
    load,
    parse,
)
from gateway.core import Cache, Gateway, GatewayError, confidence
from gateway.ledger import BudgetExceeded, Ledger
from gateway.simulate import SETUPS, measure

A = Target("a", "pa", "http://a", "model-a", "KEY-A", 1.0, 2.0)
B = Target("b", "pb", "http://b", "model-b", "", 10.0, 20.0)
ME = Client("me", hash_key("secret"), 1.0)


def reply(text="ok", usage=(100, 10), logprob=None):
    choice = {"message": {"role": "assistant", "content": text}}
    if logprob is not None:
        choice["logprobs"] = {"content": [{"token": text, "logprob": logprob}]}
    return httpx.Response(200, json={"model": "x", "choices": [choice], "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]}})


class Providers:
    """Scripted answers for each host. The last one repeats."""

    def __init__(self, **scripts):
        self.scripts, self.seen = {k: list(v) if isinstance(v, (list, tuple)) else [v] for k, v in scripts.items()}, []

    async def __call__(self, request):
        host = request.url.host
        self.seen.append((host, json.loads(request.read()), request.headers.get("authorization")))
        script = self.scripts[host]
        item = script.pop(0) if len(script) > 1 else script[0]
        if isinstance(item, Exception):
            raise item
        if item == "hang":
            await asyncio.sleep(5)
        return item if isinstance(item, httpx.Response) else item()

    def hosts(self):
        return [h for h, *_ in self.seen]


def gateway(providers, clients=(ME,), **settings):
    settings = {"timeout": 0.2, "deadline": 2, "backoff": 0.001, "retries": 1, "database": ":memory:"} | settings
    routes = {"main": Route("main", (A, B)), "auto": Route("auto", (A, B), 0.9), "word": Route("word", (A, B), valid_answer="yes|no")}
    return Gateway(Config(routes, clients, **settings), httpx.AsyncClient(transport=httpx.MockTransport(providers)))


def body(**extra):
    return {"model": "main", "messages": [{"role": "user", "content": "xin chào"}], "max_tokens": 50} | extra


class RoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_success_uses_the_first_target_and_its_own_key(self):
        p = Providers(a=reply)
        answer, trace = await gateway(p).complete(ME, body())
        self.assertEqual((answer["model"], trace.attempts), ("a", [("a", "ok")]))
        self.assertEqual((p.seen[0][1]["model"], p.seen[0][2]), ("model-a", "Bearer KEY-A"))

    async def test_retries_then_falls_back_without_sending_the_first_key(self):
        p = Providers(a=httpx.Response(503), b=reply)
        _, trace = await gateway(p).complete(ME, body())
        self.assertEqual(trace.attempts, [("a", "http_503"), ("a", "http_503"), ("b", "ok")])
        self.assertIsNone(p.seen[-1][2])

    async def test_timeouts_dropped_connections_and_bad_answers_fall_back(self):
        for fault in ("hang", httpx.ConnectError("x"), httpx.Response(200, text="<html>"), httpx.Response(200, json={"choices": []})):
            with self.subTest(str(fault)):
                _, trace = await gateway(Providers(a=fault, b=reply), retries=0).complete(ME, body())
                self.assertEqual(trace.target, "b")

    async def test_wrong_key_is_not_retried_but_another_target_is_tried(self):
        p = Providers(a=httpx.Response(401), b=reply)
        await gateway(p).complete(ME, body())
        self.assertEqual(p.hosts(), ["a", "b"])

    async def test_bad_request_is_returned_at_once(self):
        p = Providers(a=httpx.Response(400, text="details with KEY-A"), b=reply)
        with self.assertRaises(GatewayError) as caught:
            await gateway(p).complete(ME, body())
        self.assertEqual((p.hosts(), caught.exception.status), (["a"], 400))
        self.assertNotIn("KEY-A", caught.exception.message)

    async def test_deadline_covers_every_attempt(self):
        g = gateway(Providers(a="hang", b="hang"), timeout=0.2, deadline=0.3, retries=3)
        started = asyncio.get_running_loop().time()
        with self.assertRaises(GatewayError) as caught:
            await g.complete(ME, body())
        self.assertEqual(caught.exception.status, 504)
        self.assertLess(asyncio.get_running_loop().time() - started, 1)

    async def test_open_circuit_skips_the_target(self):
        p = Providers(a=httpx.Response(500), b=reply)
        g = gateway(p, retries=0, breaker_failures=2)
        for _ in range(4):
            await g.complete(ME, body())
        self.assertEqual(p.hosts(), ["a", "b", "a", "b", "b", "b"])

    async def test_all_circuits_open(self):
        g = gateway(Providers(a=httpx.Response(500), b=httpx.Response(500)), retries=0, breaker_failures=1)
        with self.assertRaises(GatewayError):
            await g.complete(ME, body())
        with self.assertRaises(GatewayError) as caught:
            await g.complete(ME, body())
        self.assertEqual(caught.exception.status, 503)


class EscalationTests(unittest.IsolatedAsyncioTestCase):
    async def test_confident_answer_stays_small_and_hides_log_probabilities(self):
        p = Providers(a=lambda: reply(logprob=-0.01), b=reply)
        answer, trace = await gateway(p).complete(ME, body(model="auto"))
        self.assertEqual((p.hosts(), trace.escalated), (["a"], False))
        self.assertNotIn("logprobs", answer["choices"][0])

    async def test_unsure_or_unknown_confidence_goes_to_the_large_model_and_both_are_paid(self):
        for logprob in (-1.0, None):
            g = gateway(Providers(a=lambda lp=logprob: reply(logprob=lp), b=lambda: reply("better")))
            answer, trace = await g.complete(ME, body(model="auto"))
            self.assertEqual((answer["choices"][0]["message"]["content"], trace.escalated), ("better", True))
            self.assertAlmostEqual(trace.cost, A.cost(100, 10) + B.cost(100, 10))

    async def test_answer_in_the_wrong_form_goes_to_the_large_model(self):
        for text, hosts in (("Yes", ["a"]), ("yes, because", ["a", "b"])):
            p = Providers(a=lambda t=text: reply(t), b=lambda: reply("no"))
            await gateway(p).complete(ME, body(model="word"))
            self.assertEqual(p.hosts(), hosts)
            self.assertNotIn("logprobs", p.seen[0][1])

    async def test_unsure_answer_is_kept_when_the_large_model_is_down(self):
        g = gateway(Providers(a=lambda: reply("small", logprob=-1.0), b=httpx.Response(503)))
        answer, trace = await g.complete(ME, body(model="auto"))
        self.assertEqual((answer["choices"][0]["message"]["content"], trace.escalated, answer["model"]), ("small", False, "a"))

    def test_confidence(self):
        self.assertAlmostEqual(confidence({"choices": [{"logprobs": {"content": [{"logprob": 0}, {"logprob": -2}]}}]}), 0.3679, 3)
        self.assertIsNone(confidence({"choices": [{"logprobs": None}]}))


class BudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_parallel_requests_cannot_overspend_together(self):
        async def slow(request):
            await asyncio.sleep(0.02)
            return reply()
        poor = Client("poor", "", 0.004)
        g = gateway(slow, (poor,))
        results = await asyncio.gather(*(g.complete(poor, body()) for _ in range(20)), return_exceptions=True)
        refused = [r for r in results if isinstance(r, GatewayError)]
        self.assertTrue(0 < len(refused) < 20)
        self.assertTrue(all(r.status == 429 for r in refused))
        self.assertLessEqual(g.ledger.spent("poor"), 0.004)

    async def test_reserved_money_is_corrected_to_real_usage(self):
        g = gateway(Providers(a=reply))
        await g.complete(ME, body())
        self.assertAlmostEqual(g.ledger.spent("me"), A.cost(100, 10))

    async def test_failed_calls_are_free_but_timeouts_may_have_been_billed(self):
        free, billed = gateway(Providers(a=httpx.Response(503), b=reply), retries=0), gateway(Providers(a="hang", b=reply), retries=0)
        for g in (free, billed):
            await g.complete(ME, body())
        self.assertAlmostEqual(free.ledger.spent("me"), B.cost(100, 10))
        self.assertGreater(billed.ledger.spent("me"), B.cost(100, 10))

    def test_spending_survives_a_restart_and_resets_the_next_day(self):
        with tempfile.TemporaryDirectory() as folder:
            path, day = str(Path(folder) / "u.db"), ["2026-01-01"]
            first = Ledger(path, lambda: day[0])
            first.settle(first.reserve("me", "r", 0.5, 1), target="a", status="ok", attempts=1, cost=0.8, ms=1)
            first.db.close()
            second = Ledger(path, lambda: day[0])
            with self.assertRaises(BudgetExceeded):
                second.reserve("me", "r", 0.3, 1)
            day[0] = "2026-01-02"
            second.reserve("me", "r", 0.3, 1)
            second.db.close()


class CacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_same_question_is_answered_once_and_costs_nothing_again(self):
        p = Providers(a=reply)
        g = gateway(p)
        await g.complete(ME, body(temperature=0))
        cost = g.ledger.spent("me")
        _, trace = await g.complete(ME, body(temperature=0))
        self.assertEqual((len(p.seen), trace.cached, g.ledger.spent("me")), (1, True, cost))

    async def test_clients_do_not_share_answers_and_sampled_answers_are_not_cached(self):
        p, other = Providers(a=reply), Client("other", "", 1.0)
        g = gateway(p, (ME, other))
        await g.complete(ME, body(temperature=0))
        await g.complete(other, body(temperature=0))
        await g.complete(ME, body())
        await g.complete(ME, body())
        self.assertEqual(len(p.seen), 4)

    def test_expiry_size_and_copies(self):
        now = [0]
        cache = Cache(10, 2, lambda: now[0])
        for k in "abc":
            cache.put(k, {"v": [k]})
        self.assertIsNone(cache.get("a"))
        cache.get("b")["v"].append("changed")
        self.assertEqual(cache.get("b"), {"v": ["b"]})
        now[0] = 11
        self.assertIsNone(cache.get("b"))


class BreakerTests(unittest.TestCase):
    def test_opens_tests_once_and_closes(self):
        now = [0]
        b = Breaker(2, 10, lambda: now[0])
        b.failure()
        self.assertTrue(b.allow())
        b.failure()
        self.assertFalse(b.allow())
        now[0] = 10
        self.assertEqual([b.allow(), b.allow()], [True, False])
        b.failure()
        self.assertEqual(b.state, "open")
        now[0] = 20
        self.assertTrue(b.allow())
        b.success()
        self.assertEqual(b.state, "closed")


STREAM = (b'data: {"choices":[{"delta":{"content":"xin"}}]}\n\n', b'data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":10}}\n\ndata: [DONE]\n\n')


class Chunks(httpx.AsyncByteStream):
    def __init__(self, *chunks, error=False):
        self.chunks, self.error = chunks, error

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        if self.error:
            raise httpx.ReadError("cut")


class HttpTests(unittest.TestCase):
    def client(self, providers, **settings):
        config = Config({"main": Route("main", (A, B))}, (ME, Client("other", hash_key("second"), 1.0)), database=":memory:", timeout=0.3, backoff=0.001, **settings)
        client = TestClient(create(config, httpx.MockTransport(providers)))
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        return client

    AUTH = {"Authorization": "Bearer secret"}

    def test_key_is_required_and_usage_is_private(self):
        c = self.client(Providers(a=reply))
        self.assertEqual(c.post("/v1/chat/completions", json=body()).status_code, 401)
        self.assertEqual(c.post("/v1/chat/completions", json=body(), headers=self.AUTH).headers["x-gateway-target"], "a")
        self.assertGreater(c.get("/v1/usage", headers=self.AUTH).json()["spent_usd"], 0)
        self.assertEqual(c.get("/v1/usage", headers={"Authorization": "Bearer second"}).json()["spent_usd"], 0)

    def test_extra_openai_fields_are_passed_on(self):
        p = Providers(a=reply)
        self.client(p).post("/v1/chat/completions", json=body(response_format={"type": "json_object"}), headers=self.AUTH)
        self.assertEqual(p.seen[0][1]["response_format"], {"type": "json_object"})

    def test_stream_falls_back_before_the_first_byte_and_counts_usage(self):
        c = self.client(Providers(a=httpx.Response(503), b=lambda: httpx.Response(200, stream=Chunks(*STREAM))))
        response = c.post("/v1/chat/completions", json=body(stream=True), headers=self.AUTH)
        self.assertEqual((response.content, response.headers["x-gateway-target"]), (b"".join(STREAM), "b"))
        self.assertAlmostEqual(c.get("/v1/usage", headers=self.AUTH).json()["spent_usd"], B.cost(100, 10))

    def test_cut_stream_is_recorded_and_not_restarted(self):
        p = Providers(a=lambda: httpx.Response(200, stream=Chunks(STREAM[0], error=True)), b=reply)
        c = self.client(p)
        response = c.post("/v1/chat/completions", json=body(stream=True), headers=self.AUTH)
        self.assertEqual((response.content, p.hosts()), (STREAM[0], ["a"]))
        self.assertEqual(c.get("/v1/usage", headers=self.AUTH).json()["today"]["ok"], 0)

    def test_errors_and_pages(self):
        c = self.client(Providers(a=reply))
        self.assertEqual(c.post("/v1/chat/completions", json=body(model="x"), headers=self.AUTH).json()["error"]["code"], "unknown_model")
        self.assertEqual(c.post("/v1/chat/completions", json=body(max_tokens=-1), headers=self.AUTH).status_code, 400)
        c.post("/v1/chat/completions", json=body(), headers=self.AUTH)
        self.assertIn('gateway_calls_total{result="answered",target="a"} 1', c.get("/metrics").text)
        self.assertEqual(c.get("/status").json()["targets"][0]["answered"], 1)
        self.assertIn("<title>ModelRouter", c.get("/").text)


class ConfigTests(unittest.TestCase):
    ENV = {"GATEWAY_KEY_WEB": "one", "GATEWAY_KEY_BATCH": "two", "GROQ_API_KEY": "g"}

    def test_bundled_file_loads(self):
        import os
        from unittest.mock import patch
        with patch.dict(os.environ, self.ENV):
            config = load("gateway.toml")
        self.assertEqual(config.routes["fast"].targets[0].api_key, "g")
        self.assertNotIn("one", repr(config.clients))

    def test_bad_files_are_refused(self):
        good = {"providers": {"p": {"base_url": "http://x"}}, "targets": {"t": {"provider": "p", "model": "m", "input_price": 0, "output_price": 0}},
                "routes": {"r": {"targets": ["t"]}}, "clients": {"c": {"key_env": "GATEWAY_KEY_WEB", "daily_budget": 1}, "d": {"key_env": "GATEWAY_KEY_BATCH", "daily_budget": 1}}}
        parse(good, self.ENV)
        for bad, env in ((good, {}), (good, {"GATEWAY_KEY_WEB": "x", "GATEWAY_KEY_BATCH": "x"}), (good | {"routes": {"r": {"targets": ["nope"]}}}, self.ENV),
                         (good | {"routes": {"r": {"targets": ["t"], "min_confidence": 0.9}}}, self.ENV), (good | {"routes": {"r": {"targets": ["t"], "valid_answer": "("}}}, self.ENV), (good | {"settings": {"typo": 1}}, self.ENV)):
            with self.assertRaises(ConfigError):
                parse(bad, env)


class MeasurementTests(unittest.TestCase):
    def test_each_protection_adds_availability(self):
        results = [asyncio.run(measure(*setup, requests=200, rate=400, outage=(60, 140))) for setup in SETUPS.values()]
        self.assertLess(results[0]["answered"], 65)
        self.assertGreater(results[2]["answered"], 95)
        self.assertLess(results[3]["primary"], results[2]["primary"])

    def test_threshold_choice_and_report(self):
        rows = [{"gold": "news", "small": s, "large": "news", "confidence": c, "small_s": 1, "large_s": 3} for s, c in (("news", 0.99), ("qa", 0.4), ("news", 0.95), ("qa", 0.6))]
        threshold = choose(rows)
        self.assertEqual(combine(rows, threshold), {"accuracy": 1.0, "escalated": 0.5, "seconds": 2.5})
        self.assertIn("| Escalate when unsure | 100.0% | 50% | 2.50 s |", report(rows, rows, threshold))
        self.assertEqual((label(" Weather."), label("không rõ")), ("weather", None))


if __name__ == "__main__":
    unittest.main()

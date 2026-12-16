# ModelRouter

An OpenAI-compatible gateway in front of several language models. Applications call one address. The gateway retries, switches provider, caps spending per client and shows what happened.

![Dashboard during a simulated outage: the primary provider is paused and the backup answers](docs/dashboard.png)

## Results

**Outage test.** 2,000 requests at 100 per second, with the primary provider completely down for 600 of them. The providers are simulated and the gateway code is the real one:

| Setup | Answered | p95 time during the outage | Calls to the primary |
| --- | ---: | ---: | ---: |
| One provider, no retry | 66.5% | 502 ms | 2,000 |
| One provider, 1 retry | 69.8% | 1,048 ms | 2,671 |
| 1 retry and fallback | 100.0% | 1,145 ms | 2,671 |
| **1 retry, fallback and circuit breaker** | **100.0%** | **156 ms** | **1,365** |

Fallback saves the requests. The circuit breaker saves the waiting time, because the gateway stops asking a provider that is down.

**Small model first, large model when unsure.** 300 Vietnamese requests from the public [MASSIVE](https://huggingface.co/datasets/mteb/amazon_massive_scenario) dataset, 18 classes, Qwen2.5 3B and 7B on a GitHub runner:

| Setup | Accuracy | Sent to 7B | Model time |
| --- | ---: | ---: | ---: |
| 3B only | 56.0% | 0% | 1.00 s |
| 7B only | 72.0% | 100% | 1.93 s |
| Escalate, threshold chosen on 150 other requests | 71.7% | 90% | 2.75 s |

This did not pay off. Coming within one point of 7B meant sending 90% of requests there, which is slower than using 7B alone. The confidence signal does carry information: at a threshold of 0.9 it reaches 65.0% by escalating 26%, where escalating at random would give about 60%. But 7B takes only twice as long as 3B here, so there is little to save. The results also showed that 43 of the 300 small-model answers were not one of the 18 words. Escalating just those also gives 65.0%, with 14% sent to 7B. I added that check (`valid_answer`) after seeing this, so it still needs a test on new data.

Full tables: [reliability](reports/reliability.md), [escalation](reports/cascade.md).

## How it works

```mermaid
flowchart LR
    A[App] -->|key| C{Cached?}
    C -->|yes| A
    C -->|no| B{Budget left?}
    B -->|no| E[429]
    B -->|reserve the highest cost| R[Try targets in order]
    R --> X{Circuit open?}
    X -->|yes| N[Next target]
    X -->|no| P[Provider]
    P -->|timeout, 429, 5xx| T[Retry, then next target] --> X
    N --> X
    P -->|answer| S[Record the real cost] --> A
```

- **Budgets hold under parallel load.** The highest possible cost is reserved before a call and corrected afterwards. Spending is kept in SQLite, so a restart does not reset it.
- **Timeouts are charged as if billed**, because the provider may have done the work.
- **One deadline covers everything**: all retries, waits and fallbacks of a request.
- **The client's own mistakes are not retried.** An HTTP 400 comes straight back and does not count against the provider.
- **The cache is separate for each client** and only used at temperature 0.
- **Streams can fall back until the first bytes arrive.** After that, a broken stream is recorded as interrupted and never silently restarted.

## Run it

```bash
pip install -r requirements.txt
python -m gateway.demo        # simulated providers and traffic, then open http://127.0.0.1:8505
```

With real models, set the keys named in [gateway.toml](gateway.toml) and start the server:

```bash
export GATEWAY_KEY_WEB=choose-a-key GROQ_API_KEY=your-groq-key
uvicorn gateway.app:app --host 127.0.0.1 --port 8505
curl http://127.0.0.1:8505/v1/chat/completions -H "Authorization: Bearer choose-a-key" -H "Content-Type: application/json" \
  -d '{"model": "fast", "messages": [{"role": "user", "content": "Xin chào"}]}'
```

Any OpenAI client works with `base_url="http://127.0.0.1:8505/v1"`. The `x-gateway-*` response headers show which model answered and why. `/metrics` is in Prometheus format.

Docker: `docker build -t modelrouter . && docker run -p 127.0.0.1:8505:8505 -e GATEWAY_KEY_WEB=choose-a-key -e GROQ_API_KEY modelrouter`

Tests: `pip install -r requirements-dev.txt`, then `python -m unittest discover -s tests` and `python -m gateway.simulate`. The label `benchmark-llm` on a pull request repeats the Qwen comparison.

## Limits

- The outage test uses made-up failure rates. It shows what each mechanism does, not the uptime you would get from a real provider.
- Circuit breakers and the cache live in memory, so run one worker. Several would need Redis or similar.
- Budgets depend on the prices in `gateway.toml`. The Groq prices were checked on 9 November 2026.
- The gateway does not read a provider's `Retry-After` header.
- `/`, `/status` and `/metrics` need no key and show every client's usage. Keep them on an internal network.
- A retry after a timeout can make the provider do the same work twice.

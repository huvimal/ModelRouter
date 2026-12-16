# Retry, fallback and circuit breaker

2000 requests at 100 per second. The primary provider is completely down for requests 800 to 1400. Simulated providers, real gateway code, 0.5 s timeout.

| Setup | Answered | Answered during the outage | Median time | p95 time | p95 during the outage | Calls to primary | Calls to backup |
|---|---:|---:|---:|---:|---:|---:|---:|
| one provider, no retry | 66.5% | 0.0% | 54 ms | 502 ms | 502 ms | 2000 | 0 |
| one provider, 1 retry | 69.8% | 0.0% | 62 ms | 1036 ms | 1048 ms | 2671 | 0 |
| 1 retry and fallback | 100.0% | 100.0% | 62 ms | 1112 ms | 1145 ms | 2671 | 609 |
| 1 retry, fallback and circuit breaker | 100.0% | 100.0% | 61 ms | 145 ms | 156 ms | 1365 | 732 |

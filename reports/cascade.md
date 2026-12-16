# Confidence-based escalation

300 test requests in 18 classes. Threshold 1.000, chosen on 150 other requests.

| Setup | Accuracy | Sent to the large model | Model time per request |
|---|---:|---:|---:|
| Small model only | 56.0% | 0% | 1.00 s |
| Large model only | 72.0% | 100% | 1.93 s |
| Escalate when unsure | 71.7% | 90% | 2.75 s |
| Escalate the same share at random (expected) | 70.4% | 90% | 2.74 s |

Other thresholds on the same test requests, for information only:

| Threshold | Accuracy | Sent to the large model | Model time per request |
|---:|---:|---:|---:|
| 0.5 | 59.0% | 5% | 1.10 s |
| 0.7 | 60.7% | 11% | 1.23 s |
| 0.8 | 62.0% | 16% | 1.34 s |
| 0.9 | 65.0% | 26% | 1.53 s |
| 0.95 | 68.0% | 38% | 1.74 s |
| 0.99 | 70.0% | 52% | 2.01 s |

Escalating only answers that are not one of the 18 words, without using confidence: 65.0% accuracy, 14% sent to the large model, 1.27 s. This rule was added after seeing these results.

Check on the running gateway (route local-auto, threshold 0.9): 40 of 40 requests were routed as the table's method predicts, 13 went to the large model.

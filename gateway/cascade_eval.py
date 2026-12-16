"""Does confidence-based escalation give most of the large model's accuracy for less compute?

Run the gateway with the routes local-small, local-large and local-auto, set GATEWAY_KEY_BATCH, then:
python -m gateway.cascade_eval

Data: the Vietnamese part of MASSIVE (Amazon, CC BY 4.0), 18 kinds of assistant request.
The threshold is chosen on the dev questions only.
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
import time
from pathlib import Path

import httpx

DATASET = "mteb/amazon_massive_scenario"
KINDS = ["alarm", "audio", "calendar", "cooking", "datetime", "email", "general", "iot", "lists", "music", "news", "play", "qa", "recommendation", "social", "takeaway", "transport", "weather"]
HELP = {"audio": "volume", "general": "jokes, small talk, anything else", "iot": "lights, plugs, cleaning robots, coffee machines", "lists": "to-do and shopping lists", "music": "music likes and settings",
        "play": "start music, radio, podcasts, audiobooks, games", "qa": "facts, definitions, currency, stocks, maths", "recommendation": "places, events and films nearby", "takeaway": "food orders and delivery",
        "cooking": "recipes", "transport": "tickets, taxis, traffic, directions", "datetime": "current time, time zones", "social": "social media posts"}
PROMPT = "Classify the Vietnamese request to a voice assistant. Answer with exactly one word from this list and nothing else.\n" + "\n".join(f"- {k}" + (f": {HELP[k]}" if k in HELP else "") for k in KINDS)
DEV, TEST = 150, 300


def download(split: str) -> list[dict]:
    from datasets import load_dataset  # only needed here: pip install datasets
    return list(load_dataset(DATASET, "vi", split=split))


def sample(split: str, size: int) -> list[tuple[str, str]]:
    rows = sorted({(r["text"], r["label"]) for r in download(split)})
    return random.Random(815).sample(rows, size)


def label(text: str) -> str | None:
    found = re.findall(r"[a-z]+", (text or "").lower())
    return next((w for w in found if w in KINDS), None)


def combine(rows, threshold, check_label=False):
    """Accuracy, escalation rate and model seconds if doubtful answers went to the large model."""
    up = [r["confidence"] is None or r["confidence"] < threshold or (check_label and r["small"] is None) for r in rows]
    right = sum((r["large"] if u else r["small"]) == r["gold"] for r, u in zip(rows, up, strict=True))
    seconds = sum(r["small_s"] + (r["large_s"] if u else 0) for r, u in zip(rows, up, strict=True))
    return {"accuracy": right / len(rows), "escalated": sum(up) / len(rows), "seconds": seconds / len(rows)}


def choose(rows) -> float:
    """The cheapest threshold whose dev accuracy is within one point of the large model."""
    goal = sum(r["large"] == r["gold"] for r in rows) / len(rows) - 0.01
    steps = sorted({r["confidence"] for r in rows if r["confidence"] is not None} | {0.0, 1.01})
    return next(t for t in steps if combine(rows, t)["accuracy"] >= goal or t == steps[-1])


def report(dev, test, threshold, live=None) -> str:
    def share(rows, who):
        return sum(r[who] == r["gold"] for r in rows) / len(rows)
    picked = combine(test, threshold)
    mix = share(test, "small") + picked["escalated"] * (share(test, "large") - share(test, "small"))
    small_s, large_s = (sum(r[k] for r in test) / len(test) for k in ("small_s", "large_s"))
    lines = ["# Confidence-based escalation", "", f"{len(test)} test requests in {len(KINDS)} classes. Threshold {threshold:.3f}, chosen on {len(dev)} other requests.", "",
             "| Setup | Accuracy | Sent to the large model | Model time per request |", "|---|---:|---:|---:|",
             f"| Small model only | {share(test, 'small'):.1%} | 0% | {small_s:.2f} s |", f"| Large model only | {share(test, 'large'):.1%} | 100% | {large_s:.2f} s |",
             f"| Escalate when unsure | {picked['accuracy']:.1%} | {picked['escalated']:.0%} | {picked['seconds']:.2f} s |",
             f"| Escalate the same share at random (expected) | {mix:.1%} | {picked['escalated']:.0%} | {small_s + picked['escalated'] * large_s:.2f} s |", "",
             "Other thresholds on the same test requests, for information only:", "", "| Threshold | Accuracy | Sent to the large model | Model time per request |", "|---:|---:|---:|---:|"]
    for t in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
        r = combine(test, t)
        lines.append(f"| {t} | {r['accuracy']:.1%} | {r['escalated']:.0%} | {r['seconds']:.2f} s |")
    r = combine(test, 0.0, check_label=True)
    lines += ["", f"Escalating only answers that are not one of the {len(KINDS)} words, without using confidence: {r['accuracy']:.1%} accuracy, {r['escalated']:.0%} sent to the large model, {r['seconds']:.2f} s. "
              "This rule was added after seeing these results."]
    if live:
        lines += ["", live]
    return "\n".join(lines)


def main():
    http = httpx.Client(base_url=os.environ.get("GATEWAY_URL", "http://127.0.0.1:8505"), headers={"Authorization": f"Bearer {os.environ['GATEWAY_KEY_BATCH']}"}, timeout=600)

    def ask(route, text):
        started = time.perf_counter()
        response = http.post("/v1/chat/completions", json={"model": route, "temperature": 0, "max_tokens": 8, "logprobs": True, "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": text}]})
        response.raise_for_status()
        return label(response.json()["choices"][0]["message"]["content"]), time.perf_counter() - started, response

    from .core import confidence
    splits = {"dev": sample("validation", DEV), "test": sample("test", TEST)}
    data = {name: [{"text": t, "gold": g} for t, g in rows] for name, rows in splits.items()}
    for who in ("small", "large"):  # one model at a time, so that loading a model is not part of the timing
        ask(f"local-{who}", "khởi động")
        for name, rows in data.items():
            for row in rows:
                row[who], row[f"{who}_s"], response = ask(f"local-{who}", row["text"])
                if who == "small":
                    row["confidence"] = confidence(response.json())
            print(name, who, sum(r[who] == r["gold"] for r in rows), len(rows), file=sys.stderr, flush=True)
    threshold = choose(data["dev"])
    configured = float(os.environ.get("CONFIGURED_THRESHOLD", "0.9"))
    agree = escalated = 0
    for row in data["test"][:40]:
        _, _, response = ask("local-auto", row["text"])
        expected = row["confidence"] is None or row["confidence"] < configured
        actual = response.headers["x-gateway-escalated"] == "true"
        agree, escalated = agree + (expected == actual), escalated + actual
    live = f"Check on the running gateway (route local-auto, threshold {configured}): {agree} of 40 requests were routed as the table's method predicts, {escalated} went to the large model."
    text = report(data["dev"], data["test"], threshold, live)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/cascade.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    print("ROWS " + json.dumps(data, ensure_ascii=False), file=sys.stderr)


if __name__ == "__main__":
    main()

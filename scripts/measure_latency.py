"""Live end-to-end latency (PR-1) against the running stack: clean samples only (fallback answers are
discarded), spaced to stay under the Groq tokens-per-minute limit.

Usage: python scripts/measure_latency.py <label> <out.json>   (stack running; costs ~25K tokens)
"""
import json
import statistics
import sys
import time

import httpx

label, out_path = sys.argv[1], sys.argv[2]
base, headers = "http://localhost:8000", {"X-API-Key": "demo-mentor-key-2026"}
CASES = {
    "English": ("My package is delayed, can I get a refund? My order ID is ORD10007", 10),
    "Hindi": ("मेरा पैकेज देर हो गया है, क्या मुझे रिफंड मिल सकता है? मेरा ऑर्डर ORD10007 है", 8),
}
SPACING = 10.0  # ~1.3K tokens per chat and 8K tokens/minute -> at most ~6 requests a minute

report = {"label": label, "cases": {}}
with httpx.Client(timeout=90) as c:
    c.post(f"{base}/api/chat", json={"message": "hello"}, headers=headers)  # warm-up, not counted
    time.sleep(SPACING)
    for name, (message, n) in CASES.items():
        clean, dirty, sample = [], 0, None
        for _ in range(n):
            t = time.perf_counter()
            body = c.post(f"{base}/api/chat", json={"message": message}, headers=headers).json()
            secs = time.perf_counter() - t
            if body.get("llm_provider") == "groq":
                clean.append((secs, body.get("llm_latency_ms", 0) / 1000))
                sample = sample or body.get("response_localized")
            else:
                dirty += 1
            time.sleep(SPACING)
        times = sorted(s for s, _ in clean)
        row = {"n_clean": len(clean), "n_fallback_discarded": dirty, "sample_reply": sample}
        if times:
            row.update(
                mean=round(statistics.mean(times), 2), p50=round(statistics.median(times), 2),
                p95=round(times[max(0, int(round(0.95 * len(times))) - 1)], 2), max=round(times[-1], 2),
                over_3s=sum(t >= 3 for t in times), llm_mean=round(statistics.mean(l for _, l in clean), 2),
                raw=[round(t, 2) for t in times],
            )
        report["cases"][name] = row
        print(f"{label:<10}{name:<9}", {k: v for k, v in row.items() if k not in ("sample_reply",)}, flush=True)

with open(out_path, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

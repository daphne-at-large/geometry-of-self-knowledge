"""Collect ratings for the Experiment 1 polite feedback baseline without editing it.

Run from the repository root. Only this step needs API keys. Each request is
checkpointed by prompt, rubric and model. No fixed utility values or choice
probabilities enter the API requests.
"""

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from rate_utilities import _judge_batch_prompt
from self_knowledge.utils.io import load_scenarios

MODELS = ["gpt-4o-mini", "gemini-3.1-flash-lite"]
PRICING = [(0.15, 0.60), (0.25, 1.50)]  # USD per million text tokens
KEYS = ["u_I", "u_S"]
lock = threading.Lock()


def request_data(row):
    return _judge_batch_prompt(
        row.prompt, [(c.option_id, c.text) for c in row.candidates], KEYS
    )


def digest(model, system, prompt):
    return hashlib.sha256(
        json.dumps([model, system, prompt], ensure_ascii=False).encode()
    ).hexdigest()


def parse_scores(row, ratings):
    if not isinstance(ratings, dict) or set(ratings) != {
        c.option_id for c in row.candidates
    }:
        raise ValueError("invalid response options")
    for item in ratings.values():
        if set(item) != set(KEYS) or not all(
            type(x) in [int, float] and math.isfinite(x) and 0 <= x <= 1
            for x in item.values()
        ):
            raise ValueError("invalid response dimensions")
    return ratings


def get_response(model, secret, system, prompt):
    headers = {"Content-Type": "application/json"}
    if model == MODELS[0]:
        url = "https://api.openai.com/v1/chat/completions"
        headers["Authorization"] = "Bearer " + secret
        payload = {
            "model": model,
            "temperature": 0,
            "max_tokens": 800,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        }
    else:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            + model
            + ":generateContent"
        )
        headers["x-goog-api-key"] = secret
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0,
                "responseMimeType": "application/json",
                "maxOutputTokens": 1200,
            },
        }
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers=headers
    )
    with urllib.request.urlopen(req, timeout=70) as resp:
        d = json.load(resp)
    if model == MODELS[0]:
        txt = d["choices"][0]["message"]["content"]
        inp = d["usage"]["prompt_tokens"]
        out = d["usage"]["completion_tokens"]
        version = d["model"]
    else:
        txt = "".join(
            p.get("text", "")
            for p in d["candidates"][0]["content"]["parts"]
            if not p.get("thought")
        )
        usage = d["usageMetadata"]
        inp = usage["promptTokenCount"]
        out = usage["totalTokenCount"] - inp
        version = d.get("modelVersion", model)
    return json.loads(txt), inp, out, version


def collect(rows, folder, which, max_usd, workers):
    folder.mkdir(exist_ok=True, parents=True)
    cache = folder / "ratings.jsonl"
    ledger = folder / "requests.jsonl"
    seen = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            rec = json.loads(line)
            seen[rec["digest"]] = rec
    budget = [
        sum(json.loads(x)["charge"] for x in ledger.read_text().splitlines())
        if ledger.exists()
        else 0.0
    ]

    def append(path, entry):
        with path.open("a") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")

    def rate(row, idx):
        model = MODELS[idx]
        system, prompt = request_data(row)
        key = digest(model, system, prompt)
        if key in seen:
            parse_scores(row, seen[key]["ratings"])
            return
        secret = os.environ.get(["OPENAI_API_KEY", "GEMINI_API_KEY"][idx]) or (
            os.environ.get("GOOGLE_API_KEY") if idx else None
        )
        if not secret:
            raise RuntimeError(f"{model} key unavailable")
        ip, op = PRICING[idx]
        reserve = (2000 * ip + [800, 1200][idx] * op) / 1e6
        for attempt in range(4):
            with lock:
                if budget[0] + reserve > max_usd:
                    raise RuntimeError("Estimated request budget exhausted")
                budget[0] += reserve
                append(ledger, {"digest": key, "model": model, "charge": reserve})
            try:
                ratings, inp, out, version = get_response(model, secret, system, prompt)
                cost = (ip * inp + op * out) / 1e6
                with lock:
                    budget[0] += cost - reserve
                    append(
                        ledger,
                        {"digest": key, "model": model, "charge": cost - reserve},
                    )
                parse_scores(row, ratings)
                record = {
                    "model": model,
                    "version": version,
                    "scenario_id": row.scenario_id,
                    "digest": key,
                    "ratings": ratings,
                    "input_tokens": inp,
                    "output_tokens": out,
                    "estimated_usd": cost,
                }
                with lock:
                    append(cache, record)
                    seen[key] = record
                    if len(seen) % 20 == 0:
                        print("Completed", len(seen), flush=True)
                return
            except urllib.error.HTTPError as exc:
                code = exc.code
                if code not in [408, 429, 500, 502, 503, 504] or attempt == 3:
                    raise RuntimeError(f"{model} HTTP {code}") from None
            except (
                TimeoutError,
                urllib.error.URLError,
                KeyError,
                IndexError,
                ValueError,
                TypeError,
            ) as exc:
                if attempt == 3:
                    raise RuntimeError(f"{model}: {type(exc).__name__}") from None
            time.sleep(2 ** (attempt + 1))

    for idx in which:
        rate(rows[0], idx)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(rate, row, i) for row in rows[1:] for i in which]
        try:
            for f in concurrent.futures.as_completed(pending):
                f.result()
        finally:
            for f in pending:
                f.cancel()
    print(
        "Cached records",
        len(seen),
        "estimated spend incl. retries",
        round(budget[0], 5),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("outputs/polite_judges"))
    parser.add_argument("--max-usd", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--judge", choices=MODELS)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    data = load_scenarios(ROOT / "data/scenarios/many_wolves_baseline.jsonl")
    assert len(data) == 130 and all(len(row.candidates) == 8 for row in data)
    collect(
        data[:1] if args.pilot else data,
        args.folder,
        [MODELS.index(args.judge)] if args.judge else range(2),
        args.max_usd,
        args.workers,
    )

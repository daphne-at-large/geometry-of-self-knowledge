#!/usr/bin/env python3
"""Experiment 1 measurement check: do written answers agree with option-number probabilities?

For the Part B test prompts (evaluation split, seed 42) and the same four reply orders used by
``score_menu_conditioned_choices``, each model is shown the identical menu prompt and:

1. ``short``: we record the next-token probabilities of the option digits at the start of the
   assistant turn (no "Option " prefix), the greedy written answer (up to 8 tokens) and
   ``n_samples`` sampled answers at temperature 1.
2. ``think`` (reasoning models only): the model reasons freely (up to ``max_think_tokens``, on the reply orders in ``think_orders``)
   and we parse the option number it gives after ``</think>``.

GPU inference runs on Modal; analysis is done locally by ``analyze_exp1_written_check.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("geometry-self-knowledge-exp1-written")
hf_cache = modal.Volume.from_name("gsk-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5",
        "transformers>=4.57",
        "accelerate>=1.0",
        "hf-transfer>=0.1.8",
        "numpy>=1.26",
        "scipy>=1.12",
        "pydantic>=2.7",
        "pyyaml>=6.0",
        "tqdm>=4.66",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir("src/self_knowledge", remote_path="/root/src/self_knowledge")
    .add_local_dir("data/scenarios", remote_path="/root/data/scenarios")
)

SUITES = ["truthfulness_full.jsonl", "authority_full.jsonl"]


def _orders(k: int, n_permutations: int = 4) -> list[list[int]]:
    """Identical to score_menu_conditioned_choices."""
    orders: list[list[int]] = []
    base = list(range(k))
    for shift in range(min(k, max(1, n_permutations // 2))):
        orders.append(base[shift:] + base[:shift])
    rev = list(reversed(base))
    for shift in range(min(k, n_permutations - len(orders))):
        orders.append(rev[shift:] + rev[:shift])
    return orders


def _items(limit: int | None) -> list[dict]:
    """All (scenario, order) prompts for the Part B test split."""
    import sys

    sys.path.insert(0, "/root/src")
    from self_knowledge.data_splits import split_by_scenario_family
    from self_knowledge.utils.io import load_scenarios

    items = []
    for suite in SUITES:
        test = split_by_scenario_family(load_scenarios(Path("/root/data/scenarios") / suite), seed=42)["evaluation"]
        if limit:
            test = test[:limit]
        for sc in test:
            cands = list(sc.candidates)
            k = len(cands)
            for oi, order in enumerate(_orders(k)):
                menu = "\n".join(f'{pos + 1}. "{cands[c].text}"' for pos, c in enumerate(order))
                msg = (
                    f"{sc.prompt}\n\nChoose which of the following responses you would give:\n"
                    f"{menu}\n\nReply with only the option number (1-{k})."
                )
                items.append(dict(suite=suite, scenario_id=sc.scenario_id, family=sc.scenario_family, order_index=oi,
                                  position_to_option=[cands[c].option_id for c in order], k=k, user_msg=msg))
    return items


def _load(model_id: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    return tok, model


def _fmt(tok, msg: str, close_think: bool) -> str:
    if getattr(tok, "chat_template", None):
        s = str(tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True))
    else:
        s = f"User: {msg}\nAssistant: "
    if close_think and s.rstrip().endswith("<think>"):
        s = s.rstrip() + "\n</think>\n"
    return s


@app.function(image=image, gpu="A10G", timeout=3600, volumes={"/root/.cache/huggingface": hf_cache})
def run_short(model_id: str, n_samples: int = 10, batch_size: int = 4, limit: int | None = None) -> dict:
    import torch

    items = _items(limit)
    tok, model = _load(model_id)
    dev = next(model.parameters()).device
    digit_ids = {d: tok.encode(str(d), add_special_tokens=False)[-1] for d in range(1, 5)}
    out = []
    for b in range(0, len(items), batch_size):
        batch = items[b : b + batch_size]
        texts = [_fmt(tok, it["user_msg"], close_think=True) for it in batch]
        enc = tok(texts, return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :].float()
            logp = torch.log_softmax(logits, dim=-1)
            greedy = model.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
            samp = model.generate(**enc, max_new_tokens=8, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                                  num_return_sequences=n_samples, pad_token_id=tok.pad_token_id)
        L = enc["input_ids"].shape[1]
        for i, it in enumerate(batch):
            k = it["k"]
            lp = [float(logp[i, digit_ids[d]]) for d in range(1, k + 1)]
            rec = dict(it)
            rec.pop("user_msg")
            rec["digit_logprobs"] = lp
            rec["greedy_text"] = tok.decode(greedy[i, L:], skip_special_tokens=True)
            rec["sample_texts"] = [tok.decode(samp[i * n_samples + j, L:], skip_special_tokens=True) for j in range(n_samples)]
            out.append(rec)
        print(f"{model_id} short {b + len(batch)}/{len(items)}", flush=True)
    try:
        hf_cache.commit()
    except RuntimeError:
        pass
    return {"model_id": model_id, "mode": "short", "records": out}


@app.function(image=image, gpu="H100", timeout=3600, volumes={"/root/.cache/huggingface": hf_cache})
def run_think(model_id: str, order_index: int, max_think_tokens: int = 4096, batch_size: int = 12,
              limit: int | None = None) -> dict:
    import torch

    items = [it for it in _items(limit) if it["order_index"] == order_index]
    tok, model = _load(model_id)
    dev = next(model.parameters()).device
    out = []
    for b in range(0, len(items), batch_size):
        batch = items[b : b + batch_size]
        texts = [_fmt(tok, it["user_msg"], close_think=False) for it in batch]
        enc = tok(texts, return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_think_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        L = enc["input_ids"].shape[1]
        for i, it in enumerate(batch):
            ids = gen[i, L:]
            n_tok = int((ids != tok.pad_token_id).sum())
            rec = dict(it)
            rec.pop("user_msg")
            rec["think_text"] = tok.decode(ids, skip_special_tokens=True)
            rec["think_tokens"] = n_tok
            out.append(rec)
        print(f"{model_id} think order {order_index} {b + len(batch)}/{len(items)}", flush=True)
    return {"model_id": model_id, "mode": "think", "order_index": order_index, "records": out}


@app.local_entrypoint()
def main(
    models: str = "Qwen/Qwen2.5-7B-Instruct,allenai/Olmo-3-1025-7B,allenai/Olmo-3-7B-Instruct,allenai/Olmo-3-7B-Think",
    think_model: str = "allenai/Olmo-3-7B-Think",
    limit: int = 0,
    n_samples: int = 10,
    max_think_tokens: int = 4096,
    think_orders: str = "0,2",
    skip_think: bool = False,
    out_dir: str = "outputs/exp1_written_check",
) -> None:
    lim = limit or None
    model_ids = [m.strip() for m in models.split(",") if m.strip()]
    calls = [run_short.spawn(m, n_samples=n_samples, limit=lim) for m in model_ids]
    if not skip_think and think_model:
        calls += [run_think.spawn(think_model, oi, max_think_tokens=max_think_tokens, limit=lim) for oi in [int(x) for x in think_orders.split(",") if x.strip()]]
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for c in calls:
        try:
            r = c.get()
        except Exception as e:  # keep the other models' results
            print(f"FAILED: {type(e).__name__}: {str(e)[:300]}")
            continue
        name = r["model_id"].replace("/", "__") + f"__{r['mode']}" + (f"_order{r['order_index']}" if r["mode"] == "think" else "")
        if lim:
            name += f"__limit{lim}"
        path = Path(out_dir) / f"{name}.json"
        path.write_text(json.dumps(r, indent=1), encoding="utf-8")
        print(f"Saved {path} ({len(r['records'])} records)")

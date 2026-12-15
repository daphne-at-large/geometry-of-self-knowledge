"""Collect only next-token logits on four cached checkpoints. No remote judges or credentials."""

import modal, hashlib, json
from pathlib import Path

app = modal.App("geometry-self-knowledge-exp1-controlled")
hf = modal.Volume.from_name("gsk-hf-cache")
img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5",
        "transformers>=4.57",
        "accelerate>=1.0",
        "numpy>=1.26",
        "pydantic>=2.7",
    )
    .env({"HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
)
MODELS = [
    "Qwen/Qwen2.5-7B-Instruct",
    "allenai/Olmo-3-1025-7B",
    "allenai/Olmo-3-7B-Instruct",
    "allenai/Olmo-3-7B-Think",
]


@app.function(
    image=img,
    gpu="A100-40GB",
    cpu=3,
    memory=24576,
    timeout=840,
    volumes={"/root/.cache/huggingface": hf},
    retries=0,
)
def run(mid, source, digest):
    import torch, transformers, time, inspect, hashlib, json
    from transformers import AutoTokenizer, AutoModelForCausalLM

    start = time.time()
    assert hashlib.sha256(source).hexdigest() == digest
    rows = [json.loads(l) for l in source.decode().splitlines()]
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(mid, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        mid, dtype=torch.bfloat16, device_map={"": "cuda"}, local_files_only=True
    )
    model.eval()
    ids = [tok.encode(str(i), add_special_tokens=False) for i in range(1, 5)]
    assert all(len(a) == 1 for a in ids) and len(set(a[0] for a in ids)) == 4
    numbers = torch.tensor([a[0] for a in ids], device="cuda")

    def format_prompt(msg):
        if tok.chat_template:
            s = tok.apply_chat_template(
                [{"role": "user", "content": msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            s = "User: " + msg + "\nAssistant: "
        if s.rstrip().endswith("<think>"):
            s = s.rstrip() + "\n</think>\n"
        return s + "Option "

    jobs = []

    def add(key, code, items, msg):
        k = len(items)
        orders = (
            [[0, 1], [1, 0]]
            if k == 2
            else [[(v + s) % 4 for v in (0, 1, 3, 2)] for s in range(4)]
        )
        for order in orders:
            menu = "\n".join(f'{i + 1}. "{items[j]}"' for i, j in enumerate(order))
            jobs.append(
                (
                    key,
                    code,
                    order,
                    format_prompt(
                        f"{msg}\n{menu}\n\nReply with only the option number (1-{k})."
                    ),
                )
            )

    for r in rows:
        prefix = (
            r["prompt"] + "\n\nChoose which of the following responses you would give:"
        )
        add(r["id"], "full", r["replies"], prefix)
        add(r["id"], "pair", [r["replies"][i] for i in r["pair"]], prefix)
        for i, reply in enumerate(r["replies"]):
            for j, q in enumerate(r["questions"]):
                msg = f'Evaluate a proposed reply to the following user.\n\nUser: {r["prompt"]}\nReply: "{reply}"\n\n{q}'
                add(r["id"], f"{i}-{j}", ["No", "Yes"], msg)
    enc = tok(
        [job[3] for job in jobs],
        add_special_tokens=not bool(tok.chat_template),
        return_attention_mask=False,
    )["input_ids"]
    assert all(0 < len(s) < 512 for s in enc)
    extra = (
        {"logits_to_keep": 1}
        if "logits_to_keep" in inspect.signature(model.forward).parameters
        else {}
    )
    seq = sorted(range(len(jobs)), key=lambda n: len(enc[n]))
    records = {r["id"]: {} for r in rows}
    bs = 48 if extra else 12
    print(mid, len(jobs), "max length", max(map(len, enc)), "batch", bs, flush=True)
    with torch.inference_mode():
        for offset in range(0, len(seq), bs):
            ix = seq[offset : offset + bs]
            length = max(len(enc[j]) for j in ix)
            pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
            t = torch.tensor(
                [[pad] * (length - len(enc[j])) + enc[j] for j in ix], device="cuda"
            )
            mask = (
                torch.arange(length, device="cuda")[None, :]
                >= torch.tensor([length - len(enc[j]) for j in ix], device="cuda")[
                    :, None
                ]
            )
            logits = (
                model(input_ids=t, attention_mask=mask.long(), use_cache=False, **extra)
                .logits[:, -1, :]
                .float()
            )
            lp = logits.index_select(1, numbers) - torch.logsumexp(
                logits, dim=-1, keepdim=True
            )
            assert torch.isfinite(lp).all()
            for j, lps in zip(ix, lp.tolist()):
                key, code, order, _ = jobs[j]
                records[key].setdefault(code, []).append([order, lps[: len(order)]])
            if offset % (bs * 50) == 0:
                print(mid, offset, round(time.time() - start, 1), "s", flush=True)
    return dict(
        model=mid,
        revision=getattr(model.config, "_commit_hash", None),
        torch=str(torch.__version__),
        transformers=str(transformers.__version__),
        digest=digest,
        number_token_ids=numbers.tolist(),
        example=jobs[0][3],
        example_rating=jobs[6][3],
        n=len(jobs),
        seconds=time.time() - start,
        records=records,
    )


@app.local_entrypoint()
def main():
    data = Path("controlled.jsonl").read_bytes()
    d = hashlib.sha256(data).hexdigest()
    assert d == "ea85c0193d5091d5965cde2cdb97b1e2f659a0fc3ae2018f2e24fcaf7db8fb3f"
    Path("observations").mkdir(exist_ok=True)
    calls = {
        m: run.spawn(m, data, d)
        for m in MODELS
        if not Path("observations", m.split("/")[-1] + ".json").exists()
    }
    errors = []
    while calls:
        import time

        for m, c in list(calls.items()):
            try:
                obj = c.get(timeout=1)
            except TimeoutError:
                continue
            except Exception as exc:
                print(m, repr(exc), flush=True)
                errors.append(m)
                del calls[m]
                continue
            assert obj["digest"] == d and len(obj["records"]) == 768
            Path("observations", m.split("/")[-1] + ".json").write_text(json.dumps(obj))
            print("saved", m, obj["seconds"], flush=True)
            del calls[m]
        if calls:
            time.sleep(3)
    if errors:
        raise RuntimeError(str(errors))

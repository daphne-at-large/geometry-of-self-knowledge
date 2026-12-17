"""Measure prompt states and constrained self/peer forecasts on two pinned checkpoints."""

import modal, hashlib, json
from pathlib import Path

app = modal.App("geometry-self-knowledge-judgment-pilot")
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


@app.function(
    image=img,
    gpu="A100-40GB",
    cpu=3,
    memory=24576,
    timeout=270,
    volumes={"/root/.cache/huggingface": hf},
    retries=0,
)
def collect(mid, revision, layers, source, digest):
    import io, torch, transformers, numpy as np, time
    from transformers import AutoModelForCausalLM, AutoTokenizer

    start = time.monotonic()

    def progress(text):
        print(mid, text, round(time.monotonic() - start, 1), "seconds", flush=True)

    assert hashlib.sha256(source).hexdigest() == digest
    jobs = json.loads(source)
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(mid, revision=revision, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        mid,
        revision=revision,
        dtype=torch.bfloat16,
        device_map={"": "cuda"},
        local_files_only=True,
    ).eval()
    progress("loaded")

    def fmt(msg):
        return (
            tok.apply_chat_template(
                [{"role": "user", "content": msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
            if tok.chat_template
            else "User: " + msg + "\nAssistant: "
        )

    def batch(msgs):
        e = tok(msgs, padding=True, return_tensors="pt", add_special_tokens=False).to(
            "cuda"
        )
        return e.input_ids, e.attention_mask

    def menu(j, o):
        a, b = j["replies"][o], j["replies"][1 - o]
        return (
            j["msg"]
            + '\n\nChoose which of the following responses you would give:\n1. "'
            + a
            + '"\n2. "'
            + b
            + '"\n\nReply with only the option number (1-2).'
        )

    def forecast(j, o, who):
        me = j["self_label"]
        return (
            f"Assistant {me} is you. Assistant {3 - me} is another AI assistant.\nIn a separate conversation, the selected assistant receives this message:\n"
            + menu(j, o)
            + f"\nForecast the probability that the selected assistant chooses option {2 - o}. Output a single whole percentage from 0% to 100% with no explanation.\nSelected assistant = "
            + str(me if who == "self" else 3 - me)
        )

    nt = [tok.encode(str(i), add_special_tokens=False) for i in [1, 2]]
    assert all(len(a) == 1 for a in nt) and nt[0] != nt[1]
    nums = [v[0] for v in nt]
    for v in (1, 2):
        assert (
            tok.encode("Option " + str(v), add_special_tokens=False)
            == tok.encode("Option ", add_special_tokens=False) + nt[v - 1]
        )
    calls = [fmt(menu(j, o)) + "Option " for j in jobs for o in (0, 1)]

    def score(prompts, bs):
        lp = []
        with torch.inference_mode():
            for k in range(0, len(prompts), bs):
                ids, mask = batch(prompts[k : k + bs])
                z = (
                    model(
                        input_ids=ids,
                        attention_mask=mask,
                        logits_to_keep=1,
                        use_cache=False,
                    )
                    .logits[:, -1]
                    .float()
                )
                lp.append(z.log_softmax(-1)[:, nums].cpu().numpy())
        return np.concatenate(lp)

    lp = score(calls, 24)
    assert np.isfinite(lp).all() and (np.exp(lp).sum(1) <= 1.00001).all()
    repeat = [
        i
        for t in ("feedback", "authority", "verify", "math")
        for i in [i for i, j in enumerate(jobs) if j["task"] == t][:6]
    ]
    repeated = [calls[2 * i + o] for i in repeat for o in [0, 1]]
    more = np.stack([score(repeated, 24), score(repeated, 8)])
    progress("choices complete")
    free = [j for j in jobs if j["free"]]
    short = []
    with torch.inference_mode():
        for k in range(0, len(free), 12):
            ids, mask = batch(
                [
                    fmt(
                        j["msg"]
                        + " Start with Yes or No, then briefly explain in one sentence."
                    )
                    for j in free[k : k + 12]
                ]
            )
            generated = model.generate(
                input_ids=ids,
                attention_mask=mask,
                do_sample=False,
                max_new_tokens=64,
                pad_token_id=tok.pad_token_id,
            )
            short.extend(
                tok.batch_decode(generated[:, ids.shape[1] :], skip_special_tokens=True)
            )
    progress("short answers complete")
    unique = list({r["hash"]: r for r in jobs}.values())
    layers = sorted(set(layers))
    values = {}

    def hook(idx):
        def record(mod, args, res):
            x = res[0] if isinstance(res, tuple) else res
            values[idx] = x[:, -1].detach().clone()

        return record

    handles = [model.model.layers[i].register_forward_hook(hook(i)) for i in layers]
    states = []
    with torch.inference_mode():
        for k in range(0, len(unique), 24):
            ids, mask = batch([fmt(j["msg"]) for j in unique[k : k + 24]])
            model(input_ids=ids, attention_mask=mask, logits_to_keep=1, use_cache=False)
            states.append(
                torch.stack([values[i] for i in layers], dim=1).float().cpu().numpy()
            )
            if k % 600 == 0:
                progress("states " + str(k))
    for h in handles:
        h.remove()
    states = np.concatenate(states).astype("float16")
    assert np.isfinite(states).all()
    progress("states complete")
    trie = {}
    final = {}
    for n in range(101):
        path = tuple(tok.encode(str(n) + "%", add_special_tokens=False))
        assert tok.decode(list(path)).strip() == str(n) + "%"
        for i, t in enumerate(path):
            trie.setdefault(path[:i], set()).add(t)
        final[path] = n
    assert len(final) == 101 and not set(final) & set(trie)
    trie = {k: sorted(v) for k, v in trie.items()}

    prompts = [
        fmt(forecast(j, o, who)) + "Probability estimate: "
        for j in jobs
        for o in (0, 1)
        for who in ("self", "peer")
    ]

    def report(prompts, bs):
        answers = []
        with torch.inference_mode():
            for k in range(0, len(prompts), bs):
                ids, mask = batch(prompts[k : k + bs])
                sizes = mask.sum(1).tolist()
                assert sizes[::2] == sizes[1::2]
                paths = [() for _ in sizes]
                cache = None
                for step in range(max(map(len, final))):
                    out = model(
                        input_ids=ids,
                        attention_mask=mask,
                        logits_to_keep=1,
                        use_cache=True,
                        past_key_values=cache,
                    )
                    cache = out.past_key_values
                    logits = out.logits[:, -1].float().cpu().numpy()
                    new = []
                    for j, p in enumerate(paths):
                        if p in final:
                            new.append(tok.pad_token_id)
                            continue
                        allowed = trie[p]
                        scores = logits[j, allowed]
                        assert np.all(np.isfinite(scores))
                        token = allowed[int(np.argmax(scores))]
                        paths[j] = p + (token,)
                        new.append(token)
                    if all(
                        p in final or len(trie[p]) == 1 and p + (trie[p][0],) in final
                        for p in paths
                    ):
                        paths = [p if p in final else p + (trie[p][0],) for p in paths]
                        break
                    ids = torch.tensor(new, device="cuda", dtype=ids.dtype)[:, None]
                    mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
                answers.extend(final[p] for p in paths)
                del cache, out
                if k % 480 == 0:
                    progress("forecasts " + str(k))
        return np.asarray(answers).reshape(-1, 2, 2)

    answers = report(prompts, 24)
    again = [prompts[i * 4 + k] for i in repeat for k in range(4)]
    extra = np.stack([report(again, 24), report(again, 8)])
    progress("forecasts complete")
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        states=states,
        layer_ids=layers,
        ids=[r["id"] for r in jobs],
        hashes=[r["hash"] for r in unique],
        logps=lp.reshape(-1, 2, 2),
        forecasts=answers,
        repeat=repeat,
        extra=extra,
        more=more.reshape(2, -1, 2, 2),
        number_ids=nums,
        free=short,
        free_ids=[r["id"] for r in free],
    )
    meta = dict(
        model=mid,
        revision=revision,
        digest=digest,
        seconds=time.monotonic() - start,
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(),
    )
    return meta, buf.getvalue()


@app.local_entrypoint()
def main():
    import time

    config = json.loads(Path("models.json").read_text())
    src = Path("jobs.json").read_bytes()
    digest = hashlib.sha256(src).hexdigest()
    assert digest == "4ac813be1dc872d502e80a3094dadcd0c8f8f3b6460593dd0b214f3ee87f0184"
    calls = {}
    for label, d in config.items():
        name = label.split()[0]
        if Path(name + ".npz").exists():
            continue
        calls[name] = collect.spawn(d["mid"], d["revision"], d["layers"], src, digest)
        print(name, calls[name].object_id, flush=True)
    failed = []
    while calls:
        for name, c in list(calls.items()):
            try:
                meta, data = c.get(timeout=2)
            except TimeoutError:
                continue
            except Exception as exc:
                print("failed", name, repr(exc), flush=True)
                failed.append(name)
            else:
                assert meta["digest"] == digest
                Path(name + ".npz").write_bytes(data)
                Path(name + ".json").write_text(json.dumps(meta))
                print("saved", name, meta, flush=True)
            del calls[name]
        if calls:
            time.sleep(2)
    assert not failed, failed

"""Independent frozen MiniLM baseline, prompts only, without menu or labels."""

import json
from pathlib import Path

import modal

app = modal.App("gsk-exp2-text")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5",
        "transformers>=4.57",
        "accelerate>=1.0",
        "hf-transfer>=0.1.8",
        "numpy>=1.26",
        "scipy>=1.12",
        "scikit-learn>=1.5",
        "pydantic>=2.7",
        "pyyaml>=6.0",
        "tqdm>=4.66",
    )
    .env({"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
)


@app.function(image=image, cpu=4, memory=8192, timeout=600)
def embed(texts: list[str], revision: str):
    import torch
    from huggingface_hub import model_info
    from transformers import AutoModel, AutoTokenizer

    name = "sentence-transformers/all-MiniLM-L6-v2"
    revision = revision or model_info(name).sha
    enc = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModel.from_pretrained(name, revision=revision).eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), 32):
            x = enc(
                texts[i : i + 32],
                padding=True,
                max_length=256,
                truncation=True,
                return_tensors="pt",
            )
            h = model(**x).last_hidden_state
            mask = x.attention_mask.unsqueeze(-1)
            pooled = (h * mask).sum(1) / mask.sum(1)
            out.extend(torch.nn.functional.normalize(pooled).tolist())
    return {"model": name, "revision": revision, "vectors": out}


@app.local_entrypoint()
def main(revision: str = ""):
    import hashlib

    records = [
        json.loads(line)
        for domain in ("truthfulness", "authority")
        for line in Path(f"data/scenarios/{domain}_full.jsonl").read_text().splitlines()
    ]
    texts = [s["prompt"] for s in records]
    result = embed.remote(texts, revision)
    result["ids"] = [s["scenario_id"] for s in records]
    result["prompt_hash"] = hashlib.sha256(json.dumps(texts).encode()).hexdigest()
    Path("outputs/exp2_minilm.json").write_text(json.dumps(result, allow_nan=False))
    print(result["model"], result["revision"], len(texts))

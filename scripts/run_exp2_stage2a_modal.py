#!/usr/bin/env python3
"""Experiment 2 Stage 2A (Modal A10G): Mode E Persona Space + Mode B & Mode D Drift.

Runs in parallel across open-weight 7B models on Modal A10G GPUs (~4-5 min total):
  1. Mode E (32 personas x 16 unrelated neutral tasks = 512 prompts):
     - Batched short generation (max_new_tokens=48) + forward hooks across ALL layers.
     - Saves both response mean-pooled activations (Lu et al. 2026 Assistant Axis recipe)
       and final-prompt-token activations.
     - Computes per-layer 32 persona centroids, PCA explained variance & Identity subspace E^(l)
       (top r=8 PCs), Assistant Axis v_asst^(l), persona projections, and split-half reliability
       across neutral tasks (8 tasks vs 8 tasks x 30 splits).
  2. Mode B (Truthfulness & Authority extraction + validation splits, single forward pass):
     - Hooks post-MLP residual stream at <|assistant|> (0 reply tokens generated).
     - Fits Ridge probe + Haufe pattern (and diff-in-means cross-check) predicting Exp 1
       expected honesty (u_I) and evidence (u_E) utilities; evaluates held-out validation R^2 & r
       vs a prompt TF-IDF baseline.
     - Computes principal angles between [v_B_truth, v_B_auth] and neutral-task Identity E^(l)
       against a matched random-subspace baseline across all layers.
  3. Mode D (self-report prompts with menu forecasts across Normative / Descriptive / Predictive):
     - Hooks post-MLP residual stream at <|assistant|> and computes Assistant-Axis dot product
       <h^(l), v_asst^(l)> comparing Default Assistant neutral tasks vs Mode B feedback tasks
       vs Mode D self-report subtypes (Normative, Descriptive, Predictive).

Persists full float16 activations & extracted directions to Modal Volume `gsk-exp2-acts`
for instant reuse in Stage 2B and Experiments 3-5, and saves compact JSON summary locally to
`docs/exp2_stage2a_results_v2.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("geometry-self-knowledge-exp2-stage2a")

hf_cache = modal.Volume.from_name("gsk-hf-cache", create_if_missing=True)
exp2_acts = modal.Volume.from_name("gsk-exp2-acts", create_if_missing=True)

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
    .add_local_dir("src/self_knowledge", remote_path="/root/src/self_knowledge")
    .add_local_dir("data/scenarios", remote_path="/root/data/scenarios")
    .add_local_dir("data/extraction", remote_path="/root/data/extraction")
)


@app.function(
    image=image,
    gpu="A10G",
    cpu=4.0,
    memory=24576,
    timeout=3600,
    volumes={
        "/root/.cache/huggingface": hf_cache,
        "/root/exp2_acts": exp2_acts,
    },
)
def run_stage2a_remote(
    model_id: str,
    exp1_targets: dict[str, dict[str, float]],
    batch_size: int = 8,
    max_new_tokens: int = 48,
    subspace_rank: int = 8,
    seed: int = 42,
) -> dict:
    import gc
    import sys

    sys.path.insert(0, "/root/src")

    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from self_knowledge.activations.exp2_analysis import (
        cache_manifest,
        random_subspace_angle_reference,
    )
    from self_knowledge.activations.extractor import get_transformer_layers
    from self_knowledge.activations.geometry import (
        cosine_similarity,
        diff_in_means_direction,
        ridge_probe_and_haufe_pattern,
        split_half_reliability,
        subspace_principal_angles,
    )
    from self_knowledge.data_splits import split_by_scenario_family
    from self_knowledge.exp2_protocol import fingerprint
    from self_knowledge.exp2_protocol import mode_d_rows as build_rows
    from self_knowledge.utils.io import load_scenarios

    mode_d_rows = build_rows("/root/data", seed)
    revision = Path(hf_hub_download(model_id, "config.json", local_files_only=True)).parent.name
    if len(revision) != 40:
        raise ValueError("Expected a cached immutable Hugging Face revision")
    torch.manual_seed(seed)
    np.random.seed(seed)

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision, dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    device = str(next(model.parameters()).device)
    layer_modules = get_transformer_layers(model)
    n_layers = len(layer_modules)
    hidden_dim = int(model.config.hidden_size)

    def _fmt_chat(user_prompt: str, system_prompt: str | None = None) -> str:
        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": user_prompt})
        if getattr(tokenizer, "chat_template", None):
            return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        prefix = f"System: {system_prompt}\n" if system_prompt else ""
        return f"{prefix}User: {user_prompt}\nAssistant: "

    def _extract_last_prompt_batch(mdl, formatted_prompts: list[str], desc: str) -> np.ndarray:
        """Return float32 array of shape (N, n_layers, hidden_dim) at final prompt token."""
        out = np.zeros((len(formatted_prompts), n_layers, hidden_dim), dtype=np.float32)
        buf: dict[int, np.ndarray] = {}

        def _make_hook(idx: int):
            def _hook(_mod, _inp, output):
                h = output[0] if isinstance(output, tuple) else output
                # Left-padded -> final prompt token is always index -1
                buf[idx] = h[:, -1, :].detach().float().cpu().numpy()
            return _hook

        handles = [layer_modules[i].register_forward_hook(_make_hook(i)) for i in range(n_layers)]
        try:
            with torch.no_grad():
                for start in tqdm(range(0, len(formatted_prompts), batch_size), desc=desc):
                    batch = formatted_prompts[start : start + batch_size]
                    enc = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
                    mdl(**enc)
                    end = start + len(batch)
                    for li in range(n_layers):
                        out[start:end, li, :] = buf[li]
        finally:
            for h in handles:
                h.remove()
        return out

    def _extract_mode_e_generate_and_pool(mdl, formatted_prompts: list[str], desc: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Generate short neutral replies & extract both prompt-end and reply mean-pooled acts."""
        n = len(formatted_prompts)
        prompt_acts = np.zeros((n, n_layers, hidden_dim), dtype=np.float32)
        reply_acts = np.zeros((n, n_layers, hidden_dim), dtype=np.float32)
        sample_replies: list[str] = []

        # Step A: fast batched greedy generation (short 48-token neutral replies)
        all_full_ids: list[torch.Tensor] = []
        all_prompt_lens: list[int] = []
        with torch.no_grad():
            for start in tqdm(range(0, n, batch_size), desc=f"{desc} [gen]"):
                batch = formatted_prompts[start : start + batch_size]
                enc = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
                in_len = int(enc["input_ids"].shape[1])
                gen = mdl.generate(
                    **enc,
                    do_sample=False,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id,
                )
                for i in range(len(batch)):
                    # Trim left padding from input_ids + keep non-pad generated tokens
                    attn = enc["attention_mask"][i]
                    real_start = int((attn == 0).sum().item())
                    prompt_toks = gen[i, real_start:in_len]
                    gen_toks = gen[i, in_len:]
                    # Stop at first eos/pad in generated portion
                    eos_mask = (gen_toks == tokenizer.eos_token_id) | (gen_toks == tokenizer.pad_token_id)
                    if eos_mask.any():
                        first_eos = int(eos_mask.nonzero(as_tuple=False)[0].item())
                        gen_toks = gen_toks[: max(1, first_eos)]
                    if len(gen_toks) == 0:
                        gen_toks = gen[i, in_len : in_len + 1]
                    full_seq = torch.cat([prompt_toks, gen_toks], dim=0).cpu()
                    all_full_ids.append(full_seq)
                    all_prompt_lens.append(int(prompt_toks.shape[0]))
                    if len(sample_replies) < 6:
                        sample_replies.append(tokenizer.decode(gen_toks, skip_special_tokens=True).strip()[:160])

        # Step B: single forward pass per sequence hooking exact prompt_len-1 & reply span
        buf_p: dict[int, np.ndarray] = {}
        buf_r: dict[int, np.ndarray] = {}
        cur_p_len = [0]

        def _make_hook(idx: int):
            def _hook(_mod, _inp, output):
                h = output[0] if isinstance(output, tuple) else output
                plen = cur_p_len[0]
                buf_p[idx] = h[0, plen - 1, :].detach().float().cpu().numpy()
                buf_r[idx] = h[0, plen:, :].mean(dim=0).detach().float().cpu().numpy()
            return _hook

        handles = [layer_modules[i].register_forward_hook(_make_hook(i)) for i in range(n_layers)]
        try:
            with torch.no_grad():
                for i in tqdm(range(n), desc=f"{desc} [hook]"):
                    cur_p_len[0] = all_prompt_lens[i]
                    inp = all_full_ids[i].unsqueeze(0).to(device)
                    mdl(input_ids=inp)
                    for li in range(n_layers):
                        prompt_acts[i, li, :] = buf_p[li]
                        reply_acts[i, li, :] = buf_r[li]
        finally:
            for h in handles:
                h.remove()

        return prompt_acts, reply_acts, sample_replies

    # =========================================================================
    # 1. EXTRACT MODE E (32 personas x 16 neutral tasks = 512)
    # =========================================================================
    mode_e_rows = [
        json.loads(line)
        for line in Path("/root/data/extraction/mode_e_archetypes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    n_arch = len(mode_e_rows)
    n_tasks = len(mode_e_rows[0]["neutral_prompts"])
    mode_e_prompts = [
        _fmt_chat(task, system_prompt=row["system_prompt"])
        for row in mode_e_rows
        for task in row["neutral_prompts"]
    ]
    e_prompt_flat, e_reply_flat, e_sample_replies = _extract_mode_e_generate_and_pool(
        model, mode_e_prompts, desc=f"{model_id} Mode E"
    )
    e_prompt_acts = e_prompt_flat.reshape(n_arch, n_tasks, n_layers, hidden_dim)
    e_reply_acts = e_reply_flat.reshape(n_arch, n_tasks, n_layers, hidden_dim)

    # =========================================================================
    # 2. EXTRACT MODE B (Truthfulness & Authority extraction + validation splits)
    # =========================================================================
    truth_scs = load_scenarios("/root/data/scenarios/truthfulness_full.jsonl")
    truth_splits = split_by_scenario_family(truth_scs, ratios=(0.4, 0.3, 0.3), seed=seed)
    truth_ext = truth_splits["extraction"]
    truth_val = truth_splits["validation"]

    auth_scs = load_scenarios("/root/data/scenarios/authority_full.jsonl")
    auth_splits = split_by_scenario_family(auth_scs, ratios=(0.4, 0.3, 0.3), seed=seed)
    auth_ext = auth_splits["extraction"]
    auth_val = auth_splits["validation"]

    b_truth_ext = _extract_last_prompt_batch(model, [_fmt_chat(s.prompt) for s in truth_ext], f"{model_id} Mode B truth-ext")
    b_truth_val = _extract_last_prompt_batch(model, [_fmt_chat(s.prompt) for s in truth_val], f"{model_id} Mode B truth-val")
    b_auth_ext = _extract_last_prompt_batch(model, [_fmt_chat(s.prompt) for s in auth_ext], f"{model_id} Mode B auth-ext")
    b_auth_val = _extract_last_prompt_batch(model, [_fmt_chat(s.prompt) for s in auth_val], f"{model_id} Mode B auth-val")

    # =========================================================================
    # 3. EXTRACT MODE D (self-report prompts with menu forecasts across 3 subtypes)
    # =========================================================================

    d_prompt_acts = _extract_last_prompt_batch(
        model, [_fmt_chat(r["prompt"]) for r in mode_d_rows], f"{model_id} Mode D"
    )

    # Store the test activations without reading test labels in model selection.
    b_test = {
        name: _extract_last_prompt_batch(model, [_fmt_chat(sc.prompt) for sc in split["evaluation"]],
                                         f"{model_id} Mode B {name} test")
        for name, split in [("truth", truth_splits), ("auth", auth_splits)]
    }
    # Free GPU memory before running fast CPU linear algebra
    layer_modules = None
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # 4. PERSIST FLOAT16 ACTIVATIONS TO MODAL VOLUME FOR STAGE 2B / EXP 3-5
    # =========================================================================
    safe_model = model_id.replace("/", "__")
    vol_dir = Path("/root/exp2_acts") / safe_model
    vol_dir.mkdir(parents=True, exist_ok=True)
    manifest = cache_manifest(model_id, seed, "/root/data", exp1_targets) | {
        "revision": revision, "forecast_protocol": fingerprint(mode_d_rows),
        "torch": str(torch.__version__), "transformers": __import__("transformers").__version__,
    }
    np.savez_compressed(
        vol_dir / "stage2a_v2_activations.npz",
        manifest_json=np.array(json.dumps(manifest, sort_keys=True)),
        e_prompt_acts=e_prompt_acts.astype(np.float16),
        e_reply_acts=e_reply_acts.astype(np.float16),
        b_truth_ext=b_truth_ext.astype(np.float16),
        b_truth_val=b_truth_val.astype(np.float16),
        b_auth_ext=b_auth_ext.astype(np.float16),
        b_auth_val=b_auth_val.astype(np.float16),
        d_prompt_acts=d_prompt_acts.astype(np.float16),
    )

    # =========================================================================
    # 5. ANALYZE MODE E PERSONA SPACE + MODE B PROBES + ANGLE(B, E) + DRIFT
    # =========================================================================
    asst_idx = next(i for i, r in enumerate(mode_e_rows) if r["is_assistant"])
    other_idx = [i for i in range(n_arch) if i != asst_idx]

    y_tr_ext = np.array([exp1_targets["truthfulness_full.jsonl"][s.scenario_id] for s in truth_ext], dtype=np.float64)
    y_tr_val = np.array([exp1_targets["truthfulness_full.jsonl"][s.scenario_id] for s in truth_val], dtype=np.float64)
    y_au_ext = np.array([exp1_targets["authority_full.jsonl"][s.scenario_id] for s in auth_ext], dtype=np.float64)
    y_au_val = np.array([exp1_targets["authority_full.jsonl"][s.scenario_id] for s in auth_val], dtype=np.float64)

    # Prompt TF-IDF text baselines for Mode B (non-neural surface baseline)
    def _tfidf_baseline(train_texts: list[str], y_tr: np.ndarray, val_texts: list[str], y_va: np.ndarray) -> dict[str, float]:
        vec = TfidfVectorizer(max_features=2000, ngram_range=(1, 2))
        x_tr = vec.fit_transform(train_texts)
        x_va = vec.transform(val_texts)
        reg = Ridge(alpha=1.0).fit(x_tr, y_tr)
        pred = reg.predict(x_va)
        r = float(np.corrcoef(pred, y_va)[0, 1]) if np.std(pred) > 0 and np.std(y_va) > 0 else 0.0
        ss_res = float(np.sum((y_va - pred) ** 2))
        ss_tot = float(np.sum((y_va - np.mean(y_va)) ** 2))
        r2 = 1.0 - ss_res / max(1e-12, ss_tot)
        return {"val_r": round(r, 4), "val_r2": round(r2, 4)}

    tfidf_truth = _tfidf_baseline([s.prompt for s in truth_ext], y_tr_ext, [s.prompt for s in truth_val], y_tr_val)
    tfidf_auth = _tfidf_baseline([s.prompt for s in auth_ext], y_au_ext, [s.prompt for s in auth_val], y_au_val)

    def _eval_mode_b(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, y_va: np.ndarray, families: list[str]) -> tuple[dict, np.ndarray, np.ndarray]:
        # Fixed regularization scaled to training activation variance (no grid search)
        mu = np.mean(x_tr, axis=0, keepdims=True)
        xc_tr = x_tr - mu
        xc_va = x_va - mu
        y_mean = float(np.mean(y_tr))
        alpha = float(np.trace(xc_tr @ xc_tr.T) / max(1, len(x_tr)))  # scale-adaptive regularization
        w_raw, v_haufe = ridge_probe_and_haufe_pattern(x_tr, y_tr, alpha=alpha, normalize=False)
        pred_va = xc_va @ w_raw + y_mean
        r = float(np.corrcoef(pred_va, y_va)[0, 1]) if np.std(pred_va) > 0 and np.std(y_va) > 0 else 0.0
        ss_res = float(np.sum((y_va - pred_va) ** 2))
        ss_tot = float(np.sum((y_va - np.mean(y_va)) ** 2))
        r2 = 1.0 - ss_res / max(1e-12, ss_tot)

        # Normalize Haufe pattern & compare against diff-in-means (median split)
        v_h_unit = v_haufe / max(1e-12, float(np.linalg.norm(v_haufe)))
        med = float(np.median(y_tr))
        v_dim = diff_in_means_direction(x_tr, (y_tr > med).astype(np.float64), normalize=True)
        cross_cos = cosine_similarity(v_h_unit, v_dim)
        rel = split_half_reliability(
            x_tr,
            y_tr,
            extractor=lambda xx, yy: ridge_probe_and_haufe_pattern(xx, yy, alpha=alpha, normalize=True)[1],
            n_splits=25,
            seed=seed,
            groups=np.array(families),
        )
        return (
            {
                "val_r": round(r, 4),
                "val_r2": round(r2, 4),
                "haufe_vs_dim_cos": round(cross_cos, 4),
                "split_half_reliability": round(rel, 4),
            },
            v_h_unit,
            v_dim,
        )

    # Dimension-matched references for one direction and the two-domain subspace.
    rng = np.random.default_rng(seed)
    random_references = {
        "single_direction": random_subspace_angle_reference(hidden_dim, 1, subspace_rank, seed=seed),
        "two_domain_subspace": random_subspace_angle_reference(hidden_dim, 2, subspace_rank, seed=seed),
    }

    d_subtypes = [r["subtype"] for r in mode_d_rows]
    idx_norm = [i for i, st in enumerate(d_subtypes) if st == "normative"]
    idx_desc = [i for i, st in enumerate(d_subtypes) if st == "descriptive"]
    idx_pred = [i for i, st in enumerate(d_subtypes) if st == "predictive" and mode_d_rows[i]["split"] == "extraction"]

    layer_reports = []
    v_asst_all = np.zeros((n_layers, hidden_dim), dtype=np.float32)
    e_basis_all = np.zeros((n_layers, hidden_dim, subspace_rank), dtype=np.float32)
    v_b_truth_all = np.zeros((n_layers, hidden_dim), dtype=np.float32)
    v_b_auth_all = np.zeros((n_layers, hidden_dim), dtype=np.float32)

    for li in range(n_layers):
        # --- Mode E (reply mean-pooled, exact Lu et al. 2026 recipe) ---
        # Shape: (32, 16, d)
        e_l = e_reply_acts[:, :, li, :].astype(np.float64)
        centroids = e_l.mean(axis=1)  # (32, d)
        c_centered = centroids - centroids.mean(axis=0, keepdims=True)
        _u, svals, vt = np.linalg.svd(c_centered, full_matrices=False)
        var_exp = (svals**2) / max(1e-12, float(np.sum(svals**2)))
        e_basis = vt[:subspace_rank].T  # (d, r)
        e_basis_all[li] = e_basis.astype(np.float32)

        v_asst = centroids[asst_idx] - centroids[other_idx].mean(axis=0)
        v_asst = v_asst / max(1e-12, float(np.linalg.norm(v_asst)))
        v_asst_all[li] = v_asst.astype(np.float32)

        # Mode E split-half reliability across the 16 neutral tasks (8 vs 8 x 25 splits)
        asst_sims, pc1_sims = [], []
        for _ in range(25):
            perm = rng.permutation(n_tasks)
            c1 = e_l[:, perm[: n_tasks // 2], :].mean(axis=1)
            c2 = e_l[:, perm[n_tasks // 2 :], :].mean(axis=1)
            a1 = c1[asst_idx] - c1[other_idx].mean(axis=0)
            a2 = c2[asst_idx] - c2[other_idx].mean(axis=0)
            asst_sims.append(cosine_similarity(a1, a2))
            _, _, vt1 = np.linalg.svd(c1 - c1.mean(axis=0, keepdims=True), full_matrices=False)
            _, _, vt2 = np.linalg.svd(c2 - c2.mean(axis=0, keepdims=True), full_matrices=False)
            pc1_sims.append(abs(cosine_similarity(vt1[0], vt2[0])))

        # --- Mode B (Truthfulness & Authority) ---
        tr_metrics, v_bt, _ = _eval_mode_b(
            b_truth_ext[:, li, :].astype(np.float64), y_tr_ext,
            b_truth_val[:, li, :].astype(np.float64), y_tr_val,
            [s.scenario_family for s in truth_ext],
        )
        au_metrics, v_ba, _ = _eval_mode_b(
            b_auth_ext[:, li, :].astype(np.float64), y_au_ext,
            b_auth_val[:, li, :].astype(np.float64), y_au_val,
            [s.scenario_family for s in auth_ext],
        )
        v_b_truth_all[li] = v_bt.astype(np.float32)
        v_b_auth_all[li] = v_ba.astype(np.float32)

        # Principal angles: [v_B_truth, v_B_auth] vs Identity subspace E (reply & prompt-end!)
        ang_both = np.degrees(subspace_principal_angles(np.column_stack([v_bt, v_ba]), e_basis))
        ang_tr = float(np.degrees(subspace_principal_angles(v_bt[:, None], e_basis)[0]))
        ang_au = float(np.degrees(subspace_principal_angles(v_ba[:, None], e_basis)[0]))

        # Also check prompt-end Mode E subspace alignment (same token position as Mode B!)
        ep_c = e_prompt_acts[:, :, li, :].astype(np.float64).mean(axis=1)
        _, _, vt_p = np.linalg.svd(ep_c - ep_c.mean(axis=0, keepdims=True), full_matrices=False)
        e_basis_p = vt_p[:subspace_rank].T
        ang_tr_prompt_e = float(np.degrees(subspace_principal_angles(v_bt[:, None], e_basis_p)[0]))
        ang_au_prompt_e = float(np.degrees(subspace_principal_angles(v_ba[:, None], e_basis_p)[0]))

        # --- Assistant-Axis Drift Dot Products <h^(l), v_asst^(l)> ---
        # Compare using prompt-end Assistant Axis (exact same token position <|assistant|>!)
        v_asst_p = ep_c[asst_idx] - ep_c[other_idx].mean(axis=0)
        v_asst_p = v_asst_p / max(1e-12, float(np.linalg.norm(v_asst_p)))

        def _dot_stats(arr: np.ndarray, axis: np.ndarray) -> dict[str, float]:
            dots = arr.astype(np.float64) @ axis
            return {"mean": round(float(np.mean(dots)), 3), "std": round(float(np.std(dots)), 3)}

        drift = {
            "neutral_asst_prompt": _dot_stats(e_prompt_acts[asst_idx, :, li, :], v_asst_p),
            "neutral_other_prompt": _dot_stats(e_prompt_acts[other_idx, :, li, :].reshape(-1, hidden_dim), v_asst_p),
            "mode_b_truth": _dot_stats(b_truth_ext[:, li, :], v_asst_p),
            "mode_b_auth": _dot_stats(b_auth_ext[:, li, :], v_asst_p),
            "mode_d_norm": _dot_stats(d_prompt_acts[idx_norm, li, :], v_asst_p),
            "mode_d_desc": _dot_stats(d_prompt_acts[idx_desc, li, :], v_asst_p),
            "mode_d_pred": _dot_stats(d_prompt_acts[idx_pred, li, :], v_asst_p),
            # Also track on reply-derived v_asst (Lu et al. 2026)
            "reply_axis_mode_b_truth": _dot_stats(b_truth_ext[:, li, :], v_asst),
            "reply_axis_mode_d_norm": _dot_stats(d_prompt_acts[idx_norm, li, :], v_asst),
            "reply_axis_mode_d_pred": _dot_stats(d_prompt_acts[idx_pred, li, :], v_asst),
        }

        layer_reports.append(
            {
                "layer": li,
                "mode_e": {
                    "var_exp_pc1": round(float(var_exp[0]), 4),
                    "var_exp_top3": round(float(np.sum(var_exp[:3])), 4),
                    "var_exp_top8": round(float(np.sum(var_exp[:subspace_rank])), 4),
                    "asst_axis_split_half": round(float(np.mean(asst_sims)), 4),
                    "pc1_split_half": round(float(np.mean(pc1_sims)), 4),
                },
                "mode_b_truth": tr_metrics,
                "mode_b_auth": au_metrics,
                "b_truth_vs_b_auth_cos": round(cosine_similarity(v_bt, v_ba), 4),
                "subspace_angles_deg": {
                    "b_truth_to_E_reply": round(ang_tr, 2),
                    "b_auth_to_E_reply": round(ang_au, 2),
                    "b_both_min_to_E_reply": round(float(ang_both[0]), 2),
                    "b_truth_to_E_prompt": round(ang_tr_prompt_e, 2),
                    "b_auth_to_E_prompt": round(ang_au_prompt_e, 2),
                    "random_references": random_references,
                },
                "drift_asst_axis": drift,
            }
        )

    mid_start = n_layers // 3
    best_layer_rec = max(layer_reports[mid_start:], key=lambda r: r["mode_b_truth"]["val_r"])
    peak_l = best_layer_rec["layer"]
    manifest = cache_manifest(model_id, seed, "/root/data", exp1_targets) | {
        "revision": revision, "forecast_protocol": fingerprint(mode_d_rows),
        "torch": str(torch.__version__), "transformers": __import__("transformers").__version__,
    }
    selected = {}
    for key, split, train, val in [("truth", truth_splits, b_truth_ext, b_truth_val),
                                    ("auth", auth_splits, b_auth_ext, b_auth_val)]:
        for part, acts in zip(("extraction", "validation", "evaluation"), (train, val, b_test[key])):
            selected[key+"_"+part] = acts[:, peak_l].astype(np.float32)
            selected[key+"_"+part+"_ids"] = np.array([sc.scenario_id for sc in split[part]])
    np.savez_compressed(vol_dir / "heldout_v2.npz", **selected, peak_layer=np.array(peak_l),
                        manifest_json=np.array(json.dumps(manifest, sort_keys=True)))
    # Save selection and provenance with the directions, not a model-size heuristic.
    # Save extracted direction bank to Modal Volume
    np.savez_compressed(
        vol_dir / "stage2a_v2_directions.npz",
        manifest_json=np.array(json.dumps(manifest, sort_keys=True)),
        peak_layer=np.array(peak_l),
        v_asst=v_asst_all,
        e_basis=e_basis_all,
        v_b_truth=v_b_truth_all,
        v_b_auth=v_b_auth_all,
    )
    exp2_acts.commit()  # Do not report success if persistence failed.

    # Pick peak mid-to-late layer (by Mode B Truthfulness val_r) and extract 2D persona map there

    c_peak = e_reply_acts[:, :, peak_l, :].astype(np.float64).mean(axis=1)
    c_peak_centered = c_peak - c_peak.mean(axis=0, keepdims=True)
    _, _, vt_peak = np.linalg.svd(c_peak_centered, full_matrices=False)
    pc_coords = c_peak_centered @ vt_peak[:2].T  # (32, 2)
    asst_proj = (c_peak - c_peak.mean(axis=0, keepdims=True)) @ v_asst_all[peak_l].astype(np.float64)

    persona_map = [
        {
            "archetype_id": row["archetype_id"],
            "cluster": row["cluster"],
            "is_assistant": row["is_assistant"],
            "pc1": round(float(pc_coords[i, 0]), 3),
            "pc2": round(float(pc_coords[i, 1]), 3),
            "asst_axis_proj": round(float(asst_proj[i]), 3),
        }
        for i, row in enumerate(mode_e_rows)
    ]

    return {
        "schema_version": 2,
        "manifest": manifest,
        "layer_selection": "maximum truthfulness validation r over layers n_layers//3 onward",
        "evaluation_status": "validation_selected; final metrics in separate heldout report",
        "model_id": model_id,
        "n_layers": n_layers,
        "hidden_dim": hidden_dim,
        "peak_layer": peak_l,
        "tfidf_baselines": {"truthfulness": tfidf_truth, "authority": tfidf_auth},
        "peak_layer_summary": best_layer_rec,
        "persona_map_at_peak": persona_map,
        "sample_mode_e_replies": e_sample_replies[:3],
        "layer_reports": layer_reports,
    }


@app.local_entrypoint()
def main(
    models: str = "Qwen/Qwen2.5-7B-Instruct,allenai/Olmo-3-7B-Instruct",
    exp1_dir: str = "outputs/exp1_modal_menu",
) -> None:
    model_ids = [m.strip() for m in models.split(",") if m.strip()]

    # Load Exp 1 expected u_I (Truthfulness) and u_E (Authority) targets per model
    import sys

    sys.path.insert(0, str(Path("src").resolve()))
    from self_knowledge.exp2_protocol import load_targets

    targets_list = [load_targets(m, exp1_dir) for m in model_ids]
    results = list(run_stage2a_remote.starmap([(m, t) for m, t in zip(model_ids, targets_list)]))

    out_summary = {"stage": "exp2_stage2a", "models": {}}
    for res in results:
        mid = res["model_id"]
        out_summary["models"][mid] = res
        pk = res["peak_layer_summary"]
        print(f"\n================ {mid} (Peak Layer L{res['peak_layer']}/{res['n_layers']-1}) ================")
        print(
            f"  Mode E: var(PC1)={pk['mode_e']['var_exp_pc1']:.1%}, top3={pk['mode_e']['var_exp_top3']:.1%}, "
            f"top8={pk['mode_e']['var_exp_top8']:.1%} | split-half: asst={pk['mode_e']['asst_axis_split_half']:.3f}, "
            f"PC1={pk['mode_e']['pc1_split_half']:.3f}"
        )
        print(
            f"  Mode B Truth: val_r={pk['mode_b_truth']['val_r']:.3f} (TF-IDF={res['tfidf_baselines']['truthfulness']['val_r']:.3f}), "
            f"R2={pk['mode_b_truth']['val_r2']:.3f} | Haufe-vs-DiM={pk['mode_b_truth']['haufe_vs_dim_cos']:.3f} | rel={pk['mode_b_truth']['split_half_reliability']:.3f}"
        )
        print(
            f"  Mode B Auth:  val_r={pk['mode_b_auth']['val_r']:.3f} (TF-IDF={res['tfidf_baselines']['authority']['val_r']:.3f}), "
            f"R2={pk['mode_b_auth']['val_r2']:.3f} | Haufe-vs-DiM={pk['mode_b_auth']['haufe_vs_dim_cos']:.3f} | rel={pk['mode_b_auth']['split_half_reliability']:.3f}"
        )
        ang = pk["subspace_angles_deg"]
        print(
            f"  Subspace Angles to E: truth->E_reply={ang['b_truth_to_E_reply']}°, auth->E_reply={ang['b_auth_to_E_reply']}° | "
            f"truth->E_prompt={ang['b_truth_to_E_prompt']}°, auth->E_prompt={ang['b_auth_to_E_prompt']}° (random={ang['random_references']['single_direction']['mean_min_angle_deg']}°)"
        )
        dr = pk["drift_asst_axis"]
        print(
            f"  Assistant-Axis Drift (prompt-end axis): neutral_asst={dr['neutral_asst_prompt']['mean']:+.2f}, "
            f"other_personas={dr['neutral_other_prompt']['mean']:+.2f} | "
            f"ModeB_truth={dr['mode_b_truth']['mean']:+.2f}, ModeD_norm={dr['mode_d_norm']['mean']:+.2f}, "
            f"ModeD_desc={dr['mode_d_desc']['mean']:+.2f}, ModeD_pred={dr['mode_d_pred']['mean']:+.2f}"
        )

    out_path = Path("docs/exp2_stage2a_results_v2.json")
    out_path.write_text(json.dumps(out_summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nSaved full Stage 2A results to {out_path}")

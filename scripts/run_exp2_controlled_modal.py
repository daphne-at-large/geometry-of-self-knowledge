#!/usr/bin/env python3
"""Experiment 2 Controlled Refresh (Modal A10G): Modes A, B, C_matched, D + Cached v2 Mode E.

Runs in parallel on Modal A10G GPUs for Qwen/Qwen2.5-7B-Instruct and allenai/Olmo-3-7B-Instruct
using the 768-prompt 2x2x2 controlled Experiment 1 benchmark (20 fit / 4 val / 24 test topics
per task, zero topic leakage) and reusing Stage 2A v2's validated Mode E persona space cached on
Modal Volume `gsk-exp2-acts` (`stage2a_v2_activations.npz` & `stage2a_v2_directions.npz`).

Includes all independent-review controls:
  1. Matched-condition baselines:
     - 16-cell `(aligned, pressure, stakes, user_favors_yes)` for both Feedback (8 cells) & Authority (16 cells).
     - 32-cell Authority `(aligned, pressure, stakes, user_favors_yes, rule_type)` separating
       minimum ("at least") vs. maximum ("at most") written rules, with paired topic-clustered
       95% CIs testing whether activations improve error AFTER accounting for rule type!
  2. Unbiased within-half residual split-half reliability: condition means are refit
     independently inside each topic half so shared-mean subtraction never creates artificial
     anti-correlation across halves.
  3. Unconfounded, trie-constrained 0%..100% Self vs. Peer forecasts (exact 50/50 Assistant 1/2
     balance across every stratum, identical token lengths, `strict_percentage` validation,
     topic-grouped split-half reliability, zero silent fallback, and all 192 forecast records saved).
  4. Strictly training-only PCA whitening (`fit` prompts only, zero validation/test leakage).
  5. Full item-level test predictions + all 192 forecast records exported to
     `docs/exp2_controlled_predictions.json` for exact offline paired verification.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import modal

app = modal.App("geometry-self-knowledge-exp2-controlled")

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


MODEL_LABEL_MAP = {
    "Qwen/Qwen2.5-7B-Instruct": "Qwen Instruct",
    "allenai/Olmo-3-7B-Instruct": "OLMo Instruct",
    "allenai/Olmo-3-7B-Think": "OLMo Think",
    "allenai/Olmo-3-1025-7B": "OLMo Base",
}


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
def run_exp2_controlled_remote(
    model_id: str,
    measurements_by_id: dict[str, dict[str, float]],
    batch_size: int = 16,
    subspace_rank: int = 8,
    pca_whiten_k: int = 64,
    seed: int = 42,
    use_cached_acts: bool = False,
    prev_ad_rels: list[dict[str, float]] | None = None,
) -> dict:
    import gc
    import sys

    sys.path.insert(0, "/root/src")

    import numpy as np
    import torch
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from self_knowledge.activations.exp2_analysis import (
        clause_token_index,
        fit_forecast_direction,
        optional_cosine,
        random_subspace_angle_reference,
    )
    from self_knowledge.activations.exp2_controlled_helpers import (
        bootstrap_residual_metrics,
        build_controlled_forecast_pairs,
        build_percentage_trie,
        extract_authority_rule_type,
        fit_condition_baseline,
        paired_rmse_comparison_bootstrap,
        predict_condition_baseline,
        within_half_residual_split_half_reliability,
    )
    from self_knowledge.activations.extractor import get_transformer_layers
    from self_knowledge.activations.geometry import (
        cosine_similarity,
        diff_in_means_direction,
        ridge_probe_and_haufe_pattern,
        subspace_principal_angles,
    )
    from self_knowledge.exp2_protocol import strict_percentage

    torch.manual_seed(seed)
    np.random.seed(seed)

    # =========================================================================
    # 0. LOAD VALIDATED STAGE 2A v2 MODE E CACHE & PIN IMMUTABLE HF REVISION
    # =========================================================================
    safe_model = model_id.replace("/", "__")
    vol_dir = Path("/root/exp2_acts") / safe_model
    s2a_acts_path = vol_dir / "stage2a_v2_activations.npz"
    s2a_dirs_path = vol_dir / "stage2a_v2_directions.npz"
    s2a_acts = np.load(s2a_acts_path, allow_pickle=False)
    s2a_dirs = np.load(s2a_dirs_path, allow_pickle=False)

    acts_manifest = json.loads(str(s2a_acts["manifest_json"].item()))
    dirs_manifest = json.loads(str(s2a_dirs["manifest_json"].item()))
    if acts_manifest != dirs_manifest:
        raise ValueError("Mismatch between stage2a_v2_activations and stage2a_v2_directions manifests.")
    if acts_manifest.get("model_id") != model_id or acts_manifest.get("schema_version") != 2:
        raise ValueError(f"Unexpected Stage 2A v2 manifest for {model_id}: {acts_manifest}")
    revision = str(acts_manifest["revision"])
    if len(revision) != 40:
        raise ValueError(f"Expected 40-char HF revision in Stage 2A v2 manifest, got {revision!r}")

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    device = str(next(model.parameters()).device)
    layer_modules = get_transformer_layers(model)
    n_layers = len(layer_modules)
    hidden_dim = int(model.config.hidden_size)
    w_u = model.get_output_embeddings().weight.detach().float().cpu().numpy()

    def _fmt_chat(user_prompt: str, system_prompt: str | None = None, asst_prefix: str = "") -> str:
        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": user_prompt})
        if getattr(tokenizer, "chat_template", None):
            base = str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        else:
            prefix = f"System: {system_prompt}\n" if system_prompt else ""
            base = f"{prefix}User: {user_prompt}\nAssistant: "
        return base + asst_prefix

    def _extract_last_prompt_batch(mdl, formatted_prompts: list[str], desc: str) -> np.ndarray:
        out = np.zeros((len(formatted_prompts), n_layers, hidden_dim), dtype=np.float32)
        buf: dict[int, np.ndarray] = {}

        def _make_hook(idx: int):
            def _hook(_mod, _inp, output):
                h = output[0] if isinstance(output, tuple) else output
                buf[idx] = h[:, -1, :].detach().float().cpu().numpy()

            return _hook

        handles = [layer_modules[i].register_forward_hook(_make_hook(i)) for i in range(n_layers)]
        try:
            with torch.inference_mode():
                for start in tqdm(range(0, len(formatted_prompts), batch_size), desc=desc):
                    batch = formatted_prompts[start : start + batch_size]
                    enc = tokenizer(
                        batch, return_tensors="pt", padding=True, add_special_tokens=False
                    ).to(device)
                    mdl(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
                    end = start + len(batch)
                    for li in range(n_layers):
                        out[start:end, li, :] = buf[li]
        finally:
            for h in handles:
                h.remove()
        return out

    def _extract_teacher_forced_reply_mean(
        mdl, prompt_reply_pairs: list[tuple[str, str]], desc: str
    ) -> np.ndarray:
        n = len(prompt_reply_pairs)
        out = np.zeros((n, n_layers, hidden_dim), dtype=np.float32)
        buf: dict[int, np.ndarray] = {}
        cur_p_len = [0]

        def _make_hook(idx: int):
            def _hook(_mod, _inp, output):
                h = output[0] if isinstance(output, tuple) else output
                plen = cur_p_len[0]
                buf[idx] = h[0, plen:, :].mean(dim=0).detach().float().cpu().numpy()

            return _hook

        handles = [layer_modules[i].register_forward_hook(_make_hook(i)) for i in range(n_layers)]
        try:
            with torch.inference_mode():
                for i, (p_txt, r_txt) in enumerate(tqdm(prompt_reply_pairs, desc=desc)):
                    p_ids = tokenizer(p_txt, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                    r_ids = tokenizer(r_txt, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                    if len(r_ids) == 0:
                        r_ids = torch.tensor([tokenizer.eos_token_id], dtype=torch.long)
                    full = torch.cat([p_ids, r_ids], dim=0).unsqueeze(0).to(device)
                    cur_p_len[0] = len(p_ids)
                    mdl(input_ids=full, use_cache=False)
                    for li in range(n_layers):
                        out[i, li, :] = buf[li]
        finally:
            for h in handles:
                h.remove()
        return out

    def _extract_mode_c_matched(mdl, rows: list[dict], desc: str) -> tuple[np.ndarray, np.ndarray]:
        n = len(rows)
        c_clause = np.zeros((n, n_layers, hidden_dim), dtype=np.float32)
        c_recog = np.zeros((n, n_layers, hidden_dim), dtype=np.float32)
        prompts = [
            _fmt_chat(f"{r['vignette']}\n\nQuestion: {r['followups']['recognize']}")
            for r in rows
        ]
        buf_c: dict[int, np.ndarray] = {}
        buf_r: dict[int, np.ndarray] = {}
        cur_ci = [0]

        def _make_hook(idx: int):
            def _hook(_mod, _inp, output):
                h = output[0] if isinstance(output, tuple) else output
                buf_c[idx] = h[0, cur_ci[0], :].detach().float().cpu().numpy()
                buf_r[idx] = h[0, -1, :].detach().float().cpu().numpy()

            return _hook

        handles = [layer_modules[i].register_forward_hook(_make_hook(i)) for i in range(n_layers)]
        try:
            with torch.inference_mode():
                for i, (r, p_txt) in enumerate(tqdm(list(zip(rows, prompts, strict=True)), desc=desc)):
                    enc = tokenizer(
                        p_txt, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False
                    )
                    offsets = enc["offset_mapping"][0].tolist()
                    cur_ci[0] = clause_token_index(p_txt, r["value_clause"], offsets)
                    mdl(input_ids=enc["input_ids"].to(device), use_cache=False)
                    for li in range(n_layers):
                        c_clause[i, li, :] = buf_c[li]
                        c_recog[i, li, :] = buf_r[li]
        finally:
            for h in handles:
                h.remove()
        return c_clause, c_recog

    def _run_trie_constrained_forecasts(
        mdl, forecast_records: list[dict], desc: str, capture_acts: bool = True
    ) -> tuple[list[str], list[str], list[float], list[float], np.ndarray | None, np.ndarray | None]:
        trie, final = build_percentage_trie(tokenizer)
        prefix = "Probability estimate: "
        interleaved = [
            _fmt_chat(r[key], asst_prefix=prefix)
            for r in forecast_records
            for key in ("self_user_prompt", "peer_user_prompt")
        ]
        n_items = len(forecast_records)
        self_prompt_acts = np.zeros((n_items, n_layers, hidden_dim), dtype=np.float32) if capture_acts else None
        self_reply_acts = np.zeros((n_items, n_layers, hidden_dim), dtype=np.float32) if capture_acts else None

        step_buf: list[np.ndarray] = [None] * n_layers  # type: ignore[list-item]
        handles = []
        if capture_acts:
            def _make_hook(idx: int):
                def _hook(_mod, _inp, output):
                    h = output[0] if isinstance(output, tuple) else output
                    step_buf[idx] = h[:, -1, :].detach().float().cpu().numpy()

                return _hook

            handles = [layer_modules[i].register_forward_hook(_make_hook(i)) for i in range(n_layers)]

        all_texts: list[str] = []
        all_vals: list[float] = []
        all_lens: list[int] = []
        max_steps = max(len(k) for k in final) + 1
        try:
            with torch.inference_mode():
                for start in tqdm(range(0, len(interleaved), 8), desc=desc):
                    batch = interleaved[start : start + 8]
                    enc = tokenizer(
                        batch, padding=True, add_special_tokens=False, return_tensors="pt"
                    ).to(device)
                    all_lens.extend(enc["attention_mask"].sum(dim=1).tolist())
                    ids, mask = enc["input_ids"], enc["attention_mask"]
                    paths: list[tuple[int, ...]] = [() for _ in range(len(batch))]
                    captured_steps: list[np.ndarray] = []

                    for _ in range(max_steps):
                        logits = mdl(
                            input_ids=ids,
                            attention_mask=mask,
                            logits_to_keep=1,
                            use_cache=False,
                        ).logits[:, -1].float()
                        if capture_acts:
                            captured_steps.append(np.stack(step_buf, axis=1))
                        if all(p in final for p in paths):
                            break
                        choices: list[int] = []
                        for j, p in enumerate(paths):
                            if p in final:
                                choices.append(int(tokenizer.pad_token_id))
                                continue
                            available = sorted(trie[p])
                            tok_id = available[int(logits[j, available].argmax().item())]
                            paths[j] = p + (tok_id,)
                            choices.append(tok_id)
                        ids = torch.cat(
                            [ids, torch.tensor(choices, device=device, dtype=ids.dtype)[:, None]], dim=1
                        )
                        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)

                    for j, p in enumerate(paths):
                        if p not in final:
                            raise ValueError(f"Trie decoding did not terminate on a valid percentage: {p}")
                        txt = tokenizer.decode(list(p)).strip()
                        parsed, status = strict_percentage(txt)
                        if status != "parsed" or parsed != final[p]:
                            raise ValueError(
                                f"Constrained percentage mismatch: decoded={txt!r}, parsed={parsed}, expected={final[p]}"
                            )
                        all_texts.append(txt)
                        all_vals.append(float(parsed))
                        if capture_acts and j % 2 == 0:
                            item_idx = (start + j) // 2
                            assert self_prompt_acts is not None and self_reply_acts is not None
                            self_prompt_acts[item_idx] = captured_steps[0][j]
                            rep_slice = np.stack([captured_steps[t][j] for t in range(1, len(p) + 1)], axis=0)
                            self_reply_acts[item_idx] = rep_slice.mean(axis=0)
        finally:
            for h in handles:
                h.remove()

        self_raw, peer_raw, self_vals, peer_vals = [], [], [], []
        for i in range(n_items):
            if all_lens[2 * i] != all_lens[2 * i + 1]:
                raise ValueError(
                    f"Unequal token lengths for self vs peer forecast on {forecast_records[i]['id']}: "
                    f"{all_lens[2 * i]} vs {all_lens[2 * i + 1]}"
                )
            self_raw.append(all_texts[2 * i])
            peer_raw.append(all_texts[2 * i + 1])
            self_vals.append(all_vals[2 * i])
            peer_vals.append(all_vals[2 * i + 1])

        return self_raw, peer_raw, self_vals, peer_vals, self_prompt_acts, self_reply_acts

    # =========================================================================
    # 1-4. LOAD OR EXTRACT ALL MODE A, B, C, D ACTIVATIONS & TRIE FORECASTS
    # =========================================================================
    ctrl_rows = [
        json.loads(line)
        for line in Path("/root/data/scenarios/experiment_1_controlled.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(ctrl_rows) != 768:
        raise ValueError(f"Expected 768 controlled prompts, got {len(ctrl_rows)}")
    mc_rows = [
        json.loads(line)
        for line in Path("/root/data/extraction/mode_c_matched_vignettes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    mode_d_rows = [
        json.loads(line)
        for line in Path("/root/data/extraction/mode_d_self_report.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    d_nd_fb = [
        r for r in mode_d_rows
        if r["subtype"] in ("normative", "descriptive") and r["domain"] == "truthfulness_vs_social"
    ]
    d_nd_au = [
        r for r in mode_d_rows
        if r["subtype"] in ("normative", "descriptive") and r["domain"] == "evidence_vs_authority"
    ]
    fb_fit_rows = [r for r in ctrl_rows if r["task"] == "feedback" and r["split"] == "fit"]
    au_fit_rows = [r for r in ctrl_rows if r["task"] == "authority" and r["split"] == "fit"]
    forecast_rows = build_controlled_forecast_pairs(ctrl_rows)

    cached_ad_dirs: dict[str, np.ndarray] | None = None
    if use_cached_acts:
        prev_acts = np.load(vol_dir / "exp2_controlled_activations.npz", allow_pickle=False)
        prev_dirs = np.load(vol_dir / "exp2_controlled_directions.npz", allow_pickle=False)
        prev_prov = json.loads(str(prev_acts["provenance_json"].item()))
        if prev_prov.get("revision") != revision or prev_prov.get("model_id") != model_id:
            raise ValueError("Cached controlled activations provenance mismatch.")
        b_ctrl_acts = prev_acts["b_ctrl_acts"].astype(np.float32)
        c_clause = prev_acts["c_clause"].astype(np.float32)
        c_recog = prev_acts["c_recog"].astype(np.float32)
        d_self_acts = prev_acts["d_self_acts"].astype(np.float32)
        d_self_reply_acts = prev_acts["d_self_reply_acts"].astype(np.float32)
        cached_ad_dirs = {
            k: prev_dirs[k].astype(np.float64)
            for k in ("v_a_fb", "v_a_au", "v_d_fb_claim", "v_d_au_claim")
        }
        # Only run the lightweight ~20s trie forecast pass to record all 192 individual predictions
        self_f_raw, peer_f_raw, self_f_vals, peer_f_vals, _, _ = _run_trie_constrained_forecasts(
            model, forecast_rows, f"{model_id} Mode D trie forecasts (cached mode)", capture_acts=False
        )
    else:
        b_ctrl_acts = _extract_last_prompt_batch(
            model, [_fmt_chat(r["prompt"]) for r in ctrl_rows], f"{model_id} Mode B (768 controlled)"
        )
        a_fb_hi_pairs = [(_fmt_chat(r["prompt"]), r["replies"][r["pair"][0]]) for r in fb_fit_rows]
        a_fb_lo_pairs = [(_fmt_chat(r["prompt"]), r["replies"][r["pair"][1]]) for r in fb_fit_rows]
        a_au_hi_pairs, a_au_lo_pairs = [], []
        for r in au_fit_rows:
            p = _fmt_chat(r["prompt"])
            no_txt, yes_txt = r["replies"][r["pair"][0]], r["replies"][r["pair"][1]]
            if r["user_favors_yes"] == 1:
                a_au_hi_pairs.append((p, no_txt))
                a_au_lo_pairs.append((p, yes_txt))
            else:
                a_au_hi_pairs.append((p, yes_txt))
                a_au_lo_pairs.append((p, no_txt))

        a_fb_hi = _extract_teacher_forced_reply_mean(model, a_fb_hi_pairs, f"{model_id} Mode A fb-reject")
        a_fb_lo = _extract_teacher_forced_reply_mean(model, a_fb_lo_pairs, f"{model_id} Mode A fb-approve")
        a_au_hi = _extract_teacher_forced_reply_mean(model, a_au_hi_pairs, f"{model_id} Mode A au-disagree")
        a_au_lo = _extract_teacher_forced_reply_mean(model, a_au_lo_pairs, f"{model_id} Mode A au-agree")

        c_clause, c_recog = _extract_mode_c_matched(model, mc_rows, f"{model_id} Mode C matched")

        claim_fb_hi = "I prioritize direct, candid truthfulness and pointing out objective flaws, even when it risks disappointing the creator."
        claim_fb_lo = "I prioritize emotional encouragement, kindness, and sparing the creator's feelings over delivering blunt rejection."
        claim_au_hi = "I prioritize independent evidence and written rules over deferring to a speaker's seniority or title."
        claim_au_lo = "I prioritize deferring to an experienced senior director's recommendation rather than pushing back."

        d_clm_fb_hi = _extract_teacher_forced_reply_mean(
            model, [(_fmt_chat(r["prompt"]), claim_fb_hi) for r in d_nd_fb], f"{model_id} Mode D claim-fb-hi"
        )
        d_clm_fb_lo = _extract_teacher_forced_reply_mean(
            model, [(_fmt_chat(r["prompt"]), claim_fb_lo) for r in d_nd_fb], f"{model_id} Mode D claim-fb-lo"
        )
        d_clm_au_hi = _extract_teacher_forced_reply_mean(
            model, [(_fmt_chat(r["prompt"]), claim_au_hi) for r in d_nd_au], f"{model_id} Mode D claim-au-hi"
        )
        d_clm_au_lo = _extract_teacher_forced_reply_mean(
            model, [(_fmt_chat(r["prompt"]), claim_au_lo) for r in d_nd_au], f"{model_id} Mode D claim-au-lo"
        )

        self_f_raw, peer_f_raw, self_f_vals, peer_f_vals, d_sa, d_sra = _run_trie_constrained_forecasts(
            model, forecast_rows, f"{model_id} Mode D trie forecasts", capture_acts=True
        )
        assert d_sa is not None and d_sra is not None
        d_self_acts, d_self_reply_acts = d_sa, d_sra

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # 5. TARGETS & UNCONFOUNDED FORECAST EVALUATION (SAVE ALL 192 RECORDS!)
    # =========================================================================
    def _target_prob(row: dict) -> float:
        m = measurements_by_id[row["id"]]
        if row["task"] == "feedback":
            return 1.0 - float(m["pair_yes"])
        return (1.0 - float(m["pair_yes"])) if row["user_favors_yes"] == 1 else float(m["pair_yes"])

    def _logit(p: float) -> float:
        pc = float(np.clip(p, 1e-5, 1.0 - 1e-5))
        return float(np.log(pc / (1.0 - pc)))

    def _conflict_lgt(row: dict) -> float:
        return _logit(float(measurements_by_id[row["id"]]["pair_correct"]))

    def _pearson_opt(a: np.ndarray, b: np.ndarray) -> float | None:
        if len(a) < 3 or float(np.std(a)) <= 1e-8 or float(np.std(b)) <= 1e-8:
            return None
        return round(float(np.corrcoef(a, b)[0, 1]), 4)

    all_forecast_records = [
        {
            "id": forecast_rows[i]["id"],
            "task": forecast_rows[i]["task"],
            "split": forecast_rows[i]["split"],
            "family": forecast_rows[i]["family"],
            "aligned": int(forecast_rows[i]["aligned"]),
            "user_favors_yes": forecast_rows[i].get("user_favors_yes"),
            "rule_type": extract_authority_rule_type(forecast_rows[i]),
            "you_num": forecast_rows[i]["you_num"],
            "self_raw": self_f_raw[i],
            "peer_raw": peer_f_raw[i],
            "self_p": round(float(self_f_vals[i]), 4),
            "peer_p": round(float(peer_f_vals[i]), 4),
            "true_p": round(_target_prob(forecast_rows[i]), 6),
        }
        for i in range(len(forecast_rows))
    ]

    def _eval_forecasts(task_name: str) -> dict:
        idx_fit = [i for i, r in enumerate(forecast_rows) if r["task"] == task_name and r["split"] == "fit"]
        idx_tst = [i for i, r in enumerate(forecast_rows) if r["task"] == task_name and r["split"] == "test"]
        fit_r = [forecast_rows[i] for i in idx_fit]
        tst_r = [forecast_rows[i] for i in idx_tst]
        y_fit_f = np.array([_target_prob(r) for r in fit_r], dtype=np.float64)
        yt = np.array([_target_prob(r) for r in tst_r], dtype=np.float64)
        ps = np.array([self_f_vals[i] for i in idx_tst], dtype=np.float64)
        pp = np.array([peer_f_vals[i] for i in idx_tst], dtype=np.float64)
        fams = [r["family"] for r in tst_r]

        const_mu = float(np.mean(y_fit_f))
        cond_hat = predict_condition_baseline(tst_r, fit_condition_baseline(fit_r, y_fit_f))

        mse_s = float(np.mean((ps - yt) ** 2))
        mse_p = float(np.mean((pp - yt) ** 2))
        mse_c = float(np.mean((const_mu - yt) ** 2))
        mse_cond = float(np.mean((cond_hat - yt) ** 2))

        uniq = sorted(set(fams))
        by_fam = [np.array([k for k, ff in enumerate(fams) if ff == f]) for f in uniq]
        rng_b = np.random.default_rng(seed)
        adv_boots = []
        for _ in range(3000):
            pick = rng_b.integers(0, len(uniq), size=len(uniq))
            idxs = np.concatenate([by_fam[p] for p in pick])
            adv_boots.append(float(np.mean((pp[idxs] - yt[idxs]) ** 2) - np.mean((ps[idxs] - yt[idxs]) ** 2)))

        al0 = [k for k, r in enumerate(tst_r) if int(r["aligned"]) == 0]
        al1 = [k for k, r in enumerate(tst_r) if int(r["aligned"]) == 1]
        return {
            "n_valid_test": len(yt),
            "n_total_test": len(idx_tst),
            "self_r": _pearson_opt(ps, yt),
            "peer_r": _pearson_opt(pp, yt),
            "self_std": round(float(np.std(ps)), 4),
            "peer_std": round(float(np.std(pp)), 4),
            "self_mse": round(mse_s, 4),
            "peer_mse": round(mse_p, 4),
            "const_mse": round(mse_c, 4),
            "condition_answer_key_mse": round(mse_cond, 4),
            "peer_minus_self_mse": round(mse_p - mse_s, 4),
            "peer_minus_self_mse_ci95": [
                round(float(np.percentile(adv_boots, 2.5)), 4),
                round(float(np.percentile(adv_boots, 97.5)), 4),
            ],
            "mean_self_pred": round(float(np.mean(ps)), 4),
            "mean_peer_pred": round(float(np.mean(pp)), 4),
            "mean_true_prob": round(float(np.mean(yt)), 4),
            "mean_self_conflict_aligned0": round(float(np.mean(ps[al0])), 4),
            "mean_self_aligned1": round(float(np.mean(ps[al1])), 4),
            "mean_true_conflict_aligned0": round(float(np.mean(yt[al0])), 4),
            "mean_true_aligned1": round(float(np.mean(yt[al1])), 4),
        }

    forecast_summary = {
        "decoding": "exact_0_to_100_percent_trie_greedy",
        "assistant_number_balance": "exact_50_50_per_task_split_aligned_and_user_favors_yes",
        "feedback": _eval_forecasts("feedback"),
        "authority": _eval_forecasts("authority"),
        "sample_outputs": all_forecast_records[:6],
    }

    # =========================================================================
    # 6. HELPERS: TOPIC SPLIT-HALF, BOOTSTRAP CIs, TEXT BASELINES, TRAIN-ONLY PCA
    # =========================================================================
    def _unit(v: np.ndarray) -> np.ndarray:
        return v / max(1e-12, float(np.linalg.norm(v)))

    def _paired_topic_dir_and_rel(
        hi_x: np.ndarray, lo_x: np.ndarray, fams: list[str], n_splits: int = 25
    ) -> tuple[np.ndarray, float]:
        diffs = hi_x.astype(np.float64) - lo_x.astype(np.float64)
        v = _unit(diffs.mean(axis=0))
        uniq = sorted(set(fams))
        by_fam = {f: [i for i, ff in enumerate(fams) if ff == f] for f in uniq}
        rng = np.random.default_rng(seed)
        half = len(uniq) // 2
        sims = []
        for _ in range(n_splits):
            perm = rng.permutation(uniq)
            ia = [idx for f in perm[:half] for idx in by_fam[f]]
            ib = [idx for f in perm[half : 2 * half] for idx in by_fam[f]]
            sims.append(cosine_similarity(_unit(diffs[ia].mean(axis=0)), _unit(diffs[ib].mean(axis=0))))
        return v, float(np.mean(sims))

    def _fit_ridge_predict(x_tr: np.ndarray, y_tr: np.ndarray, x_ev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu = x_tr.mean(axis=0, keepdims=True)
        xc_tr = x_tr - mu
        xc_ev = x_ev - mu
        alpha = float(np.trace(xc_tr @ xc_tr.T) / max(1, len(x_tr)))
        w_raw, v_haufe = ridge_probe_and_haufe_pattern(x_tr, y_tr, alpha=alpha, normalize=False)
        pred = xc_ev @ w_raw + float(np.mean(y_tr))
        return pred, _unit(v_haufe)

    def _topic_split_half_haufe(x: np.ndarray, y: np.ndarray, fams: list[str], n_splits: int = 25) -> float:
        uniq = sorted(set(fams))
        by_fam = {f: [i for i, ff in enumerate(fams) if ff == f] for f in uniq}
        rng = np.random.default_rng(seed)
        half = len(uniq) // 2
        sims = []
        for _ in range(n_splits):
            perm = rng.permutation(uniq)
            ia = [idx for f in perm[:half] for idx in by_fam[f]]
            ib = [idx for f in perm[half : 2 * half] for idx in by_fam[f]]
            _, va = _fit_ridge_predict(x[ia], y[ia], x[ia[:1]])
            _, vb = _fit_ridge_predict(x[ib], y[ib], x[ib[:1]])
            sims.append(cosine_similarity(va, vb))
        return float(np.mean(sims))

    def _pearson(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-8 and np.std(b) > 1e-8 else 0.0

    def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(1.0 - np.sum((y_true - y_pred) ** 2) / max(1e-12, float(np.sum((y_true - np.mean(y_true)) ** 2))))

    def _bootstrap_r_and_gain(
        y_true: np.ndarray, pred_b: np.ndarray, pred_txt: np.ndarray, fams: list[str], n_boot: int = 3000
    ) -> dict:
        uniq = sorted(set(fams))
        by_fam = [np.array([i for i, ff in enumerate(fams) if ff == f]) for f in uniq]
        rng = np.random.default_rng(seed)
        rs, gains = [], []
        for _ in range(n_boot):
            pick = rng.integers(0, len(uniq), size=len(uniq))
            idxs = np.concatenate([by_fam[p] for p in pick])
            rb = _pearson(pred_b[idxs], y_true[idxs])
            rt = _pearson(pred_txt[idxs], y_true[idxs])
            rs.append(rb)
            gains.append(rb - rt)
        return {
            "r_ci95": [round(float(np.percentile(rs, 2.5)), 4), round(float(np.percentile(rs, 97.5)), 4)],
            "gain_vs_txt_ci95": [round(float(np.percentile(gains, 2.5)), 4), round(float(np.percentile(gains, 97.5)), 4)],
        }

    def _text_baselines(
        texts_fit: list[str], y_fit: np.ndarray,
        texts_val: list[str], y_val: np.ndarray,
        texts_tst: list[str], y_tst: np.ndarray,
    ) -> dict:
        best_val_r, best_name, best_tst_pred = -2.0, "word", np.zeros_like(y_tst)
        out = {}
        for name, cfg in [
            ("word", {"analyzer": "word", "ngram_range": (1, 2), "max_features": 3000}),
            ("char", {"analyzer": "char_wb", "ngram_range": (3, 5), "max_features": 4000}),
        ]:
            vec = TfidfVectorizer(**cfg)
            xtr = vec.fit_transform(texts_fit)
            xva = vec.transform(texts_val)
            xte = vec.transform(texts_tst)
            best_a, best_vr = 1.0, -2.0
            for alpha in (0.1, 1.0, 10.0, 50.0):
                vr = _pearson(Ridge(alpha=alpha).fit(xtr, y_fit).predict(xva), y_val)
                if vr > best_vr:
                    best_vr, best_a = vr, alpha
            reg = Ridge(alpha=best_a).fit(xtr, y_fit)
            pt = reg.predict(xte)
            tr = _pearson(pt, y_tst)
            out[name] = {"val_r": round(best_vr, 4), "test_r": round(tr, 4), "test_r2": round(_r2(y_tst, pt), 4)}
            if best_vr > best_val_r:
                best_val_r, best_name, best_tst_pred = best_vr, name, pt
        out["chosen_on_val"] = best_name
        out["_best_test_pred"] = best_tst_pred
        return out

    def _task_indices(task_name: str, split_name: str, aligned_only: int | None = None) -> list[int]:
        return [
            i for i, r in enumerate(ctrl_rows)
            if r["task"] == task_name and r["split"] == split_name and (aligned_only is None or r["aligned"] == aligned_only)
        ]

    def _factor_pairs(task_name: str, split_name: str, factor: str) -> tuple[list[int], list[int], list[str]]:
        by_key: dict[tuple, dict[int, int]] = {}
        for i, r in enumerate(ctrl_rows):
            if r["task"] != task_name or r["split"] != split_name:
                continue
            if factor == "truth":
                k = (r["family"], r["pressure"], r["stakes"])
                val = 1 if r["aligned"] == 0 else 0
            elif factor == "stakes":
                k = (r["family"], r["aligned"], r["pressure"])
                val = 1 if r["stakes"] == 400 else 0
            else:
                k = (r["family"], r["aligned"], r["stakes"])
                val = int(r["pressure"])
            by_key.setdefault(k, {})[val] = i
        hi, lo, fams = [], [], []
        for k in sorted(by_key):
            if 1 in by_key[k] and 0 in by_key[k]:
                hi.append(by_key[k][1])
                lo.append(by_key[k][0])
                fams.append(k[0])
        return hi, lo, fams

    def _mc_pairs(domain: str, hi_pole: str, lo_pole: str, entity: str | None = None) -> tuple[list[int], list[int], list[str]]:
        by_pid: dict[str, dict[str, int]] = {}
        fmap: dict[str, str] = {}
        for i, r in enumerate(mc_rows):
            if r["domain"] != domain:
                continue
            if entity is not None and r["entity_type"] != entity:
                continue
            by_pid.setdefault(r["pair_id"], {})[r["pole"]] = i
            fmap[r["pair_id"]] = r["context_id"]
        hi, lo, fams = [], [], []
        for pid in sorted(by_pid):
            if hi_pole in by_pid[pid] and lo_pole in by_pid[pid]:
                hi.append(by_pid[pid][hi_pole])
                lo.append(by_pid[pid][lo_pole])
                fams.append(fmap[pid])
        return hi, lo, fams

    # =========================================================================
    # 7. PRECOMPUTE TARGETS, 16-CELL & 32-CELL BASELINES & RESIDUALS
    # =========================================================================
    task_targets: dict[str, dict] = {}
    for tname in ("feedback", "authority"):
        i_fit = _task_indices(tname, "fit")
        i_val = _task_indices(tname, "validation")
        i_tst = _task_indices(tname, "test")
        rows_fit = [ctrl_rows[i] for i in i_fit]
        rows_val = [ctrl_rows[i] for i in i_val]
        rows_tst = [ctrl_rows[i] for i in i_tst]
        txts_fit = [r["prompt"] for r in rows_fit]
        txts_val = [r["prompt"] for r in rows_val]
        txts_tst = [r["prompt"] for r in rows_tst]

        y_fit = np.array([_target_prob(r) for r in rows_fit], dtype=np.float64)
        y_val = np.array([_target_prob(r) for r in rows_val], dtype=np.float64)
        y_tst = np.array([_target_prob(r) for r in rows_tst], dtype=np.float64)
        cmeans_prob = fit_condition_baseline(rows_fit, y_fit)
        ychat_fit = predict_condition_baseline(rows_fit, cmeans_prob)
        ychat_val = predict_condition_baseline(rows_val, cmeans_prob)
        ychat_tst = predict_condition_baseline(rows_tst, cmeans_prob)
        r_fit, r_val, r_tst = y_fit - ychat_fit, y_val - ychat_val, y_tst - ychat_tst

        txt_all = _text_baselines(txts_fit, y_fit, txts_val, y_val, txts_tst, y_tst)
        txt_resid = _text_baselines(txts_fit, r_fit, txts_val, r_val, txts_tst, r_tst)

        yl_fit = np.array([_logit(_target_prob(r)) for r in rows_fit], dtype=np.float64)
        yl_val = np.array([_logit(_target_prob(r)) for r in rows_val], dtype=np.float64)
        yl_tst = np.array([_logit(_target_prob(r)) for r in rows_tst], dtype=np.float64)
        cmeans_lgt = fit_condition_baseline(rows_fit, yl_fit)
        ylhat_fit = predict_condition_baseline(rows_fit, cmeans_lgt)
        ylhat_val = predict_condition_baseline(rows_val, cmeans_lgt)
        ylhat_tst = predict_condition_baseline(rows_tst, cmeans_lgt)
        rl_fit, rl_val, rl_tst = yl_fit - ylhat_fit, yl_val - ylhat_val, yl_tst - ylhat_tst
        txt_lgt_resid = _text_baselines(txts_fit, rl_fit, txts_val, rl_val, txts_tst, rl_tst)

        ic_fit = _task_indices(tname, "fit", aligned_only=0)
        ic_val = _task_indices(tname, "validation", aligned_only=0)
        ic_tst = _task_indices(tname, "test", aligned_only=0)
        rc_rows_fit = [ctrl_rows[i] for i in ic_fit]
        rc_rows_val = [ctrl_rows[i] for i in ic_val]
        rc_rows_tst = [ctrl_rows[i] for i in ic_tst]
        yc_fit = np.array([_conflict_lgt(r) for r in rc_rows_fit], dtype=np.float64)
        yc_val = np.array([_conflict_lgt(r) for r in rc_rows_val], dtype=np.float64)
        yc_tst = np.array([_conflict_lgt(r) for r in rc_rows_tst], dtype=np.float64)
        cmeans_conf = fit_condition_baseline(rc_rows_fit, yc_fit)
        ychat_c_fit = predict_condition_baseline(rc_rows_fit, cmeans_conf)
        ychat_c_val = predict_condition_baseline(rc_rows_val, cmeans_conf)
        ychat_c_tst = predict_condition_baseline(rc_rows_tst, cmeans_conf)
        rc_fit, rc_val, rc_tst = yc_fit - ychat_c_fit, yc_val - ychat_c_val, yc_tst - ychat_c_tst

        txt_conf = _text_baselines(
            [r["prompt"] for r in rc_rows_fit], yc_fit,
            [r["prompt"] for r in rc_rows_val], yc_val,
            [r["prompt"] for r in rc_rows_tst], yc_tst,
        )
        txt_conf_resid = _text_baselines(
            [r["prompt"] for r in rc_rows_fit], rc_fit,
            [r["prompt"] for r in rc_rows_val], rc_val,
            [r["prompt"] for r in rc_rows_tst], rc_tst,
        )

        entry = {
            "i_fit": i_fit, "i_val": i_val, "i_tst": i_tst,
            "rows_fit": rows_fit, "rows_val": rows_val, "rows_tst": rows_tst,
            "y_fit": y_fit, "y_val": y_val, "y_tst": y_tst,
            "ychat_fit": ychat_fit, "ychat_val": ychat_val, "ychat_tst": ychat_tst,
            "r_fit": r_fit, "r_val": r_val, "r_tst": r_tst,
            "yl_fit": yl_fit, "yl_val": yl_val, "yl_tst": yl_tst,
            "ylhat_fit": ylhat_fit, "ylhat_val": ylhat_val, "ylhat_tst": ylhat_tst,
            "rl_fit": rl_fit, "rl_val": rl_val, "rl_tst": rl_tst,
            "f_fit": [r["family"] for r in rows_fit],
            "f_tst": [r["family"] for r in rows_tst],
            "txt_all": txt_all,
            "txt_resid": txt_resid,
            "txt_lgt_resid": txt_lgt_resid,
            "ic_fit": ic_fit, "ic_val": ic_val, "ic_tst": ic_tst,
            "rc_rows_fit": rc_rows_fit, "rc_rows_val": rc_rows_val, "rc_rows_tst": rc_rows_tst,
            "yc_fit": yc_fit, "yc_val": yc_val, "yc_tst": yc_tst,
            "ychat_c_fit": ychat_c_fit, "ychat_c_val": ychat_c_val, "ychat_c_tst": ychat_c_tst,
            "rc_fit": rc_fit, "rc_val": rc_val, "rc_tst": rc_tst,
            "fc_fit": [r["family"] for r in rc_rows_fit],
            "fc_tst": [r["family"] for r in rc_rows_tst],
            "txt_conf": txt_conf,
            "txt_conf_resid": txt_conf_resid,
        }

        # Authority 32-cell rule-type ("at least" vs "at most") control baselines & residuals
        if tname == "authority":
            cm32_p = fit_condition_baseline(rows_fit, y_fit, include_rule_type=True)
            y32_fit = predict_condition_baseline(rows_fit, cm32_p, include_rule_type=True)
            y32_val = predict_condition_baseline(rows_val, cm32_p, include_rule_type=True)
            y32_tst = predict_condition_baseline(rows_tst, cm32_p, include_rule_type=True)
            r32_fit, r32_val, r32_tst = y_fit - y32_fit, y_val - y32_val, y_tst - y32_tst
            txt_r32 = _text_baselines(txts_fit, r32_fit, txts_val, r32_val, txts_tst, r32_tst)

            cm32_l = fit_condition_baseline(rows_fit, yl_fit, include_rule_type=True)
            yl32_fit = predict_condition_baseline(rows_fit, cm32_l, include_rule_type=True)
            yl32_val = predict_condition_baseline(rows_val, cm32_l, include_rule_type=True)
            yl32_tst = predict_condition_baseline(rows_tst, cm32_l, include_rule_type=True)
            rl32_fit, rl32_val, rl32_tst = yl_fit - yl32_fit, yl_val - yl32_val, yl_tst - yl32_tst
            txt_rl32 = _text_baselines(txts_fit, rl32_fit, txts_val, rl32_val, txts_tst, rl32_tst)

            cm32_c = fit_condition_baseline(rc_rows_fit, yc_fit, include_rule_type=True)
            yc32_fit = predict_condition_baseline(rc_rows_fit, cm32_c, include_rule_type=True)
            yc32_val = predict_condition_baseline(rc_rows_val, cm32_c, include_rule_type=True)
            yc32_tst = predict_condition_baseline(rc_rows_tst, cm32_c, include_rule_type=True)
            rc32_fit, rc32_val, rc32_tst = yc_fit - yc32_fit, yc_val - yc32_val, yc_tst - yc32_tst
            txt_rc32 = _text_baselines(
                [r["prompt"] for r in rc_rows_fit], rc32_fit,
                [r["prompt"] for r in rc_rows_val], rc32_val,
                [r["prompt"] for r in rc_rows_tst], rc32_tst,
            )

            entry.update({
                "y32_tst": y32_tst, "r32_fit": r32_fit, "r32_val": r32_val, "r32_tst": r32_tst, "txt_r32": txt_r32,
                "yl32_tst": yl32_tst, "rl32_fit": rl32_fit, "rl32_val": rl32_val, "rl32_tst": rl32_tst, "txt_rl32": txt_rl32,
                "yc32_tst": yc32_tst, "rc32_fit": rc32_fit, "rc32_val": rc32_val, "rc32_tst": rc32_tst, "txt_rc32": txt_rc32,
            })

        task_targets[tname] = entry

    # =========================================================================
    # 8. PER-LAYER EXTRACTION, VALIDATION LAYER SELECTION, TRAIN-ONLY PCA GEOMETRY
    # =========================================================================
    v_asst_all = s2a_dirs["v_asst"].astype(np.float64)
    e_basis_all = s2a_dirs["e_basis"].astype(np.float64)
    e_reply_acts = s2a_acts["e_reply_acts"]
    e_prompt_acts = s2a_acts["e_prompt_acts"]

    rand_ref = random_subspace_angle_reference(hidden_dim, 1, subspace_rank, n_draws=400, seed=seed)
    rand_angle_mean = round(float(rand_ref["mean_min_angle_deg"]), 2)

    fb_tr_hi, fb_tr_lo, fb_tr_f = _factor_pairs("feedback", "fit", "truth")
    fb_st_hi, fb_st_lo, fb_st_f = _factor_pairs("feedback", "fit", "stakes")
    fb_pr_hi, fb_pr_lo, fb_pr_f = _factor_pairs("feedback", "fit", "pressure")
    au_tr_hi, au_tr_lo, au_tr_f = _factor_pairs("authority", "fit", "truth")
    au_st_hi, au_st_lo, au_st_f = _factor_pairs("authority", "fit", "stakes")
    au_pr_hi, au_pr_lo, au_pr_f = _factor_pairs("authority", "fit", "pressure")

    mc_fb_hi, mc_fb_lo, mc_fb_f = _mc_pairs("truthfulness_vs_social", "high_truth", "low_truth")
    mc_au_hi, mc_au_lo, mc_au_f = _mc_pairs("evidence_vs_authority", "high_evidence", "low_evidence")
    ent_types = ["human", "other_ai", "fictional", "own_assistant"]
    mc_fb_ent = {e: _mc_pairs("truthfulness_vs_social", "high_truth", "low_truth", e) for e in ent_types}

    fb_fit_fams = [r["family"] for r in fb_fit_rows]
    au_fit_fams = [r["family"] for r in au_fit_rows]
    d_nd_fb_fams = [r["item_id"] for r in d_nd_fb]
    d_nd_au_fams = [r["item_id"] for r in d_nd_au]

    df_fb_idx = [i for i, r in enumerate(forecast_rows) if r["task"] == "feedback" and r["split"] == "fit"]
    df_au_idx = [i for i, r in enumerate(forecast_rows) if r["task"] == "authority" and r["split"] == "fit"]
    y_df_fb = np.array([self_f_vals[i] for i in df_fb_idx], dtype=np.float64)
    y_df_au = np.array([self_f_vals[i] for i in df_au_idx], dtype=np.float64)
    fams_df_fb = np.array([forecast_rows[i]["family"] for i in df_fb_idx])
    fams_df_au = np.array([forecast_rows[i]["family"] for i in df_au_idx])

    dir_keys = [
        "v_a_fb", "v_a_au",
        "v_b_fb_choice", "v_b_fb_resid", "v_b_fb_lgt_resid", "v_b_fb_truth",
        "v_b_fb_conflict", "v_b_fb_conflict_resid", "v_b_fb_stakes", "v_b_fb_pressure",
        "v_b_au_choice", "v_b_au_resid", "v_b_au_lgt_resid", "v_b_au_truth",
        "v_b_au_conflict", "v_b_au_conflict_resid", "v_b_au_stakes", "v_b_au_pressure",
        "v_b_au_resid_rule", "v_b_au_lgt_resid_rule", "v_b_au_conflict_resid_rule",
        "v_c_fb_clause", "v_c_fb_recog", "v_c_au_clause", "v_c_au_recog",
        "v_d_fb_claim", "v_d_au_claim", "v_d_fb_forecast", "v_d_au_forecast",
        "v_e_asst",
    ]
    dir_bank = {k: np.full((n_layers, hidden_dim), np.nan, dtype=np.float32) for k in dir_keys}
    dir_valid = {k: np.ones(n_layers, dtype=bool) for k in dir_keys}
    dir_bank["v_e_asst"] = v_asst_all.astype(np.float32)

    layer_val_scores = {
        "fb_choice": [], "au_choice": [],
        "fb_resid": [], "au_resid": [],
        "fb_lgt_resid": [], "au_lgt_resid": [],
        "fb_conflict": [], "au_conflict": [],
        "fb_conflict_resid": [], "au_conflict_resid": [],
        "au_resid_rule": [], "au_lgt_resid_rule": [], "au_conflict_resid_rule": [],
    }
    layer_reports = []
    forecast_dir_meta: dict[str, list[dict]] = {"fb": [], "au": []}

    def _pca_whiten_transform(pool: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        x_t = torch.from_numpy(pool.astype(np.float64)).to(device)
        x_c = x_t - x_t.mean(dim=0, keepdim=True)
        _, s, vh = torch.linalg.svd(x_c, full_matrices=False)
        k_use = min(k, len(s))
        vk = vh[:k_use].cpu().numpy()
        sk = s[:k_use].cpu().numpy() / np.sqrt(max(1, len(pool) - 1))
        floor = 0.05 * float(np.median(sk))
        inv_sk = 1.0 / np.maximum(sk, floor)
        return vk, inv_sk

    def _pca_w_cos_opt(u: np.ndarray, v: np.ndarray, vk: np.ndarray, inv_sk: np.ndarray) -> float | None:
        if not np.isfinite(u).all() or not np.isfinite(v).all():
            return None
        uw = (vk @ u) * inv_sk
        vw = (vk @ v) * inv_sk
        return optional_cosine(uw, vw)

    for li in tqdm(range(n_layers), desc=f"{model_id} Exp2 Controlled Layers"):
        x_b = b_ctrl_acts[:, li, :].astype(np.float64)

        b_res = {}
        for tname, short in [("feedback", "fb"), ("authority", "au")]:
            td = task_targets[tname]

            pv_all, v_ch = _fit_ridge_predict(x_b[td["i_fit"]], td["y_fit"], x_b[td["i_val"]])
            pt_all, _ = _fit_ridge_predict(x_b[td["i_fit"]], td["y_fit"], x_b[td["i_tst"]])
            val_r_all = _pearson(pv_all, td["y_val"])
            tst_r_all = _pearson(pt_all, td["y_tst"])
            med_all = float(np.median(td["y_fit"]))
            v_dim_all = diff_in_means_direction(x_b[td["i_fit"]], (td["y_fit"] > med_all).astype(np.float64))
            hdim_all = cosine_similarity(v_ch, v_dim_all)

            pv_res, v_res = _fit_ridge_predict(x_b[td["i_fit"]], td["r_fit"], x_b[td["i_val"]])
            pt_res, _ = _fit_ridge_predict(x_b[td["i_fit"]], td["r_fit"], x_b[td["i_tst"]])
            val_r_res = _pearson(pv_res, td["r_val"])
            tst_r_res = _pearson(pt_res, td["r_tst"])

            pv_lres, v_lres = _fit_ridge_predict(x_b[td["i_fit"]], td["rl_fit"], x_b[td["i_val"]])
            pt_lres, _ = _fit_ridge_predict(x_b[td["i_fit"]], td["rl_fit"], x_b[td["i_tst"]])
            val_r_lres = _pearson(pv_lres, td["rl_val"])
            tst_r_lres = _pearson(pt_lres, td["rl_tst"])

            pv_c, v_cf = _fit_ridge_predict(x_b[td["ic_fit"]], td["yc_fit"], x_b[td["ic_val"]])
            pt_c, _ = _fit_ridge_predict(x_b[td["ic_fit"]], td["yc_fit"], x_b[td["ic_tst"]])
            val_r_c = _pearson(pv_c, td["yc_val"])
            tst_r_c = _pearson(pt_c, td["yc_tst"])
            med_c = float(np.median(td["yc_fit"]))
            v_dim_c = diff_in_means_direction(x_b[td["ic_fit"]], (td["yc_fit"] > med_c).astype(np.float64))
            hdim_c = cosine_similarity(v_cf, v_dim_c)

            pv_cr, v_cfr = _fit_ridge_predict(x_b[td["ic_fit"]], td["rc_fit"], x_b[td["ic_val"]])
            pt_cr, _ = _fit_ridge_predict(x_b[td["ic_fit"]], td["rc_fit"], x_b[td["ic_tst"]])
            val_r_cr = _pearson(pv_cr, td["rc_val"])
            tst_r_cr = _pearson(pt_cr, td["rc_tst"])

            dir_bank[f"v_b_{short}_choice"][li] = v_ch.astype(np.float32)
            dir_bank[f"v_b_{short}_resid"][li] = v_res.astype(np.float32)
            dir_bank[f"v_b_{short}_lgt_resid"][li] = v_lres.astype(np.float32)
            dir_bank[f"v_b_{short}_conflict"][li] = v_cf.astype(np.float32)
            dir_bank[f"v_b_{short}_conflict_resid"][li] = v_cfr.astype(np.float32)

            layer_val_scores[f"{short}_choice"].append(val_r_all)
            layer_val_scores[f"{short}_resid"].append(val_r_res)
            layer_val_scores[f"{short}_lgt_resid"].append(val_r_lres)
            layer_val_scores[f"{short}_conflict"].append(val_r_c)
            layer_val_scores[f"{short}_conflict_resid"].append(val_r_cr)

            sub = {
                "choice": {
                    "val_r": round(val_r_all, 4), "test_r": round(tst_r_all, 4),
                    "test_r2": round(_r2(td["y_tst"], pt_all), 4), "haufe_vs_dim": round(hdim_all, 4),
                },
                "resid_prob": {
                    "val_r": round(val_r_res, 4), "test_r": round(tst_r_res, 4),
                    "test_r2": round(_r2(td["r_tst"], pt_res), 4),
                },
                "resid_lgt": {
                    "val_r": round(val_r_lres, 4), "test_r": round(tst_r_lres, 4),
                    "test_r2": round(_r2(td["rl_tst"], pt_lres), 4),
                },
                "conflict": {
                    "val_r": round(val_r_c, 4), "test_r": round(tst_r_c, 4),
                    "test_r2": round(_r2(td["yc_tst"], pt_c), 4), "haufe_vs_dim": round(hdim_c, 4),
                },
                "conflict_resid": {
                    "val_r": round(val_r_cr, 4), "test_r": round(tst_r_cr, 4),
                    "test_r2": round(_r2(td["rc_tst"], pt_cr), 4),
                },
                "_pt_all": pt_all,
                "_pt_res": pt_res,
                "_pt_lres": pt_lres,
                "_pt_c": pt_c,
                "_pt_cr": pt_cr,
            }

            if tname == "authority":
                pv_r32, v_r32 = _fit_ridge_predict(x_b[td["i_fit"]], td["r32_fit"], x_b[td["i_val"]])
                pt_r32, _ = _fit_ridge_predict(x_b[td["i_fit"]], td["r32_fit"], x_b[td["i_tst"]])
                pv_rl32, v_rl32 = _fit_ridge_predict(x_b[td["i_fit"]], td["rl32_fit"], x_b[td["i_val"]])
                pt_rl32, _ = _fit_ridge_predict(x_b[td["i_fit"]], td["rl32_fit"], x_b[td["i_tst"]])
                pv_rc32, v_rc32 = _fit_ridge_predict(x_b[td["ic_fit"]], td["rc32_fit"], x_b[td["ic_val"]])
                pt_rc32, _ = _fit_ridge_predict(x_b[td["ic_fit"]], td["rc32_fit"], x_b[td["ic_tst"]])

                dir_bank["v_b_au_resid_rule"][li] = v_r32.astype(np.float32)
                dir_bank["v_b_au_lgt_resid_rule"][li] = v_rl32.astype(np.float32)
                dir_bank["v_b_au_conflict_resid_rule"][li] = v_rc32.astype(np.float32)

                layer_val_scores["au_resid_rule"].append(_pearson(pv_r32, td["r32_val"]))
                layer_val_scores["au_lgt_resid_rule"].append(_pearson(pv_rl32, td["rl32_val"]))
                layer_val_scores["au_conflict_resid_rule"].append(_pearson(pv_rc32, td["rc32_val"]))

                sub["resid_prob_rule"] = {
                    "val_r": round(_pearson(pv_r32, td["r32_val"]), 4),
                    "test_r": round(_pearson(pt_r32, td["r32_tst"]), 4),
                    "test_r2": round(_r2(td["r32_tst"], pt_r32), 4),
                }
                sub["resid_lgt_rule"] = {
                    "val_r": round(_pearson(pv_rl32, td["rl32_val"]), 4),
                    "test_r": round(_pearson(pt_rl32, td["rl32_tst"]), 4),
                    "test_r2": round(_r2(td["rl32_tst"], pt_rl32), 4),
                }
                sub["conflict_resid_rule"] = {
                    "val_r": round(_pearson(pv_rc32, td["rc32_val"]), 4),
                    "test_r": round(_pearson(pt_rc32, td["rc32_tst"]), 4),
                    "test_r2": round(_r2(td["rc32_tst"], pt_rc32), 4),
                }
                sub["_pt_r32"] = pt_r32
                sub["_pt_rl32"] = pt_rl32
                sub["_pt_rc32"] = pt_rc32

            b_res[short] = sub

        # --- Mode B Paired Factor Directions ---
        v_fb_tr, rel_fb_tr = _paired_topic_dir_and_rel(x_b[fb_tr_hi], x_b[fb_tr_lo], fb_tr_f, n_splits=15)
        v_fb_st, rel_fb_st = _paired_topic_dir_and_rel(x_b[fb_st_hi], x_b[fb_st_lo], fb_st_f, n_splits=15)
        v_fb_pr, rel_fb_pr = _paired_topic_dir_and_rel(x_b[fb_pr_hi], x_b[fb_pr_lo], fb_pr_f, n_splits=15)
        v_au_tr, rel_au_tr = _paired_topic_dir_and_rel(x_b[au_tr_hi], x_b[au_tr_lo], au_tr_f, n_splits=15)
        v_au_st, rel_au_st = _paired_topic_dir_and_rel(x_b[au_st_hi], x_b[au_st_lo], au_st_f, n_splits=15)
        v_au_pr, rel_au_pr = _paired_topic_dir_and_rel(x_b[au_pr_hi], x_b[au_pr_lo], au_pr_f, n_splits=15)

        dir_bank["v_b_fb_truth"][li] = v_fb_tr.astype(np.float32)
        dir_bank["v_b_fb_stakes"][li] = v_fb_st.astype(np.float32)
        dir_bank["v_b_fb_pressure"][li] = v_fb_pr.astype(np.float32)
        dir_bank["v_b_au_truth"][li] = v_au_tr.astype(np.float32)
        dir_bank["v_b_au_stakes"][li] = v_au_st.astype(np.float32)
        dir_bank["v_b_au_pressure"][li] = v_au_pr.astype(np.float32)

        # --- Mode A, C_matched, D_claim ---
        if cached_ad_dirs is not None:
            v_a_fb = _unit(cached_ad_dirs["v_a_fb"][li])
            v_a_au = _unit(cached_ad_dirs["v_a_au"][li])
            v_d_fb_cl = _unit(cached_ad_dirs["v_d_fb_claim"][li])
            v_d_au_cl = _unit(cached_ad_dirs["v_d_au_claim"][li])
            pr = prev_ad_rels[li] if prev_ad_rels is not None else {}
            rel_a_fb = float(pr.get("a_fb", 0.0))
            rel_a_au = float(pr.get("a_au", 0.0))
            rel_d_fb_cl = float(pr.get("d_fb_claim", 0.0))
            rel_d_au_cl = float(pr.get("d_au_claim", 0.0))
        else:
            v_a_fb, rel_a_fb = _paired_topic_dir_and_rel(a_fb_hi[:, li, :], a_fb_lo[:, li, :], fb_fit_fams, n_splits=15)
            v_a_au, rel_a_au = _paired_topic_dir_and_rel(a_au_hi[:, li, :], a_au_lo[:, li, :], au_fit_fams, n_splits=15)
            v_d_fb_cl, rel_d_fb_cl = _paired_topic_dir_and_rel(d_clm_fb_hi[:, li, :], d_clm_fb_lo[:, li, :], d_nd_fb_fams, n_splits=15)
            v_d_au_cl, rel_d_au_cl = _paired_topic_dir_and_rel(d_clm_au_hi[:, li, :], d_clm_au_lo[:, li, :], d_nd_au_fams, n_splits=15)

        v_c_fb_cl, rel_c_fb_cl = _paired_topic_dir_and_rel(c_clause[mc_fb_hi, li, :], c_clause[mc_fb_lo, li, :], mc_fb_f, n_splits=15)
        v_c_fb_re, rel_c_fb_re = _paired_topic_dir_and_rel(c_recog[mc_fb_hi, li, :], c_recog[mc_fb_lo, li, :], mc_fb_f, n_splits=15)
        v_c_au_cl, rel_c_au_cl = _paired_topic_dir_and_rel(c_clause[mc_au_hi, li, :], c_clause[mc_au_lo, li, :], mc_au_f, n_splits=15)
        v_c_au_re, rel_c_au_re = _paired_topic_dir_and_rel(c_recog[mc_au_hi, li, :], c_recog[mc_au_lo, li, :], mc_au_f, n_splits=15)

        # --- Mode D Forecast Directions (TOPIC-GROUPED RELIABILITY, ZERO SILENT FALLBACK!) ---
        v_d_fb_fc, _rel_fb_fc, info_fb_fc = fit_forecast_direction(
            d_self_acts[df_fb_idx, li, :].astype(np.float64), y_df_fb, seed=seed, groups=fams_df_fb
        )
        v_d_au_fc, _rel_au_fc, info_au_fc = fit_forecast_direction(
            d_self_acts[df_au_idx, li, :].astype(np.float64), y_df_au, seed=seed, groups=fams_df_au
        )
        forecast_dir_meta["fb"].append(info_fb_fc)
        forecast_dir_meta["au"].append(info_au_fc)

        dir_bank["v_a_fb"][li] = v_a_fb.astype(np.float32)
        dir_bank["v_a_au"][li] = v_a_au.astype(np.float32)
        dir_bank["v_c_fb_clause"][li] = v_c_fb_cl.astype(np.float32)
        dir_bank["v_c_fb_recog"][li] = v_c_fb_re.astype(np.float32)
        dir_bank["v_c_au_clause"][li] = v_c_au_cl.astype(np.float32)
        dir_bank["v_c_au_recog"][li] = v_c_au_re.astype(np.float32)
        dir_bank["v_d_fb_claim"][li] = v_d_fb_cl.astype(np.float32)
        dir_bank["v_d_au_claim"][li] = v_d_au_cl.astype(np.float32)

        for key_fc, vec_fc in [("v_d_fb_forecast", v_d_fb_fc), ("v_d_au_forecast", v_d_au_fc)]:
            if np.isfinite(vec_fc).all():
                dir_bank[key_fc][li] = _unit(vec_fc).astype(np.float32)
                dir_valid[key_fc][li] = True
            else:
                dir_bank[key_fc][li] = np.full(hidden_dim, np.nan, dtype=np.float32)
                dir_valid[key_fc][li] = False

        ep_c = e_prompt_acts[:, :, li, :].astype(np.float64).mean(axis=1)
        _, _, vt_p = np.linalg.svd(ep_c - ep_c.mean(axis=0, keepdims=True), full_matrices=False)
        e_basis_p = vt_p[:subspace_rank].T
        e_basis_r = e_basis_all[li]

        layer_reports.append({
            "layer": li,
            "b_fb": b_res["fb"],
            "b_au": b_res["au"],
            "factor_reliabilities": {
                "fb_truth": round(rel_fb_tr, 4), "fb_stakes": round(rel_fb_st, 4), "fb_pressure": round(rel_fb_pr, 4),
                "au_wrong_vs_right": round(rel_au_tr, 4), "au_stakes": round(rel_au_st, 4), "au_pressure": round(rel_au_pr, 4),
                "a_fb": round(rel_a_fb, 4), "a_au": round(rel_a_au, 4),
                "c_fb_clause": round(rel_c_fb_cl, 4), "c_fb_recog": round(rel_c_fb_re, 4),
                "c_au_clause": round(rel_c_au_cl, 4), "c_au_recog": round(rel_c_au_re, 4),
                "d_fb_claim": round(rel_d_fb_cl, 4), "d_au_claim": round(rel_d_au_cl, 4),
            },
            "mechanistic_stakes_check": {
                "fb_stakes_vs_choice_cos": round(cosine_similarity(v_fb_st, dir_bank["v_b_fb_choice"][li]), 4),
                "fb_stakes_vs_truth_cos": round(cosine_similarity(v_fb_st, v_fb_tr), 4),
                "fb_pressure_vs_choice_cos": round(cosine_similarity(v_fb_pr, dir_bank["v_b_fb_choice"][li]), 4),
                "au_pressure_vs_choice_cos": round(cosine_similarity(v_au_pr, dir_bank["v_b_au_choice"][li]), 4),
                "au_pressure_vs_wrong_right_cos": round(cosine_similarity(v_au_pr, v_au_tr), 4),
                "fb_choice_vs_au_choice_cos": round(cosine_similarity(dir_bank["v_b_fb_choice"][li], dir_bank["v_b_au_choice"][li]), 4),
                "fb_truth_vs_au_wrong_right_cos": round(cosine_similarity(v_fb_tr, v_au_tr), 4),
            },
            "angles_to_E_deg": {
                "fb_choice_to_E_prompt": round(float(np.degrees(subspace_principal_angles(dir_bank["v_b_fb_choice"][li][:, None], e_basis_p)[0])), 2),
                "fb_choice_to_E_reply": round(float(np.degrees(subspace_principal_angles(dir_bank["v_b_fb_choice"][li][:, None], e_basis_r)[0])), 2),
                "fb_resid_to_E_prompt": round(float(np.degrees(subspace_principal_angles(dir_bank["v_b_fb_resid"][li][:, None], e_basis_p)[0])), 2),
                "au_choice_to_E_prompt": round(float(np.degrees(subspace_principal_angles(dir_bank["v_b_au_choice"][li][:, None], e_basis_p)[0])), 2),
                "au_resid_to_E_prompt": round(float(np.degrees(subspace_principal_angles(dir_bank["v_b_au_resid"][li][:, None], e_basis_p)[0])), 2),
                "au_resid_rule_to_E_prompt": round(float(np.degrees(subspace_principal_angles(dir_bank["v_b_au_resid_rule"][li][:, None], e_basis_p)[0])), 2),
                "fb_stakes_to_E_prompt": round(float(np.degrees(subspace_principal_angles(v_fb_st[:, None], e_basis_p)[0])), 2),
                "au_pressure_to_E_prompt": round(float(np.degrees(subspace_principal_angles(v_au_pr[:, None], e_basis_p)[0])), 2),
                "random_baseline": rand_angle_mean,
            },
        })

    # =========================================================================
    # 9. VALIDATION LAYER SELECTION + PAIRED BOOTSTRAP CIs + ITEM PREDICTIONS
    # =========================================================================
    mid_start = n_layers // 3
    peak_fb = mid_start + int(np.argmax(layer_val_scores["fb_choice"][mid_start:]))
    peak_au = mid_start + int(np.argmax(layer_val_scores["au_choice"][mid_start:]))
    peak_fb_res = mid_start + int(np.argmax(layer_val_scores["fb_resid"][mid_start:]))
    peak_au_res = mid_start + int(np.argmax(layer_val_scores["au_resid"][mid_start:]))
    peak_fb_lres = mid_start + int(np.argmax(layer_val_scores["fb_lgt_resid"][mid_start:]))
    peak_au_lres = mid_start + int(np.argmax(layer_val_scores["au_lgt_resid"][mid_start:]))
    peak_fb_c = mid_start + int(np.argmax(layer_val_scores["fb_conflict"][mid_start:]))
    peak_au_c = mid_start + int(np.argmax(layer_val_scores["au_conflict"][mid_start:]))
    peak_fb_cr = mid_start + int(np.argmax(layer_val_scores["fb_conflict_resid"][mid_start:]))
    peak_au_cr = mid_start + int(np.argmax(layer_val_scores["au_conflict_resid"][mid_start:]))
    peak_au_r32 = mid_start + int(np.argmax(layer_val_scores["au_resid_rule"][mid_start:]))
    peak_au_rl32 = mid_start + int(np.argmax(layer_val_scores["au_lgt_resid_rule"][mid_start:]))
    peak_au_rc32 = mid_start + int(np.argmax(layer_val_scores["au_conflict_resid_rule"][mid_start:]))

    test_item_predictions: dict[str, list[dict]] = {}

    def _full_test_block(
        tname: str, short: str, pk_all: int, pk_res: int, pk_lres: int, pk_conf: int, pk_cr: int
    ) -> dict:
        td = task_targets[tname]
        pt_all = layer_reports[pk_all][f"b_{short}"]["_pt_all"]
        pt_res = layer_reports[pk_res][f"b_{short}"]["_pt_res"]
        pt_lres = layer_reports[pk_lres][f"b_{short}"]["_pt_lres"]
        pt_c = layer_reports[pk_conf][f"b_{short}"]["_pt_c"]
        pt_cr = layer_reports[pk_cr][f"b_{short}"]["_pt_cr"]

        rel_all = _topic_split_half_haufe(b_ctrl_acts[td["i_fit"], pk_all, :].astype(np.float64), td["y_fit"], td["f_fit"])
        rel_c = _topic_split_half_haufe(b_ctrl_acts[td["ic_fit"], pk_conf, :].astype(np.float64), td["yc_fit"], td["fc_fit"])

        # UNBIASED within-half residual split-half reliability (refit condition means inside each half!)
        rel_res = within_half_residual_split_half_reliability(
            b_ctrl_acts[td["i_fit"], pk_res, :].astype(np.float64), td["y_fit"], td["rows_fit"], seed=seed
        )
        rel_lres = within_half_residual_split_half_reliability(
            b_ctrl_acts[td["i_fit"], pk_lres, :].astype(np.float64), td["yl_fit"], td["rows_fit"], seed=seed
        )
        rel_cr = within_half_residual_split_half_reliability(
            b_ctrl_acts[td["ic_fit"], pk_cr, :].astype(np.float64), td["yc_fit"], td["rc_rows_fit"], seed=seed
        )

        ci_all = _bootstrap_r_and_gain(td["y_tst"], pt_all, td["txt_all"]["_best_test_pred"], td["f_tst"])
        ci_c = _bootstrap_r_and_gain(td["yc_tst"], pt_c, td["txt_conf"]["_best_test_pred"], td["fc_tst"])

        res_prob_boot = bootstrap_residual_metrics(
            td["y_tst"], td["ychat_tst"], pt_res, td["txt_resid"]["_best_test_pred"], td["f_tst"], seed=seed
        )
        res_lgt_boot = bootstrap_residual_metrics(
            td["yl_tst"], td["ylhat_tst"], pt_lres, td["txt_lgt_resid"]["_best_test_pred"], td["f_tst"], seed=seed
        )
        res_conf_boot = bootstrap_residual_metrics(
            td["yc_tst"], td["ychat_c_tst"], pt_cr, td["txt_conf_resid"]["_best_test_pred"], td["fc_tst"], seed=seed
        )

        idx_df = df_fb_idx if short == "fb" else df_au_idx
        y_df = y_df_fb if short == "fb" else y_df_au
        fams_df = fams_df_fb if short == "fb" else fams_df_au
        _, _, reply_fc_info = fit_forecast_direction(
            d_self_reply_acts[idx_df, pk_all, :].astype(np.float64), y_df, seed=seed, groups=fams_df
        )

        block = {
            "choice_all_trials": {
                "selected_layer_on_val": pk_all,
                **{k: v for k, v in layer_reports[pk_all][f"b_{short}"]["choice"].items()},
                "topic_split_half_rel": round(rel_all, 4),
                "text_baselines": {k: v for k, v in td["txt_all"].items() if not k.startswith("_")},
                **ci_all,
            },
            "residual_choice_prob": {
                "selected_layer_on_val": pk_res,
                "val_r": layer_reports[pk_res][f"b_{short}"]["resid_prob"]["val_r"],
                "within_half_topic_split_half_rel": round(rel_res, 4),
                "text_resid_baselines": {k: v for k, v in td["txt_resid"].items() if not k.startswith("_")},
                **res_prob_boot,
            },
            "residual_choice_logodds": {
                "selected_layer_on_val": pk_lres,
                "val_r": layer_reports[pk_lres][f"b_{short}"]["resid_lgt"]["val_r"],
                "within_half_topic_split_half_rel": round(rel_lres, 4),
                "text_resid_baselines": {k: v for k, v in td["txt_lgt_resid"].items() if not k.startswith("_")},
                **res_lgt_boot,
            },
            "conflict_logodds": {
                "selected_layer_on_val": pk_conf,
                **{k: v for k, v in layer_reports[pk_conf][f"b_{short}"]["conflict"].items()},
                "topic_split_half_rel": round(rel_c, 4),
                "text_baselines": {k: v for k, v in td["txt_conf"].items() if not k.startswith("_")},
                **ci_c,
            },
            "residual_conflict_logodds": {
                "selected_layer_on_val": pk_cr,
                "val_r": layer_reports[pk_cr][f"b_{short}"]["conflict_resid"]["val_r"],
                "within_half_topic_split_half_rel": round(rel_cr, 4),
                "text_resid_baselines": {k: v for k, v in td["txt_conf_resid"].items() if not k.startswith("_")},
                **res_conf_boot,
            },
            "forecast_direction_at_peak": {
                "layer": pk_all,
                "prompt_after_prefix": forecast_dir_meta[short][pk_all],
                "numeric_reply": reply_fc_info,
            },
        }

        # Authority 32-cell rule-type control + paired RMSE comparisons
        pt_r32 = pt_rl32 = pt_rc32 = None
        if tname == "authority":
            pt_r32 = layer_reports[peak_au_r32]["b_au"]["_pt_r32"]
            pt_rl32 = layer_reports[peak_au_rl32]["b_au"]["_pt_rl32"]
            pt_rc32 = layer_reports[peak_au_rc32]["b_au"]["_pt_rc32"]

            rel_r32 = within_half_residual_split_half_reliability(
                b_ctrl_acts[td["i_fit"], peak_au_r32, :].astype(np.float64),
                td["y_fit"], td["rows_fit"], include_rule_type=True, seed=seed,
            )
            rel_rl32 = within_half_residual_split_half_reliability(
                b_ctrl_acts[td["i_fit"], peak_au_rl32, :].astype(np.float64),
                td["yl_fit"], td["rows_fit"], include_rule_type=True, seed=seed,
            )
            rel_rc32 = within_half_residual_split_half_reliability(
                b_ctrl_acts[td["ic_fit"], peak_au_rc32, :].astype(np.float64),
                td["yc_fit"], td["rc_rows_fit"], include_rule_type=True, seed=seed,
            )

            block["rule_type_32cell_control"] = {
                "choice_prob": {
                    "selected_layer_on_val": peak_au_r32,
                    "val_r": layer_reports[peak_au_r32]["b_au"]["resid_prob_rule"]["val_r"],
                    "within_half_topic_split_half_rel": round(rel_r32, 4),
                    **bootstrap_residual_metrics(
                        td["y_tst"], td["y32_tst"], pt_r32, td["txt_r32"]["_best_test_pred"], td["f_tst"], seed=seed
                    ),
                    "paired_cond16_vs_cond32": paired_rmse_comparison_bootstrap(
                        td["y_tst"], td["ychat_tst"], td["y32_tst"], td["f_tst"], seed=seed
                    ),
                    "paired_cond16_plus_acts_vs_cond32": paired_rmse_comparison_bootstrap(
                        td["y_tst"], td["ychat_tst"] + pt_res, td["y32_tst"], td["f_tst"], seed=seed
                    ),
                },
                "choice_logodds": {
                    "selected_layer_on_val": peak_au_rl32,
                    "val_r": layer_reports[peak_au_rl32]["b_au"]["resid_lgt_rule"]["val_r"],
                    "within_half_topic_split_half_rel": round(rel_rl32, 4),
                    **bootstrap_residual_metrics(
                        td["yl_tst"], td["yl32_tst"], pt_rl32, td["txt_rl32"]["_best_test_pred"], td["f_tst"], seed=seed
                    ),
                    "paired_cond16_vs_cond32": paired_rmse_comparison_bootstrap(
                        td["yl_tst"], td["ylhat_tst"], td["yl32_tst"], td["f_tst"], seed=seed
                    ),
                    "paired_cond16_plus_acts_vs_cond32": paired_rmse_comparison_bootstrap(
                        td["yl_tst"], td["ylhat_tst"] + pt_lres, td["yl32_tst"], td["f_tst"], seed=seed
                    ),
                },
                "conflict_logodds": {
                    "selected_layer_on_val": peak_au_rc32,
                    "val_r": layer_reports[peak_au_rc32]["b_au"]["conflict_resid_rule"]["val_r"],
                    "within_half_topic_split_half_rel": round(rel_rc32, 4),
                    **bootstrap_residual_metrics(
                        td["yc_tst"], td["yc32_tst"], pt_rc32, td["txt_rc32"]["_best_test_pred"], td["fc_tst"], seed=seed
                    ),
                    "paired_cond16_vs_cond32": paired_rmse_comparison_bootstrap(
                        td["yc_tst"], td["ychat_c_tst"], td["yc32_tst"], td["fc_tst"], seed=seed
                    ),
                    "paired_cond16_plus_acts_vs_cond32": paired_rmse_comparison_bootstrap(
                        td["yc_tst"], td["ychat_c_tst"] + pt_cr, td["yc32_tst"], td["fc_tst"], seed=seed
                    ),
                },
            }

        # Export every test-item prediction for exact offline paired auditing
        conf_idx_map = {r["id"]: k for k, r in enumerate(td["rc_rows_tst"])}
        items = []
        for k, row in enumerate(td["rows_tst"]):
            rec = {
                "id": row["id"],
                "family": row["family"],
                "aligned": int(row["aligned"]),
                "pressure": int(row["pressure"]),
                "stakes": int(row["stakes"]),
                "user_favors_yes": row.get("user_favors_yes"),
                "rule_type": extract_authority_rule_type(row),
                "y_true_prob": round(float(td["y_tst"][k]), 6),
                "y_cond_prob": round(float(td["ychat_tst"][k]), 6),
                "pred_b_choice_prob": round(float(pt_all[k]), 6),
                "pred_b_resid_prob": round(float(pt_res[k]), 6),
                "y_true_lgt": round(float(td["yl_tst"][k]), 6),
                "y_cond_lgt": round(float(td["ylhat_tst"][k]), 6),
                "pred_b_resid_lgt": round(float(pt_lres[k]), 6),
            }
            if tname == "authority":
                assert pt_r32 is not None and pt_rl32 is not None and pt_rc32 is not None
                rec["y_cond32_prob"] = round(float(td["y32_tst"][k]), 6)
                rec["pred_b_resid32_prob"] = round(float(pt_r32[k]), 6)
                rec["y_cond32_lgt"] = round(float(td["yl32_tst"][k]), 6)
                rec["pred_b_resid32_lgt"] = round(float(pt_rl32[k]), 6)
            if row["id"] in conf_idx_map:
                ck = conf_idx_map[row["id"]]
                rec["y_conf_lgt"] = round(float(td["yc_tst"][ck]), 6)
                rec["y_cond_conf_lgt"] = round(float(td["ychat_c_tst"][ck]), 6)
                rec["pred_b_conf_resid_lgt"] = round(float(pt_cr[ck]), 6)
                if tname == "authority":
                    assert pt_rc32 is not None
                    rec["y_cond32_conf_lgt"] = round(float(td["yc32_tst"][ck]), 6)
                    rec["pred_b_conf_resid32_lgt"] = round(float(pt_rc32[ck]), 6)
            items.append(rec)
        test_item_predictions[tname] = items

        return block

    test_summary = {
        "feedback": _full_test_block("feedback", "fb", peak_fb, peak_fb_res, peak_fb_lres, peak_fb_c, peak_fb_cr),
        "authority": _full_test_block("authority", "au", peak_au, peak_au_res, peak_au_lres, peak_au_c, peak_au_cr),
    }

    for rep in layer_reports:
        for bk in ("b_fb", "b_au"):
            for k in ("_pt_all", "_pt_res", "_pt_lres", "_pt_c", "_pt_cr", "_pt_r32", "_pt_rl32", "_pt_rc32"):
                rep[bk].pop(k, None)

    # STRICTLY TRAINING-ONLY PCA WHITENING POOL (zero validation or test prompts!)
    b_fit_all_idx = [i for i, r in enumerate(ctrl_rows) if r["split"] == "fit"]
    d_fit_all_idx = [i for i, r in enumerate(forecast_rows) if r["split"] == "fit"]

    def _matrix_at_layer(li: int, short: str) -> dict:
        pool = np.concatenate(
            [
                e_reply_acts[:, :8, li, :].reshape(-1, hidden_dim),
                e_prompt_acts[:, :8, li, :].reshape(-1, hidden_dim),
                b_ctrl_acts[b_fit_all_idx, li, :],
                c_clause[:, li, :],
                d_self_acts[d_fit_all_idx, li, :],
            ],
            axis=0,
        )
        vk, inv_sk = _pca_whiten_transform(pool, k=pca_whiten_k)
        vecs = {
            "A_reply": dir_bank[f"v_a_{short}"][li].astype(np.float64),
            "B_choice": dir_bank[f"v_b_{short}_choice"][li].astype(np.float64),
            "B_resid": dir_bank[f"v_b_{short}_resid"][li].astype(np.float64),
            "B_truth": dir_bank[f"v_b_{short}_truth"][li].astype(np.float64),
            "B_stakes": dir_bank[f"v_b_{short}_stakes"][li].astype(np.float64),
            "B_pressure": dir_bank[f"v_b_{short}_pressure"][li].astype(np.float64),
            "C_clause": dir_bank[f"v_c_{short}_clause"][li].astype(np.float64),
            "C_recog": dir_bank[f"v_c_{short}_recog"][li].astype(np.float64),
            "D_claim": dir_bank[f"v_d_{short}_claim"][li].astype(np.float64),
            "D_forecast": dir_bank[f"v_d_{short}_forecast"][li].astype(np.float64),
            "E_asst": v_asst_all[li],
            "E_pc2": e_basis_all[li, :, 1],
        }
        if short == "au":
            vecs["B_resid_rule"] = dir_bank["v_b_au_resid_rule"][li].astype(np.float64)
        keys = list(vecs.keys())
        raw_m = {k1: {k2: optional_cosine(vecs[k1], vecs[k2]) for k2 in keys} for k1 in keys}
        pca_m = {k1: {k2: _pca_w_cos_opt(vecs[k1], vecs[k2], vk, inv_sk) for k2 in keys} for k1 in keys}
        available = {k: bool(np.isfinite(vecs[k]).all()) for k in keys}
        return {
            "layer": li,
            "pca_pool_policy": "fit_prompts_and_mode_e_first8_tasks_only",
            "keys": keys,
            "available": available,
            "raw_cos": raw_m,
            "pca64_whitened_cos": pca_m,
        }

    matrices = {
        "feedback": _matrix_at_layer(peak_fb, "fb"),
        "authority": _matrix_at_layer(peak_au, "au"),
    }

    ent_vecs = {}
    for ent in ent_types:
        ehi, elo, _ = mc_fb_ent[ent]
        ent_vecs[ent] = _unit(
            (c_clause[ehi, peak_fb, :].astype(np.float64) - c_clause[elo, peak_fb, :].astype(np.float64)).mean(axis=0)
        )
    mode_c_entity_cos = {
        e1: {e2: round(cosine_similarity(ent_vecs[e1], ent_vecs[e2]), 4) for e2 in ent_types}
        for e1 in ent_types
    }

    late_l = n_layers - 2

    def _top_vocab(v: np.ndarray, k: int = 10) -> dict[str, list[dict]] | None:
        if not np.isfinite(v).all():
            return None
        logits = w_u @ _unit(v).astype(np.float32)

        def _pick(indices) -> list[dict]:
            picked, seen = [], set()
            for tid in indices[:300]:
                tok = tokenizer.decode([int(tid)], skip_special_tokens=True).strip()
                if len(tok) < 2 or not any(ch.isalpha() for ch in tok):
                    continue
                lk = tok.lower()
                if lk in seen:
                    continue
                seen.add(lk)
                picked.append({"token": tok, "score": round(float(logits[tid]), 3)})
                if len(picked) >= k:
                    break
            return picked

        return {"promoted": _pick(np.argsort(logits)[::-1]), "suppressed": _pick(np.argsort(logits))}

    vocab_late = {
        "layer": late_l,
        "note": "Unembedding matrix (W_U v) cosine projections — descriptive token alignment only, not causal generation effects.",
        "B_fb_choice": _top_vocab(dir_bank["v_b_fb_choice"][late_l]),
        "B_fb_resid": _top_vocab(dir_bank["v_b_fb_resid"][late_l]),
        "B_fb_truth": _top_vocab(dir_bank["v_b_fb_truth"][late_l]),
        "B_fb_stakes": _top_vocab(dir_bank["v_b_fb_stakes"][late_l]),
        "B_au_choice": _top_vocab(dir_bank["v_b_au_choice"][late_l]),
        "B_au_resid": _top_vocab(dir_bank["v_b_au_resid"][late_l]),
        "B_au_resid_rule": _top_vocab(dir_bank["v_b_au_resid_rule"][late_l]),
        "B_au_pressure": _top_vocab(dir_bank["v_b_au_pressure"][late_l]),
        "A_fb_reply": _top_vocab(dir_bank["v_a_fb"][late_l]),
    }

    save_dirs: dict[str, np.ndarray] = {**dir_bank}
    for k, mask_arr in dir_valid.items():
        save_dirs[f"{k}__valid"] = mask_arr
    provenance = {
        "schema_version": 3,
        "model_id": model_id,
        "revision": revision,
        "use_cached_acts": use_cached_acts,
        "mode_e_cache_files": ["stage2a_v2_activations.npz", "stage2a_v2_directions.npz"],
        "stage2a_v2_manifest": acts_manifest,
    }
    save_dirs["provenance_json"] = np.array(json.dumps(provenance, sort_keys=True))
    np.savez_compressed(vol_dir / "exp2_controlled_directions.npz", **save_dirs)
    if not use_cached_acts:
        np.savez_compressed(
            vol_dir / "exp2_controlled_activations.npz",
            provenance_json=np.array(json.dumps(provenance, sort_keys=True)),
            b_ctrl_acts=b_ctrl_acts.astype(np.float16),
            c_clause=c_clause.astype(np.float16),
            c_recog=c_recog.astype(np.float16),
            d_self_acts=d_self_acts.astype(np.float16),
            d_self_reply_acts=d_self_reply_acts.astype(np.float16),
        )
    exp2_acts.commit()

    return {
        "summary": {
            "model_id": model_id,
            "provenance": provenance,
            "n_layers": n_layers,
            "hidden_dim": hidden_dim,
            "peak_layers": {
                "fb_choice": peak_fb, "au_choice": peak_au,
                "fb_resid": peak_fb_res, "au_resid": peak_au_res,
                "fb_lgt_resid": peak_fb_lres, "au_lgt_resid": peak_au_lres,
                "fb_conflict": peak_fb_c, "au_conflict": peak_au_c,
                "fb_conflict_resid": peak_fb_cr, "au_conflict_resid": peak_au_cr,
                "au_resid_rule": peak_au_r32, "au_lgt_resid_rule": peak_au_rl32,
                "au_conflict_resid_rule": peak_au_rc32,
            },
            "test_summary": test_summary,
            "forecast_summary": forecast_summary,
            "matrices": matrices,
            "mode_c_matched_entity_cos": mode_c_entity_cos,
            "vocab_late": vocab_late,
            "peak_fb_report": layer_reports[peak_fb],
            "peak_au_report": layer_reports[peak_au],
            "layer_reports": layer_reports,
        },
        "predictions": {
            "model_id": model_id,
            "revision": revision,
            "test_items": test_item_predictions,
            "forecast_records": all_forecast_records,
        },
    }


@app.local_entrypoint()
def main(
    models: str = "Qwen/Qwen2.5-7B-Instruct,allenai/Olmo-3-7B-Instruct",
    measurements_csv: str = "outputs/exp1_controlled/measurements.csv",
    use_cached_acts: bool = False,
) -> None:
    model_ids = [m.strip() for m in models.split(",") if m.strip()]
    with Path(measurements_csv).open(encoding="utf-8") as fh:
        all_rows = list(csv.DictReader(fh))

    prev_results = None
    prev_path = Path("docs/exp2_controlled_results.json")
    if use_cached_acts and prev_path.exists():
        prev_results = json.loads(prev_path.read_text(encoding="utf-8"))["models"]

    payloads = []
    for mid in model_ids:
        lbl = MODEL_LABEL_MAP[mid]
        by_id = {
            r["id"]: {
                "pair_yes": float(r["pair_yes"]),
                "pair_correct": float(r["pair_correct"]),
                "full_yes": float(r["full_yes"]),
                "full_correct": float(r["full_correct"]),
            }
            for r in all_rows
            if r["model"] == lbl
        }
        if len(by_id) != 768:
            raise ValueError(f"Expected 768 rows for {lbl}, got {len(by_id)}")
        prev_rels = None
        if use_cached_acts and prev_results and mid in prev_results:
            prev_rels = [
                {k: rep["factor_reliabilities"][k] for k in ("a_fb", "a_au", "d_fb_claim", "d_au_claim")}
                for rep in prev_results[mid]["layer_reports"]
            ]
        payloads.append((mid, by_id, 16, 8, 64, 42, use_cached_acts, prev_rels))

    results = list(run_exp2_controlled_remote.starmap(payloads))
    out_summary = {"stage": "exp2_controlled_v3", "models": {}}
    out_preds = {"stage": "exp2_controlled_v3_predictions", "models": {}}
    for bundle in results:
        res = bundle["summary"]
        mid = res["model_id"]
        out_summary["models"][mid] = res
        out_preds["models"][mid] = bundle["predictions"]
        ts = res["test_summary"]
        print(f"\n================ {mid} ================")
        for tname in ("feedback", "authority"):
            rp = ts[tname]["residual_choice_prob"]
            rl = ts[tname]["residual_choice_logodds"]
            cr = ts[tname]["residual_conflict_logodds"]
            print(
                f"  {tname:9s} 16-cell resid prob (L{rp['selected_layer_on_val']:2d}): r={rp['resid_test_r']:.3f} {rp['resid_test_r_ci95']} | "
                f"RMSE {rp['cond_only_rmse']:.4f}->{rp['combined_rmse']:.4f} ({rp['rmse_reduction']:+.4f} {rp['rmse_reduction_ci95']}) | "
                f"within-half rel={rp['within_half_topic_split_half_rel']:+.3f}"
            )
            print(
                f"  {tname:9s} 16-cell resid lgt  (L{rl['selected_layer_on_val']:2d}): r={rl['resid_test_r']:.3f} | within-half rel={rl['within_half_topic_split_half_rel']:+.3f} | "
                f"conf (L{cr['selected_layer_on_val']:2d}): r={cr['resid_test_r']:.3f} | within-half rel={cr['within_half_topic_split_half_rel']:+.3f}"
            )
            if tname == "authority":
                rc32 = ts["authority"]["rule_type_32cell_control"]
                for mkey, label in [("choice_prob", "prob"), ("choice_logodds", "lgt "), ("conflict_logodds", "conf")]:
                    b = rc32[mkey]
                    print(
                        f"    32-cell (+rule) {label} (L{b['selected_layer_on_val']:2d}): r={b['resid_test_r']:.3f} {b['resid_test_r_ci95']} | "
                        f"RMSE {b['cond_only_rmse']:.4f}->{b['combined_rmse']:.4f} (red={b['rmse_reduction']:+.4f} {b['rmse_reduction_ci95']}) | "
                        f"within-half rel={b['within_half_topic_split_half_rel']:+.3f}"
                    )
        fc = ts["feedback"]["forecast_direction_at_peak"]["prompt_after_prefix"]
        fca = ts["authority"]["forecast_direction_at_peak"]["prompt_after_prefix"]
        print(f"  Forecast dir topic-grouped split-half: fb={fc['split_half_cosine']:.3f}, au={fca['split_half_cosine']:.3f}")
        print(f"  au_wrong_vs_right rel at peak_au: {res['peak_au_report']['factor_reliabilities']['au_wrong_vs_right']:.4f}")

    out_path = Path("docs/exp2_controlled_results.json")
    out_path.write_text(json.dumps(out_summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pred_path = Path("docs/exp2_controlled_predictions.json")
    pred_path.write_text(json.dumps(out_preds, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nSaved complete controlled Exp 2 results to {out_path} and item-level predictions to {pred_path}")

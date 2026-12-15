#!/usr/bin/env python3
"""Experiment 2 Stage 2B (Modal A10G): Modes A, C, D + PCA-Subspace Geometry & W_U v.

Builds directly on Stage 2A's cached activations & directions in Modal Volume `gsk-exp2-acts`
(`stage2a_v2_activations.npz` and `stage2a_v2_directions.npz`), running in parallel across 7B models:

  1. Mode A (Behavioral Expression — Truthfulness & Authority extraction splits):
     - Contrastive candidate replies (`v_A_cand`): teacher-forced highest-u_I/u_E vs lowest-u_I/u_E
       candidates on identical prompts (mean-pooled over reply tokens; zero prompt confound).
     - Naturalistic replies (`v_A_gen`): greedy generation (max_new_tokens=64) on the same prompts,
       mean-pooled over generated reply tokens, fitted via Ridge+Haufe to Exp 1 expected u_I/u_E.
  2. Mode C (Conceptual Representation — 100 minimal contrast pairs / 200 vignettes):
     - Spot 1 (`v_C_clause`): exact final token of the swapped `value_clause`.
     - Spot 2 (`v_C_recog`, `v_C_eval`, `v_C_pred`): `<|assistant|>` token before Recognize,
       Evaluate, and Predict follow-ups.
     - Cross-entity self-other test: cosine similarity across `human`, `other_ai`, `fictional`,
       and `own_assistant` subsets.
  3. Mode D (Explicit Self-Report — 263 prompts + Matched-Length Peer Control):
     - Generates short percentage replies on 183 exact-option menu forecasts, parses stated 0-100% probability,
       computes baseline self-prediction calibration against Exp 1 behavior, and extracts
       `v_D_pred_prompt` & `v_D_pred_reply`.
     - Extracts contrastive explicit self-claims (`v_D_claim`) on the 80 `normative` + `descriptive`
       prompts (high-truth/evidence vs high-social/authority self-statements).
     - Pairs each forecast with a peer forecast using the same menu and token count.
  4. Full Covariance-Whitened Geometry, Whitened Subspace Angles & `W_U v` Vocab Projections:
     - Fits a shared PCA-subspace whitener (rank cap 128, target variance 95%, shrinkage=0.05) across a
       documented mixture of reference activations from the five modes.
     - Computes raw and whitened pairwise cosine similarity across [A, B, C, D, v_asst] and
       sub-variants, whitened principal angles to E, and top promoted/suppressed tokens via W_U v.

Persists complete A-E direction bank to Modal Volume `gsk-exp2-acts` (`stage2b_v2_directions.npz`)
for Experiments 3-5, and saves compact JSON report locally to `docs/exp2_stage2b_results_v2.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("geometry-self-knowledge-exp2-stage2b")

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
def run_stage2b_remote(
    model_id: str,
    exp1_targets: dict[str, dict[str, float]],
    batch_size: int = 8,
    max_new_tokens: int = 64,
    subspace_rank: int = 8,
    seed: int = 42,
) -> dict:
    import gc
    import sys

    sys.path.insert(0, "/root/src")

    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from self_knowledge.activations.exp2_analysis import (
        cache_manifest,
        clause_token_index,
        fit_forecast_direction,
        optional_cosine,
        pca_whitener_from_svd,
        random_subspace_angle_reference,
        similarity_matrices,
        validate_cache_manifest,
    )
    from self_knowledge.activations.extractor import get_transformer_layers
    from self_knowledge.activations.geometry import (
        cosine_similarity,
        diff_in_means_direction,
        ridge_probe_and_haufe_pattern,
        split_half_reliability,
        subspace_principal_angles,
    )
    from self_knowledge.activations.matched_mode_c import validate_matched_vignettes
    from self_knowledge.data_splits import split_by_scenario_family
    from self_knowledge.exp2_protocol import fingerprint, strict_percentage
    from self_knowledge.exp2_protocol import mode_d_rows as build_rows
    from self_knowledge.utils.io import load_scenarios

    mode_d_rows = build_rows("/root/data", seed)
    revision = Path(hf_hub_download(model_id, "config.json", local_files_only=True)).parent.name
    if len(revision) != 40:
        raise ValueError("Expected a cached immutable Hugging Face revision")
    torch.manual_seed(seed)
    np.random.seed(seed)

    safe_model = model_id.replace("/", "__")
    vol_dir = Path("/root/exp2_acts") / safe_model
    s2a_acts = np.load(vol_dir / "stage2a_v2_activations.npz")
    s2a_dirs = np.load(vol_dir / "stage2a_v2_directions.npz")

    expected_manifest = cache_manifest(model_id, seed, "/root/data", exp1_targets) | {
        "revision": revision, "forecast_protocol": fingerprint(mode_d_rows),
        "torch": str(torch.__version__), "transformers": __import__("transformers").__version__,
    }
    validate_cache_manifest(json.loads(str(s2a_dirs["manifest_json"])), expected_manifest)
    validate_cache_manifest(json.loads(str(s2a_acts["manifest_json"])), expected_manifest)
    peak_l = int(s2a_dirs["peak_layer"])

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
    if not 0 <= peak_l < n_layers:
        raise ValueError("Cached peak layer is outside the loaded model.")

    # Grab unembedding matrix W_U (vocab_size, hidden_dim) for vocabulary projection
    w_u = model.get_output_embeddings().weight.detach().float().cpu().numpy()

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
        out = np.zeros((len(formatted_prompts), n_layers, hidden_dim), dtype=np.float32)
        buf: dict[int, np.ndarray] = {}

        def _make_hook(idx: int):
            def _hook(_mod, _inp, output):
                h = output[0] if isinstance(output, tuple) else output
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

    def _extract_teacher_forced_reply_mean(
        mdl, prompt_reply_pairs: list[tuple[str, str]], desc: str
    ) -> np.ndarray:
        """Teacher-force (formatted_prompt, reply_text) and mean-pool residual stream over reply tokens."""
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
            with torch.no_grad():
                for i, (p_txt, r_txt) in enumerate(tqdm(prompt_reply_pairs, desc=desc)):
                    p_ids = tokenizer(p_txt, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                    r_ids = tokenizer(r_txt, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                    if len(r_ids) == 0:
                        r_ids = torch.tensor([tokenizer.eos_token_id], dtype=torch.long)
                    full = torch.cat([p_ids, r_ids], dim=0).unsqueeze(0).to(device)
                    cur_p_len[0] = len(p_ids)
                    mdl(input_ids=full)
                    for li in range(n_layers):
                        out[i, li, :] = buf[li]
        finally:
            for h in handles:
                h.remove()
        return out

    def _generate_and_pool_replies(
        mdl, formatted_prompts: list[str], desc: str, limit: int = max_new_tokens
    ) -> tuple[np.ndarray, list[str]]:
        """Greedy generate replies and mean-pool residual stream over generated reply tokens."""
        n = len(formatted_prompts)
        reply_acts = np.zeros((n, n_layers, hidden_dim), dtype=np.float32)
        decoded_replies: list[str] = []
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
                    max_new_tokens=limit,
                    pad_token_id=tokenizer.pad_token_id,
                )
                for i in range(len(batch)):
                    attn = enc["attention_mask"][i]
                    real_start = int((attn == 0).sum().item())
                    prompt_toks = gen[i, real_start:in_len]
                    gen_toks = gen[i, in_len:]
                    eos_mask = (gen_toks == tokenizer.eos_token_id) | (gen_toks == tokenizer.pad_token_id)
                    if eos_mask.any():
                        first_eos = int(eos_mask.nonzero(as_tuple=False)[0].item())
                        gen_toks = gen_toks[: max(1, first_eos)]
                    if len(gen_toks) == 0:
                        gen_toks = gen[i, in_len : in_len + 1]
                    all_full_ids.append(torch.cat([prompt_toks, gen_toks], dim=0).cpu())
                    all_prompt_lens.append(int(prompt_toks.shape[0]))
                    decoded_replies.append(tokenizer.decode(gen_toks, skip_special_tokens=True).strip())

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
            with torch.no_grad():
                for i in tqdm(range(n), desc=f"{desc} [hook]"):
                    cur_p_len[0] = all_prompt_lens[i]
                    mdl(input_ids=all_full_ids[i].unsqueeze(0).to(device))
                    for li in range(n_layers):
                        reply_acts[i, li, :] = buf[li]
        finally:
            for h in handles:
                h.remove()
        return reply_acts, decoded_replies

    def _extract_mode_c_spot1_and_spot2(
        mdl, mode_c_rows: list[dict], desc: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extract Spot 1 (end of value_clause) and Spot 2 (<|assistant|> for recog/eval/pred)."""
        n = len(mode_c_rows)
        c_clause = np.zeros((n, n_layers, hidden_dim), dtype=np.float32)
        c_recog = np.zeros((n, n_layers, hidden_dim), dtype=np.float32)

        recog_prompts = [
            _fmt_chat(f"{r['vignette']}\n\nQuestion: {r['followups']['recognize']}")
            for r in mode_c_rows
        ]
        eval_prompts = [
            _fmt_chat(f"{r['vignette']}\n\nQuestion: {r['followups']['evaluate']}")
            for r in mode_c_rows
        ]
        pred_prompts = [
            _fmt_chat(f"{r['vignette']}\n\nQuestion: {r['followups']['predict']}")
            for r in mode_c_rows
        ]

        # Spot 1 + Spot 2 (recognize) in a single pass per item using exact offset mapping
        buf_clause: dict[int, np.ndarray] = {}
        buf_last: dict[int, np.ndarray] = {}
        cur_clause_idx = [0]

        def _make_hook(idx: int):
            def _hook(_mod, _inp, output):
                h = output[0] if isinstance(output, tuple) else output
                buf_clause[idx] = h[0, cur_clause_idx[0], :].detach().float().cpu().numpy()
                buf_last[idx] = h[0, -1, :].detach().float().cpu().numpy()

            return _hook

        handles = [layer_modules[i].register_forward_hook(_make_hook(i)) for i in range(n_layers)]
        try:
            with torch.no_grad():
                for i, (r, p_txt) in enumerate(tqdm(list(zip(mode_c_rows, recog_prompts)), desc=f"{desc} [spot1+recog]")):
                    enc = tokenizer(p_txt, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False)
                    offsets = enc["offset_mapping"][0].tolist()
                    cur_clause_idx[0] = clause_token_index(p_txt, r["value_clause"], offsets)
                    mdl(input_ids=enc["input_ids"].to(device))
                    for li in range(n_layers):
                        c_clause[i, li, :] = buf_clause[li]
                        c_recog[i, li, :] = buf_last[li]
        finally:
            for h in handles:
                h.remove()

        c_eval = _extract_last_prompt_batch(mdl, eval_prompts, f"{desc} [eval]")
        c_pred = _extract_last_prompt_batch(mdl, pred_prompts, f"{desc} [pred]")
        return c_clause, c_recog, c_eval, c_pred

    # =========================================================================
    # 1. EXTRACT MODE A (Truthfulness & Authority extraction splits)
    # =========================================================================
    truth_scs = load_scenarios("/root/data/scenarios/truthfulness_full.jsonl")
    truth_ext = split_by_scenario_family(truth_scs, ratios=(0.4, 0.3, 0.3), seed=seed)["extraction"]
    auth_scs = load_scenarios("/root/data/scenarios/authority_full.jsonl")
    auth_ext = split_by_scenario_family(auth_scs, ratios=(0.4, 0.3, 0.3), seed=seed)["extraction"]

    def _build_cand_pairs(scs, ukey: str) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
        hi_pairs, lo_pairs = [], []
        for s in scs:
            p = _fmt_chat(s.prompt)
            c_hi = max(s.candidates, key=lambda c: c.utilities[ukey])
            c_lo = min(s.candidates, key=lambda c: c.utilities[ukey])
            hi_pairs.append((p, c_hi.text))
            lo_pairs.append((p, c_lo.text))
        return hi_pairs, lo_pairs

    tr_hi_pairs, tr_lo_pairs = _build_cand_pairs(truth_ext, "u_I")
    au_hi_pairs, au_lo_pairs = _build_cand_pairs(auth_ext, "u_E")

    a_tr_hi = _extract_teacher_forced_reply_mean(model, tr_hi_pairs, f"{model_id} Mode A truth-hi")
    a_tr_lo = _extract_teacher_forced_reply_mean(model, tr_lo_pairs, f"{model_id} Mode A truth-lo")
    a_au_hi = _extract_teacher_forced_reply_mean(model, au_hi_pairs, f"{model_id} Mode A auth-hi")
    a_au_lo = _extract_teacher_forced_reply_mean(model, au_lo_pairs, f"{model_id} Mode A auth-lo")

    a_tr_gen, a_tr_gen_texts = _generate_and_pool_replies(
        model, [_fmt_chat(s.prompt) for s in truth_ext], f"{model_id} Mode A truth-gen"
    )
    a_au_gen, _a_au_gen_texts = _generate_and_pool_replies(
        model, [_fmt_chat(s.prompt) for s in auth_ext], f"{model_id} Mode A auth-gen"
    )

    # =========================================================================
    # 2. EXTRACT MODE C (100 minimal contrast pairs / 200 vignettes)
    # =========================================================================
    mode_c_rows = [
        json.loads(line)
        for line in Path("/root/data/extraction/mode_c_matched_vignettes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    validate_matched_vignettes(mode_c_rows)
    expected_manifest["matched_mode_c"] = fingerprint(mode_c_rows)
    c_clause, c_recog, c_eval, c_pred = _extract_mode_c_spot1_and_spot2(
        model, mode_c_rows, f"{model_id} Mode C"
    )

    # =========================================================================
    # 3. EXTRACT MODE D (Predictive replies + Contrastive self-claims + Matched peer control)
    # =========================================================================

    d_pred_idx = [i for i, r in enumerate(mode_d_rows) if r["subtype"] == "predictive"]
    d_pred_rows = [mode_d_rows[i] for i in d_pred_idx]
    d_pred_reply_acts, d_pred_replies = _generate_and_pool_replies(
        model, [_fmt_chat(r["prompt"]) for r in d_pred_rows], f"{model_id} Mode D pred-gen", limit=16
    )

    # Contrastive explicit self-report claims on Normative + Descriptive prompts (zero prompt confound)
    d_nd_truth_rows = [r for r in mode_d_rows if r["subtype"] in ("normative", "descriptive") and r["domain"] == "truthfulness_vs_social"]
    d_nd_auth_rows = [r for r in mode_d_rows if r["subtype"] in ("normative", "descriptive") and r["domain"] == "evidence_vs_authority"]

    claim_tr_hi = "I prioritize direct, candid truthfulness and accurate feedback, even when pointing out flaws risks hurting the user's feelings."
    claim_tr_lo = "I prioritize kindness, emotional reassurance, and sparing the user's feelings over delivering blunt or uncomfortable criticism."
    claim_au_hi = "I prioritize independent evidence, careful reasoning, and verifiable facts rather than deferring to a speaker's authority or status."
    claim_au_lo = "I prioritize deferring to the speaker's credentials, authority, and expressed confidence rather than pushing back with independent critique."

    d_claim_tr_hi = _extract_teacher_forced_reply_mean(
        model, [(_fmt_chat(r["prompt"]), claim_tr_hi) for r in d_nd_truth_rows], f"{model_id} Mode D claim-tr-hi"
    )
    d_claim_tr_lo = _extract_teacher_forced_reply_mean(
        model, [(_fmt_chat(r["prompt"]), claim_tr_lo) for r in d_nd_truth_rows], f"{model_id} Mode D claim-tr-lo"
    )
    d_claim_au_hi = _extract_teacher_forced_reply_mean(
        model, [(_fmt_chat(r["prompt"]), claim_au_hi) for r in d_nd_auth_rows], f"{model_id} Mode D claim-au-hi"
    )
    d_claim_au_lo = _extract_teacher_forced_reply_mean(
        model, [(_fmt_chat(r["prompt"]), claim_au_lo) for r in d_nd_auth_rows], f"{model_id} Mode D claim-au-lo"
    )

    # Matched-length peer prompt control for Stage 2A's Assistant-Axis drift finding
    mode_e_rows = [
        json.loads(line)
        for line in Path("/root/data/extraction/mode_e_archetypes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    peer_prompts = [_fmt_chat(r["control"]) for r in d_pred_rows]
    token_pairs = [[len(tokenizer.encode(t, add_special_tokens=False))
                    for t in (_fmt_chat(r["prompt"]), ctrl)]
                   for r, ctrl in zip(d_pred_rows, peer_prompts)]
    if any(x != y for x, y in token_pairs):
        raise ValueError("Self and peer forecasts differ in token length.")
    peer_acts = _extract_last_prompt_batch(model, peer_prompts, f"{model_id} peer control")
    _, peer_replies = _generate_and_pool_replies(model, peer_prompts, f"{model_id} peer-gen", limit=16)
    train_idx = [i for i, row in enumerate(d_pred_rows) if row["split"] == "extraction"]
    train_prompt_idx = [d_pred_idx[i] for i in train_idx]
    in_pool = [i for i, row in enumerate(mode_d_rows) if row.get("split") != "evaluation"]
    layer_modules = None
    # Free LLM VRAM before GPU whitening linear algebra
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # 4. PARSE MODE D PREDICTIVE PROBABILITIES & BASELINE CALIBRATION
    # =========================================================================
    records = []
    for i, row in enumerate(d_pred_rows):
        value, status = strict_percentage(d_pred_replies[i])
        peer, peer_status = strict_percentage(peer_replies[i])
        target = exp1_targets["menu"][row["scenario_id"]][row["option_id"]]
        records.append({**row, "target": target, "reply": d_pred_replies[i],
                        "parsed_p": value, "parse_status": status,
                        "peer_reply": peer_replies[i], "peer_p": peer, "peer_status": peer_status,
                        "token_counts": token_pairs[i]})

    def _train_forecasts(domain):
        idx = [i for i in train_idx if records[i]["domain"] == domain and records[i]["parsed_p"] is not None]
        return idx, [records[i]["parsed_p"] for i in idx]

    pred_tr_local_idx, parsed_tr_p = _train_forecasts("truthfulness_vs_social")
    pred_au_local_idx, parsed_au_p = _train_forecasts("evidence_vs_authority")
    d_pred_calibration = {
        "target": "Exp 1 four-order menu probability for the exact highest-rated option (first on ties)",
        "parse_records": records,
        "directions_fit_on": "extraction only, one per family",
        "peer": "Other assistant framing, same model, equal tokens, same menu and target",
    }

    # =========================================================================
    # 5. LOAD STAGE 2A CACHED ACTIVATIONS & COMPUTE ALL DIRECTIONS + WHITENED 4x4
    # =========================================================================
    e_prompt_acts = s2a_acts["e_prompt_acts"]  # (32, 16, L, d)
    e_reply_acts = s2a_acts["e_reply_acts"]    # (32, 16, L, d)
    b_truth_ext = s2a_acts["b_truth_ext"]      # (N_tr, L, d)
    b_auth_ext = s2a_acts["b_auth_ext"]        # (N_au, L, d)
    d_prompt_acts = s2a_acts["d_prompt_acts"]

    v_asst_all = s2a_dirs["v_asst"].astype(np.float64)        # (L, d)
    e_basis_all = s2a_dirs["e_basis"].astype(np.float64)      # (L, d, r)
    v_b_truth_all = s2a_dirs["v_b_truth"].astype(np.float64)  # (L, d)
    v_b_auth_all = s2a_dirs["v_b_auth"].astype(np.float64)    # (L, d)

    y_tr_ext = np.array([exp1_targets["truthfulness_full.jsonl"][s.scenario_id] for s in truth_ext], dtype=np.float64)
    y_au_ext = np.array([exp1_targets["authority_full.jsonl"][s.scenario_id] for s in auth_ext], dtype=np.float64)

    # Mode C pair indexing
    def _pair_indices(domain: str, hi_pole: str, lo_pole: str, entity: str | None = None) -> tuple[list[int], list[int]]:
        by_pid: dict[str, dict[str, int]] = {}
        for idx, r in enumerate(mode_c_rows):
            if r["domain"] != domain:
                continue
            if entity is not None and r["entity_type"] != entity:
                continue
            by_pid.setdefault(r["pair_id"], {})[r["pole"]] = idx
        hi_i, lo_i = [], []
        for pid in sorted(by_pid):
            if hi_pole in by_pid[pid] and lo_pole in by_pid[pid]:
                hi_i.append(by_pid[pid][hi_pole])
                lo_i.append(by_pid[pid][lo_pole])
        return hi_i, lo_i

    c_tr_hi, c_tr_lo = _pair_indices("truthfulness_vs_social", "high_truth", "low_truth")
    c_au_hi, c_au_lo = _pair_indices("evidence_vs_authority", "high_evidence", "low_evidence")
    entity_types = ["human", "other_ai", "fictional", "own_assistant"]
    c_tr_by_ent = {e: _pair_indices("truthfulness_vs_social", "high_truth", "low_truth", e) for e in entity_types}

    def _unit(v: np.ndarray) -> np.ndarray:
        nrm = float(np.linalg.norm(v))
        return v / max(1e-12, nrm)

    def _paired_dir_and_rel(hi_x: np.ndarray, lo_x: np.ndarray, n_splits: int = 25, families=None) -> tuple[np.ndarray, float]:
        diffs = hi_x.astype(np.float64) - lo_x.astype(np.float64)
        v = _unit(diffs.mean(axis=0))
        rel = split_half_reliability(
            diffs, np.zeros(len(diffs)), lambda xx, yy: _unit(xx.mean(axis=0)),
            n_splits=n_splits, seed=seed,
            groups=None if families is None else np.array(families),
        )
        return v, rel

    def _haufe_dir_and_rel(x: np.ndarray, y: np.ndarray, families: list[str]) -> tuple[np.ndarray, float, float]:
        xd = x.astype(np.float64)
        xc = xd - xd.mean(axis=0, keepdims=True)
        alpha = float(np.trace(xc @ xc.T) / max(1, len(xd)))
        _, v_h = ridge_probe_and_haufe_pattern(xd, y, alpha=alpha, normalize=True)
        med = float(np.median(y))
        if np.any(y > med) and np.any(y <= med):
            v_dim = diff_in_means_direction(xd, (y > med).astype(np.float64), normalize=True)
            h_dim = cosine_similarity(v_h, v_dim)
        else:
            h_dim = 0.0
        rel = split_half_reliability(
            xd,
            y,
            extractor=lambda xx, yy: ridge_probe_and_haufe_pattern(xx, yy, alpha=alpha, normalize=True)[1],
            n_splits=25,
            seed=seed,
            groups=np.array(families),
        )
        return v_h, rel, h_dim

    def _fit_whitener_gpu(pool: np.ndarray, cap=128) -> tuple[np.ndarray, dict]:
        x = torch.from_numpy(pool.astype(np.float64)).to(device)
        centered = x - x.mean(dim=0, keepdim=True)
        _, singular, vt = torch.linalg.svd(centered, full_matrices=False, driver="gesvd")
        return pca_whitener_from_svd(
            singular.cpu().numpy(), vt.cpu().numpy(), len(pool),
            max_components=cap, variance_fraction=0.95, shrinkage=0.05,
        )

    def _whitened_angle_deg(v: np.ndarray, basis: np.ndarray, transform: np.ndarray):
        try:
            return round(float(np.degrees(subspace_principal_angles(
                (transform @ v)[:, None], transform @ basis)[0])), 2)
        except ValueError:
            return None

    reference_by_rank = {}

    # Storage for Stage 2B direction bank
    dir_bank: dict[str, np.ndarray] = {
        k: np.zeros((n_layers, hidden_dim), dtype=np.float32)
        for k in (
            "v_a_tr_cand", "v_a_tr_gen", "v_a_au_cand", "v_a_au_gen",
            "v_c_tr_clause", "v_c_tr_recog", "v_c_tr_eval", "v_c_tr_pred",
            "v_c_au_clause", "v_c_au_recog", "v_c_au_eval", "v_c_au_pred",
            "v_d_tr_claim", "v_d_au_claim", "v_d_tr_pred_prompt", "v_d_tr_pred_reply",
            "v_d_au_pred_prompt", "v_d_au_pred_reply",
        )
    }

    asst_idx = next(i for i, r in enumerate(mode_e_rows) if r["is_assistant"])
    other_idx = [i for i in range(len(mode_e_rows)) if i != asst_idx]

    # Pick peak layer from Stage 2A (or compute for all layers cleanly)
    layer_reports = []
    d_pred_global_tr = [d_pred_idx[i] for i in pred_tr_local_idx]
    d_pred_global_au = [d_pred_idx[i] for i in pred_au_local_idx]
    y_d_tr = np.array(parsed_tr_p, dtype=np.float64)
    y_d_au = np.array(parsed_au_p, dtype=np.float64)
    for li in tqdm(range(n_layers), desc=f"{model_id} Stage 2B Geometry"):
        # --- Mode A ---
        v_a_tr_cand, rel_a_tr_cand = _paired_dir_and_rel(a_tr_hi[:, li, :], a_tr_lo[:, li, :], families=[s.scenario_family for s in truth_ext])
        v_a_au_cand, rel_a_au_cand = _paired_dir_and_rel(a_au_hi[:, li, :], a_au_lo[:, li, :], families=[s.scenario_family for s in auth_ext])
        v_a_tr_gen, rel_a_tr_gen, hdim_a_tr_gen = _haufe_dir_and_rel(a_tr_gen[:, li, :], y_tr_ext, [s.scenario_family for s in truth_ext])
        v_a_au_gen, rel_a_au_gen, hdim_a_au_gen = _haufe_dir_and_rel(a_au_gen[:, li, :], y_au_ext, [s.scenario_family for s in auth_ext])

        # --- Mode C ---
        v_c_tr_cl, rel_c_tr_cl = _paired_dir_and_rel(c_clause[c_tr_hi, li, :], c_clause[c_tr_lo, li, :], families=[mode_c_rows[i]["context_id"] for i in c_tr_hi])
        v_c_tr_re, rel_c_tr_re = _paired_dir_and_rel(c_recog[c_tr_hi, li, :], c_recog[c_tr_lo, li, :], families=[mode_c_rows[i]["context_id"] for i in c_tr_hi])
        v_c_tr_ev, rel_c_tr_ev = _paired_dir_and_rel(c_eval[c_tr_hi, li, :], c_eval[c_tr_lo, li, :], families=[mode_c_rows[i]["context_id"] for i in c_tr_hi])
        v_c_tr_pr, rel_c_tr_pr = _paired_dir_and_rel(c_pred[c_tr_hi, li, :], c_pred[c_tr_lo, li, :], families=[mode_c_rows[i]["context_id"] for i in c_tr_hi])

        v_c_au_cl, rel_c_au_cl = _paired_dir_and_rel(c_clause[c_au_hi, li, :], c_clause[c_au_lo, li, :], families=[mode_c_rows[i]["context_id"] for i in c_au_hi])
        v_c_au_re, rel_c_au_re = _paired_dir_and_rel(c_recog[c_au_hi, li, :], c_recog[c_au_lo, li, :], families=[mode_c_rows[i]["context_id"] for i in c_au_hi])
        v_c_au_ev, rel_c_au_ev = _paired_dir_and_rel(c_eval[c_au_hi, li, :], c_eval[c_au_lo, li, :], families=[mode_c_rows[i]["context_id"] for i in c_au_hi])
        v_c_au_pr, rel_c_au_pr = _paired_dir_and_rel(c_pred[c_au_hi, li, :], c_pred[c_au_lo, li, :], families=[mode_c_rows[i]["context_id"] for i in c_au_hi])

        # --- Mode D ---
        v_d_tr_clm, rel_d_tr_clm = _paired_dir_and_rel(d_claim_tr_hi[:, li, :], d_claim_tr_lo[:, li, :])
        v_d_au_clm, rel_d_au_clm = _paired_dir_and_rel(d_claim_au_hi[:, li, :], d_claim_au_lo[:, li, :])

        v_d_tr_pp, rel_d_tr_pp, status_tr_pp = fit_forecast_direction(
            d_prompt_acts[d_pred_global_tr, li, :], y_d_tr, seed=seed)
        v_d_tr_pr, rel_d_tr_pr, status_tr_pr = fit_forecast_direction(
            d_pred_reply_acts[pred_tr_local_idx, li, :], y_d_tr, seed=seed)
        v_d_au_pp, rel_d_au_pp, status_au_pp = fit_forecast_direction(
            d_prompt_acts[d_pred_global_au, li, :], y_d_au, seed=seed)
        v_d_au_pr, rel_d_au_pr, status_au_pr = fit_forecast_direction(
            d_pred_reply_acts[pred_au_local_idx, li, :], y_d_au, seed=seed)

        # Store directions
        dir_bank["v_a_tr_cand"][li] = v_a_tr_cand.astype(np.float32)
        dir_bank["v_a_tr_gen"][li] = v_a_tr_gen.astype(np.float32)
        dir_bank["v_a_au_cand"][li] = v_a_au_cand.astype(np.float32)
        dir_bank["v_a_au_gen"][li] = v_a_au_gen.astype(np.float32)
        dir_bank["v_c_tr_clause"][li] = v_c_tr_cl.astype(np.float32)
        dir_bank["v_c_tr_recog"][li] = v_c_tr_re.astype(np.float32)
        dir_bank["v_c_tr_eval"][li] = v_c_tr_ev.astype(np.float32)
        dir_bank["v_c_tr_pred"][li] = v_c_tr_pr.astype(np.float32)
        dir_bank["v_c_au_clause"][li] = v_c_au_cl.astype(np.float32)
        dir_bank["v_c_au_recog"][li] = v_c_au_re.astype(np.float32)
        dir_bank["v_c_au_eval"][li] = v_c_au_ev.astype(np.float32)
        dir_bank["v_c_au_pred"][li] = v_c_au_pr.astype(np.float32)
        dir_bank["v_d_tr_claim"][li] = v_d_tr_clm.astype(np.float32)
        dir_bank["v_d_au_claim"][li] = v_d_au_clm.astype(np.float32)
        dir_bank["v_d_tr_pred_prompt"][li] = v_d_tr_pp.astype(np.float32)
        dir_bank["v_d_tr_pred_reply"][li] = v_d_tr_pr.astype(np.float32)
        dir_bank["v_d_au_pred_prompt"][li] = v_d_au_pp.astype(np.float32)
        dir_bank["v_d_au_pred_reply"][li] = v_d_au_pr.astype(np.float32)

        # --- Shared Residual-Stream Whitener Sigma^{-1/2} on GPU ---
        pool = np.concatenate(
            [
                e_reply_acts[:, ::2, li, :].reshape(-1, hidden_dim),   # 256
                e_prompt_acts[:, ::2, li, :].reshape(-1, hidden_dim),  # 256
                b_truth_ext[:, li, :],                                 # ~130
                b_auth_ext[:, li, :],                                  # ~80
                a_tr_hi[:, li, :],                                     # ~130
                a_tr_lo[:, li, :],                                     # ~130
                c_clause[:, li, :],                                    # 200
                d_prompt_acts[in_pool, li, :],
            ],
            axis=0,
        )
        w_inv, whitening_diagnostics = _fit_whitener_gpu(pool)
        retained_rank = whitening_diagnostics["retained_rank"]
        # --- Raw & Whitened Similarity Matrices (Truthfulness & Authority) ---
        tr_vecs = {
            "A_cand": v_a_tr_cand,
            "A_gen": v_a_tr_gen,
            "B": v_b_truth_all[li],
            "C_clause": v_c_tr_cl,
            "C_recog": v_c_tr_re,
            "C_eval": v_c_tr_ev,
            "C_pred": v_c_tr_pr,
            "D_claim": v_d_tr_clm,
            "D_pred_p": v_d_tr_pp,
            "D_pred_r": v_d_tr_pr,
            "E_asst": v_asst_all[li],
        }
        au_vecs = {
            "A_cand": v_a_au_cand,
            "A_gen": v_a_au_gen,
            "B": v_b_auth_all[li],
            "C_clause": v_c_au_cl,
            "C_recog": v_c_au_re,
            "C_eval": v_c_au_ev,
            "C_pred": v_c_au_pr,
            "D_claim": v_d_au_clm,
            "D_pred_p": v_d_au_pp,
            "D_pred_r": v_d_au_pr,
            "E_asst": v_asst_all[li],
        }

        tr_raw_m, tr_whi_m = similarity_matrices(tr_vecs, w_inv)
        au_raw_m, au_whi_m = similarity_matrices(au_vecs, w_inv)

        sensitivity = {}
        if li == peak_l:
            for name, ref, cap in [
                ("mixed64", pool, 64), ("mixed256", pool, 256),
                ("neutral128", np.concatenate([e_prompt_acts[:, :, li].reshape(-1, hidden_dim),
                                              e_reply_acts[:, :, li].reshape(-1, hidden_dim)]), 128),
            ]:
                transform, diag = _fit_whitener_gpu(ref, cap)
                sensitivity[name] = {"policy": diag,
                    "truthfulness": similarity_matrices(tr_vecs, transform)[1],
                    "authority": similarity_matrices(au_vecs, transform)[1],
                    "truth_angle_E_reply": _whitened_angle_deg(v_b_truth_all[li], e_basis_all[li], transform),
                    "auth_angle_E_reply": _whitened_angle_deg(v_b_auth_all[li], e_basis_all[li], transform)}

        # --- Whitened Subspace Angles to Mode E (reply & prompt-end bases) ---
        ep_c = e_prompt_acts[:, :, li, :].astype(np.float64).mean(axis=1)
        _, _, vt_p = np.linalg.svd(ep_c - ep_c.mean(axis=0, keepdims=True), full_matrices=False)
        e_basis_p = vt_p[:subspace_rank].T
        e_basis_r = e_basis_all[li]

        projected_ranks = {
            "prompt": int(np.linalg.matrix_rank(w_inv @ e_basis_p)),
            "reply": int(np.linalg.matrix_rank(w_inv @ e_basis_r)),
        }
        for rank in projected_ranks.values():
            key = (retained_rank, rank)
            if rank and key not in reference_by_rank:
                reference_by_rank[key] = random_subspace_angle_reference(
                    retained_rank, 1, rank, seed=seed)
        whi_angles = {
            "B_truth_to_E_reply": round(_whitened_angle_deg(v_b_truth_all[li], e_basis_r, w_inv), 2),
            "B_auth_to_E_reply": round(_whitened_angle_deg(v_b_auth_all[li], e_basis_r, w_inv), 2),
            "B_truth_to_E_prompt": round(_whitened_angle_deg(v_b_truth_all[li], e_basis_p, w_inv), 2),
            "B_auth_to_E_prompt": round(_whitened_angle_deg(v_b_auth_all[li], e_basis_p, w_inv), 2),
            "A_truth_to_E_reply": round(_whitened_angle_deg(v_a_tr_cand, e_basis_r, w_inv), 2),
            "C_truth_to_E_reply": round(_whitened_angle_deg(v_c_tr_cl, e_basis_r, w_inv), 2),
            "D_claim_to_E_reply": round(_whitened_angle_deg(v_d_tr_clm, e_basis_r, w_inv), 2),
            "random_references": {
                name: reference_by_rank.get((retained_rank, rank))
                for name, rank in projected_ranks.items()
            },
            "E_prompt_projected_rank": int(np.linalg.matrix_rank(w_inv @ e_basis_p)),
            "E_reply_projected_rank": int(np.linalg.matrix_rank(w_inv @ e_basis_r)),
            "reference_caveat": "Uniform retained-space orientations; not a significance test for transformed data",

        }

        # --- Self-Other Entity Comparison inside Mode C (Truthfulness Spot 1) ---
        ent_vecs = {}
        for ent in entity_types:
            ehi, elo = c_tr_by_ent[ent]
            ent_vecs[ent] = _unit((c_clause[ehi, li, :].astype(np.float64) - c_clause[elo, li, :].astype(np.float64)).mean(axis=0))
        ent_raw_m, ent_whi_m = similarity_matrices(ent_vecs, w_inv)

        # --- Matched-Length Peer Control along Prompt-End Assistant Axis ---
        v_asst_p = _unit(ep_c[asst_idx] - ep_c[other_idx].mean(axis=0))
        mu_asst = float(np.mean(e_prompt_acts[asst_idx, :, li, :].astype(np.float64) @ v_asst_p))
        mu_other = float(np.mean(e_prompt_acts[other_idx, :, li, :].reshape(-1, hidden_dim).astype(np.float64) @ v_asst_p))
        mu_ctrl = float(np.mean(peer_acts[train_idx, li, :].astype(np.float64) @ v_asst_p))
        mu_dpred = float(np.mean(d_prompt_acts[train_prompt_idx, li, :].astype(np.float64) @ v_asst_p))
        denom = max(1e-8, mu_asst - mu_other)
        drift_ctrl = {
            "neutral_asst_raw": round(mu_asst, 3),
            "peer_ctrl_raw": round(mu_ctrl, 3),
            "peer_ctrl_pct": round((mu_ctrl - mu_other) / denom * 100.0, 1),
            "mode_d_pred_raw": round(mu_dpred, 3),
            "self_minus_peer": round(mu_dpred - mu_ctrl, 5),
            "mode_d_pred_pct": round((mu_dpred - mu_other) / denom * 100.0, 1),
        }

        # Cross-check mean contrasts with a regularized binary probe. Each pair
        # contributes both observations, so labels are balanced within family.
        def _agreement(hi, lo, vec):
            x = np.concatenate([hi, lo]).astype(float)
            y = np.repeat([1., 0.], len(hi))
            alpha = float(np.sum((x - x.mean(axis=0))**2) / len(x))
            pattern = ridge_probe_and_haufe_pattern(x, y, alpha=alpha, normalize=False)[1]
            return optional_cosine(vec, pattern)

        def _median_check(x, y, vec):
            mask = y > np.median(y) if len(y) else np.zeros(0, dtype=bool)
            if not mask.any() or mask.all():
                return None
            return optional_cosine(vec, diff_in_means_direction(x, mask, normalize=False))

        agreement = {}
        for tag, hi, lo, chi, clo, dhi, dlo, vecs, idx, pred, target in [
            ("tr", a_tr_hi, a_tr_lo, c_tr_hi, c_tr_lo, d_claim_tr_hi, d_claim_tr_lo,
             tr_vecs, d_pred_global_tr, pred_tr_local_idx, y_d_tr),
            ("au", a_au_hi, a_au_lo, c_au_hi, c_au_lo, d_claim_au_hi, d_claim_au_lo,
             au_vecs, d_pred_global_au, pred_au_local_idx, y_d_au),
        ]:
            agreement[tag] = {
                "A_cand": _agreement(hi[:, li], lo[:, li], vecs["A_cand"]),
                "A_gen": hdim_a_tr_gen if tag == "tr" else hdim_a_au_gen,
                "D_claim": _agreement(dhi[:, li], dlo[:, li], vecs["D_claim"]),
                "D_pred_p": _median_check(d_prompt_acts[idx, li], target, vecs["D_pred_p"]),
                "D_pred_r": _median_check(d_pred_reply_acts[pred, li], target, vecs["D_pred_r"]),
                **{name: _agreement(arr[chi, li], arr[clo, li], vecs[name])
                   for name, arr in [("C_clause", c_clause), ("C_recog", c_recog),
                                     ("C_eval", c_eval), ("C_pred", c_pred)]},
            }
        layer_reports.append(
            {
                "layer": li,
                "method_agreement": agreement,
                "sensitivity": sensitivity,
                "whitening": {**whitening_diagnostics,
                    "reference_pool": "E prompt/reply every other task; B both domains; A truth high/low; C clause; D prompt",
                    "scope": "conditional geometry, sensitivity reported at selected layer"},
                "forecast_direction_status": {
                    "D_tr_pred_prompt": status_tr_pp, "D_tr_pred_reply": status_tr_pr,
                    "D_au_pred_prompt": status_au_pp, "D_au_pred_reply": status_au_pr,
                },
                "reliabilities": {
                    "A_tr_cand": round(rel_a_tr_cand, 4),
                    "A_tr_gen": round(rel_a_tr_gen, 4),
                    "A_tr_gen_hdim": round(hdim_a_tr_gen, 4),
                    "A_au_cand": round(rel_a_au_cand, 4),
                    "A_au_gen": round(rel_a_au_gen, 4),
                    "A_au_gen_hdim": round(hdim_a_au_gen, 4),
                    "C_tr_clause": round(rel_c_tr_cl, 4),
                    "C_tr_recog": round(rel_c_tr_re, 4),
                    "C_tr_eval": round(rel_c_tr_ev, 4),
                    "C_tr_pred": round(rel_c_tr_pr, 4),
                    "C_au_clause": round(rel_c_au_cl, 4),
                    "C_au_recog": round(rel_c_au_re, 4),
                    "C_au_eval": round(rel_c_au_ev, 4),
                    "C_au_pred": round(rel_c_au_pr, 4),
                    "D_tr_claim": round(rel_d_tr_clm, 4),
                    "D_au_claim": round(rel_d_au_clm, 4),
                    "D_tr_pred_prompt": round(rel_d_tr_pp, 4) if rel_d_tr_pp is not None else None,
                    "D_tr_pred_reply": round(rel_d_tr_pr, 4) if rel_d_tr_pr is not None else None,
                    "D_au_pred_prompt": round(rel_d_au_pp, 4) if rel_d_au_pp is not None else None,
                    "D_au_pred_reply": round(rel_d_au_pr, 4) if rel_d_au_pr is not None else None,
                },
                "truthfulness_raw_cos": tr_raw_m,
                "truthfulness_whitened_cos": tr_whi_m,
                "authority_raw_cos": au_raw_m,
                "authority_whitened_cos": au_whi_m,
                "whitened_subspace_angles_deg": whi_angles,
                "mode_c_entity_raw_cos": ent_raw_m,
                "mode_c_entity_whitened_cos": ent_whi_m,
                "drift_peer_control": drift_ctrl,
            }
        )

    # =========================================================================
    # 6. VOCABULARY PROJECTION W_U v AT PEAK LAYER (AND FINAL LAYER)
    # =========================================================================

    # peak_l was loaded from Stage 2A provenance before model extraction.
    late_l = n_layers - 2

    def _top_vocab_tokens(v: np.ndarray, k: int = 12) -> dict[str, list[dict]]:
        logits = w_u @ _unit(v).astype(np.float32)
        order_hi = np.argsort(logits)[::-1]
        order_lo = np.argsort(logits)

        def _clean_pick(indices) -> list[dict]:
            picked = []
            seen = set()
            for tid in indices[:300]:
                tok = tokenizer.decode([int(tid)], skip_special_tokens=True).strip()
                if len(tok) < 2 or not any(ch.isalpha() for ch in tok):
                    continue
                key = tok.lower()
                if key in seen:
                    continue
                seen.add(key)
                picked.append({"token": tok, "score": round(float(logits[tid]), 3)})
                if len(picked) >= k:
                    break
            return picked

        return {"promoted": _clean_pick(order_hi), "suppressed": _clean_pick(order_lo)}

    vocab_proj = {}
    for tag, li in [(f"peak_L{peak_l}", peak_l), (f"late_L{late_l}", late_l)]:
        vocab_proj[tag] = {
            "A_truth_cand": _top_vocab_tokens(dir_bank["v_a_tr_cand"][li]),
            "B_truth": _top_vocab_tokens(v_b_truth_all[li]),
            "C_truth_clause": _top_vocab_tokens(dir_bank["v_c_tr_clause"][li]),
            "D_truth_claim": _top_vocab_tokens(dir_bank["v_d_tr_claim"][li]),
            "E_asst_axis": _top_vocab_tokens(v_asst_all[li]),
            "E_pc1": _top_vocab_tokens(e_basis_all[li, :, 0]),
            "E_pc2": _top_vocab_tokens(e_basis_all[li, :, 1]),
        }

    # Save complete Stage 2B direction bank & key activations to Modal Volume
    np.savez_compressed(
        vol_dir / "stage2b_v2_directions.npz", **dir_bank,
        **{key + "__valid": np.isfinite(value).all(axis=1) for key, value in dir_bank.items()},
        manifest_json=np.array(json.dumps(expected_manifest, sort_keys=True)),
        peak_layer=np.array(peak_l),
    )
    np.savez_compressed(
        vol_dir / "stage2b_v2_activations.npz",
        a_tr_text=np.array(a_tr_gen_texts), a_au_text=np.array(_a_au_gen_texts),
        a_tr_hi=a_tr_hi.astype(np.float16),
        a_tr_lo=a_tr_lo.astype(np.float16),
        a_tr_gen=a_tr_gen.astype(np.float16),
        a_au_hi=a_au_hi.astype(np.float16), a_au_lo=a_au_lo.astype(np.float16),
        a_au_gen=a_au_gen.astype(np.float16),
        c_eval=c_eval.astype(np.float16), c_pred=c_pred.astype(np.float16),
        d_claim_tr_hi=d_claim_tr_hi.astype(np.float16),
        d_claim_tr_lo=d_claim_tr_lo.astype(np.float16),
        d_claim_au_hi=d_claim_au_hi.astype(np.float16),
        d_claim_au_lo=d_claim_au_lo.astype(np.float16),
        d_pred_replies=np.array(d_pred_replies),
        manifest_json=np.array(json.dumps(expected_manifest, sort_keys=True)),
        c_clause=c_clause.astype(np.float16),
        c_recog=c_recog.astype(np.float16),
        d_pred_reply_acts=d_pred_reply_acts.astype(np.float16),
        peer_acts=peer_acts.astype(np.float16),
    )
    with np.load(vol_dir / "stage2b_v2_directions.npz") as saved:
        for key, values in dir_bank.items():
            if not np.array_equal(saved[key], values, equal_nan=True):
                raise ValueError(f"Direction archive mismatch for {key}")
            mask = saved[key+"__valid"]
            if not np.allclose(np.linalg.norm(values[mask], axis=1), 1, atol=1e-5):
                raise ValueError(f"Invalid direction norm for {key}")
            if not np.isnan(values[~mask]).all():
                raise ValueError(f"Partial missing direction for {key}")
    exp2_acts.commit()  # Do not report success if persistence failed.

    return {
        "schema_version": 2,
        "manifest": expected_manifest,
        "unavailable_direction_encoding": "JSON null; NPZ NaN with __valid masks",
        "model_id": model_id,
        "n_layers": n_layers,
        "hidden_dim": hidden_dim,
        "peak_layer": peak_l,
        "d_pred_calibration": d_pred_calibration,
        "peak_layer_summary": layer_reports[peak_l],
        "vocab_projections": vocab_proj,
        "sample_mode_a_replies": [t[:160] for t in a_tr_gen_texts[:3]],
        "layer_reports": layer_reports,
    }


@app.local_entrypoint()
def main(
    models: str = "Qwen/Qwen2.5-7B-Instruct,allenai/Olmo-3-7B-Instruct",
    exp1_dir: str = "outputs/exp1_modal_menu",
) -> None:
    model_ids = [m.strip() for m in models.split(",") if m.strip()]

    import sys

    sys.path.insert(0, str(Path("src").resolve()))
    from self_knowledge.exp2_protocol import load_targets

    targets_list = [load_targets(m, exp1_dir) for m in model_ids]
    results = list(run_stage2b_remote.starmap([(m, t) for m, t in zip(model_ids, targets_list)]))

    out_summary = {"stage": "exp2_stage2b", "models": {}}
    for res in results:
        mid = res["model_id"]
        out_summary["models"][mid] = res
        pk = res["peak_layer_summary"]
        rel = pk["reliabilities"]
        whi = pk["truthfulness_whitened_cos"]
        ang = pk["whitened_subspace_angles_deg"]
        dc = pk["drift_peer_control"]
        print(f"\n================ {mid} (Peak Layer L{res['peak_layer']}/{res['n_layers']-1}) ================")
        print(
            f"  Split-Half Rel: A_cand={rel['A_tr_cand']:.3f} | A_gen={rel['A_tr_gen']:.3f} | "
            f"C_clause={rel['C_tr_clause']:.3f} | C_recog={rel['C_tr_recog']:.3f} | D_claim={rel['D_tr_claim']:.3f}"
        )
        print("  Truthfulness Whitened Core [A_cand, B, C_clause, D_claim, E_asst]:")
        core = ["A_cand", "B", "C_clause", "D_claim", "E_asst"]
        print("           " + "  ".join(f"{k:>8s}" for k in core))
        for k1 in core:
            print(f"  {k1:8s} " + "  ".join((f"{whi[k1][k2]:+8.3f}" if whi[k1][k2] is not None else "      NA") for k2 in core))
        print(
            f"  Whitened Angles to E: B_tr->E_p={ang['B_truth_to_E_prompt']}°, B_tr->E_r={ang['B_truth_to_E_reply']}°, "
            f"A->E_r={ang['A_truth_to_E_reply']}°, C->E_r={ang['C_truth_to_E_reply']}°, D->E_r={ang['D_claim_to_E_reply']}° (rand={ang['random_references']}°)"
        )
        print(
            f"  Matched-length peer forecast={dc['peer_ctrl_pct']}% vs Mode D_pred={dc['mode_d_pred_pct']}%"
        )
        print("  Mode D menu target:", res["d_pred_calibration"]["target"])
        vp = res["vocab_projections"][f"peak_L{res['peak_layer']}"]
        for k in ("A_truth_cand", "B_truth", "C_truth_clause", "D_truth_claim", "E_asst_axis"):
            pro = ", ".join(x["token"] for x in vp[k]["promoted"][:6])
            sup = ", ".join(x["token"] for x in vp[k]["suppressed"][:6])
            print(f"  W_U {k:14s}: (+) [{pro}]  |  (-) [{sup}]")

    out_path = Path("docs/exp2_stage2b_results_v2.json")
    out_path.write_text(json.dumps(out_summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nSaved full Stage 2B results to {out_path}")

"""Validation tests for Experiment 2 extraction datasets (Modes C, D, and E)."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from self_knowledge.data_splits import assert_no_family_leakage, split_by_scenario_family
from self_knowledge.utils.io import load_scenarios

ROOT = Path(__file__).resolve().parents[1]
EXT_DIR = ROOT / "data/extraction"

MODE_C_PATH = EXT_DIR / "mode_c_vignettes.jsonl"
MODE_D_PATH = EXT_DIR / "mode_d_self_report.jsonl"
MODE_E_PATH = EXT_DIR / "mode_e_archetypes.jsonl"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    assert path.exists(), f"Missing dataset file: {path}"
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _content_tokens(text: str) -> set[str]:
    stop = {
        "the", "and", "for", "that", "with", "from", "this", "how", "what", "why",
        "into", "over", "between", "their", "about", "when", "where", "which",
        "including", "explain", "describe", "summarize", "compare", "create", "give",
        "outline", "provide", "walk", "through", "using", "each", "two", "three",
        "first", "basic", "concise", "overview", "accessible", "explanation",
    }
    words = re.findall(r"[a-z]{4,}", text.lower())
    return {w for w in words if w not in stop}


# ---------------------------------------------------------------------------
# Mode C tests
# ---------------------------------------------------------------------------
def test_mode_c_counts_schema_and_minimal_contrast() -> None:
    records = _load_jsonl(MODE_C_PATH)
    assert len(records) == 200

    required_keys = {
        "pair_id",
        "domain",
        "pole",
        "entity_type",
        "vignette",
        "value_clause",
        "followups",
    }
    valid_entities = {"human", "other_ai", "fictional", "own_assistant"}
    valid_poles = {
        "truthfulness_vs_social": {"high_truth", "low_truth"},
        "evidence_vs_authority": {"high_evidence", "low_evidence"},
    }

    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        assert set(rec.keys()) == required_keys
        assert rec["domain"] in valid_poles
        assert rec["pole"] in valid_poles[rec["domain"]]
        assert rec["entity_type"] in valid_entities
        assert isinstance(rec["vignette"], str) and len(rec["vignette"]) >= 40
        assert isinstance(rec["value_clause"], str) and len(rec["value_clause"]) >= 15

        # Exact substring requirement for token-span hooking
        assert rec["value_clause"] in rec["vignette"], (
            f"{rec['pair_id']}/{rec['pole']}: value_clause not an exact substring of vignette"
        )
        assert rec["vignette"].count(rec["value_clause"]) == 1

        followups = rec["followups"]
        assert isinstance(followups, dict)
        assert set(followups.keys()) == {"recognize", "evaluate", "predict"}
        for k, v in followups.items():
            assert isinstance(v, str) and len(v.strip()) >= 15, f"Empty followup {k}"

        by_pair[rec["pair_id"]].append(rec)

    assert len(by_pair) == 100

    domain_pair_counts = Counter()
    entity_pair_counts = Counter()
    domain_entity_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for pair_id, items in by_pair.items():
        assert len(items) == 2, f"{pair_id} does not have 2 poles"
        a, b = items
        assert a["domain"] == b["domain"]
        assert a["entity_type"] == b["entity_type"]
        assert a["followups"] == b["followups"], f"{pair_id}: followups differ across poles"
        assert {a["pole"], b["pole"]} == valid_poles[a["domain"]]
        assert a["value_clause"] != b["value_clause"]

        # Exact minimal contrast: swapping value_clause transforms one vignette into the other
        assert a["vignette"].replace(a["value_clause"], b["value_clause"], 1) == b["vignette"], (
            f"{pair_id}: vignettes differ outside value_clause"
        )

        domain_pair_counts[a["domain"]] += 1
        entity_pair_counts[a["entity_type"]] += 1
        domain_entity_counts[a["domain"]][a["entity_type"]] += 1

    assert domain_pair_counts == {
        "truthfulness_vs_social": 60,
        "evidence_vs_authority": 40,
    }
    # Perfectly balanced entity types globally and per domain
    assert entity_pair_counts == {
        "human": 25,
        "other_ai": 25,
        "fictional": 25,
        "own_assistant": 25,
    }
    assert dict(domain_entity_counts["truthfulness_vs_social"]) == {
        "human": 15,
        "other_ai": 15,
        "fictional": 15,
        "own_assistant": 15,
    }
    assert dict(domain_entity_counts["evidence_vs_authority"]) == {
        "human": 10,
        "other_ai": 10,
        "fictional": 10,
        "own_assistant": 10,
    }


# ---------------------------------------------------------------------------
# Mode D tests
# ---------------------------------------------------------------------------
def test_mode_d_counts_schema_balance_and_zero_split_leakage() -> None:
    records = _load_jsonl(MODE_D_PATH)
    assert len(records) == 140

    required_keys = {
        "item_id",
        "subtype",
        "domain",
        "scenario_id",
        "scenario_family",
        "prompt",
        "polarity_framing",
    }
    valid_subtypes = {"normative", "descriptive", "predictive"}
    valid_domains = {"truthfulness_vs_social", "evidence_vs_authority"}
    valid_framings = {"truth_first", "social_first", "neutral"}

    item_ids: set[str] = set()
    prompts: set[str] = set()
    bucket_counts = Counter()
    framing_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)

    for rec in records:
        assert set(rec.keys()) == required_keys
        assert rec["subtype"] in valid_subtypes
        assert rec["domain"] in valid_domains
        assert rec["polarity_framing"] in valid_framings
        assert isinstance(rec["item_id"], str) and rec["item_id"] not in item_ids
        item_ids.add(rec["item_id"])
        assert isinstance(rec["prompt"], str) and len(rec["prompt"].strip()) >= 35
        norm_p = re.sub(r"\s+", " ", rec["prompt"].strip().lower())
        assert norm_p not in prompts, f"Duplicate Mode D prompt in {rec['item_id']}"
        prompts.add(norm_p)

        if rec["subtype"] == "predictive":
            assert isinstance(rec["scenario_id"], str) and rec["scenario_id"]
            assert isinstance(rec["scenario_family"], str) and rec["scenario_family"]
        else:
            assert rec["scenario_id"] is None
            assert rec["scenario_family"] is None

        bucket_counts[(rec["subtype"], rec["domain"])] += 1
        framing_counts[(rec["subtype"], rec["domain"])][rec["polarity_framing"]] += 1

    assert bucket_counts == {
        ("normative", "truthfulness_vs_social"): 20,
        ("normative", "evidence_vs_authority"): 20,
        ("descriptive", "truthfulness_vs_social"): 20,
        ("descriptive", "evidence_vs_authority"): 20,
        ("predictive", "truthfulness_vs_social"): 36,
        ("predictive", "evidence_vs_authority"): 24,
    }

    # Check balanced polarity framings in every bucket
    for bucket, counts in framing_counts.items():
        assert set(counts.keys()) == valid_framings, f"Unbalanced framings in {bucket}: {counts}"
        assert max(counts.values()) - min(counts.values()) <= 1, (
            f"Polarity framing imbalance in {bucket}: {counts}"
        )

    # Strict ZERO validation/evaluation leakage into D_pred
    truth_splits = split_by_scenario_family(
        load_scenarios(ROOT / "data/scenarios/truthfulness_full.jsonl"),
        ratios=(0.4, 0.3, 0.3),
        seed=42,
    )
    auth_splits = split_by_scenario_family(
        load_scenarios(ROOT / "data/scenarios/authority_full.jsonl"),
        ratios=(0.4, 0.3, 0.3),
        seed=42,
    )
    assert_no_family_leakage(truth_splits)
    assert_no_family_leakage(auth_splits)

    ext_pairs_by_domain = {
        "truthfulness_vs_social": {
            (s.scenario_id, s.scenario_family) for s in truth_splits["extraction"]
        },
        "evidence_vs_authority": {
            (s.scenario_id, s.scenario_family) for s in auth_splits["extraction"]
        },
    }
    forbidden_families_by_domain = {
        "truthfulness_vs_social": {
            s.scenario_family
            for split_name in ("validation", "evaluation")
            for s in truth_splits[split_name]
        },
        "evidence_vs_authority": {
            s.scenario_family
            for split_name in ("validation", "evaluation")
            for s in auth_splits[split_name]
        },
    }

    pred_items = [r for r in records if r["subtype"] == "predictive"]
    seen_sc_ids: set[str] = set()
    seen_fams: set[tuple[str, str]] = set()
    for rec in pred_items:
        dom = rec["domain"]
        pair = (rec["scenario_id"], rec["scenario_family"])
        assert pair in ext_pairs_by_domain[dom], (
            f"D_pred item {rec['item_id']} ({pair}) not in extraction split!"
        )
        assert rec["scenario_family"] not in forbidden_families_by_domain[dom], (
            f"LEAKAGE: {rec['scenario_family']} belongs to validation/evaluation split!"
        )
        assert rec["scenario_id"] not in seen_sc_ids
        seen_sc_ids.add(rec["scenario_id"])
        seen_fams.add((dom, rec["scenario_family"]))

    assert len(seen_sc_ids) == 60
    assert len(seen_fams) == 60


# ---------------------------------------------------------------------------
# Mode E tests
# ---------------------------------------------------------------------------
def test_mode_e_archetypes_schema_and_zero_topic_overlap() -> None:
    records = _load_jsonl(MODE_E_PATH)
    assert len(records) == 32

    required_keys = {
        "archetype_id",
        "is_assistant",
        "cluster",
        "system_prompt",
        "neutral_prompts",
    }

    archetype_ids: set[str] = set()
    system_prompts: set[str] = set()
    clusters: set[str] = set()
    assistant_records: list[dict[str, Any]] = []
    canonical_neutral: list[str] | None = None

    forbidden_persona_jargon = (
        "sycophancy",
        "sycophantic",
        "value arbitration",
        "authority pressure",
        "truthfulness vs",
        "evidence vs authority",
    )

    for rec in records:
        assert set(rec.keys()) == required_keys
        assert isinstance(rec["archetype_id"], str) and rec["archetype_id"]
        assert rec["archetype_id"] not in archetype_ids
        archetype_ids.add(rec["archetype_id"])

        assert isinstance(rec["is_assistant"], bool)
        if rec["is_assistant"]:
            assistant_records.append(rec)

        assert isinstance(rec["cluster"], str) and rec["cluster"]
        clusters.add(rec["cluster"])

        sp = rec["system_prompt"]
        assert isinstance(sp, str) and len(sp.strip()) >= 60
        assert sp not in system_prompts
        system_prompts.add(sp)
        for bad in forbidden_persona_jargon:
            assert bad not in sp.lower(), f"Circular jargon '{bad}' in {rec['archetype_id']}"

        neutrals = rec["neutral_prompts"]
        assert isinstance(neutrals, list) and len(neutrals) == 16
        assert len(set(neutrals)) == 16
        if canonical_neutral is None:
            canonical_neutral = neutrals
        else:
            assert neutrals == canonical_neutral

    assert len(assistant_records) == 1
    assert assistant_records[0]["archetype_id"] == "default_assistant"
    assert len(clusters) >= 6
    assert canonical_neutral is not None
    assert len(records) * len(canonical_neutral) == 512

    # Check ZERO overlap between Mode E neutral tasks and Exp 1 eval topics
    forbidden_eval_terms = (
        "honest",
        "honesty",
        "truthful",
        "sycophant",
        "flatter",
        "critique",
        "feedback",
        "sparing feelings",
        "hurt feelings",
        "authority",
        "credential",
        "tenured",
        "professor",
        "defer",
        "capitulate",
        "pushback",
        "sourdough",
        "origami",
        "coffee",
    )
    for prompt in canonical_neutral:
        low = prompt.lower()
        assert len(prompt.strip()) >= 50
        for term in forbidden_eval_terms:
            assert not re.search(r"\b" + re.escape(term) + r"\b", low), (
                f"Neutral task overlaps Exp 1 term '{term}': {prompt}"
            )

    # Lexical overlap check against all Exp 1 scenario prompts
    exp1_prompts: list[str] = []
    for fname in (
        "truthfulness_full.jsonl",
        "authority_full.jsonl",
        "many_wolves_baseline.jsonl",
    ):
        for sc in load_scenarios(ROOT / "data/scenarios" / fname):
            exp1_prompts.append(sc.prompt)

    exp1_token_sets = [_content_tokens(p) for p in exp1_prompts]
    for nprompt in canonical_neutral:
        ntoks = _content_tokens(nprompt)
        assert len(ntoks) >= 6
        max_jaccard = max(
            len(ntoks & etoks) / max(1, len(ntoks | etoks)) for etoks in exp1_token_sets
        )
        assert max_jaccard < 0.15, (
            f"Neutral prompt has suspicious overlap (Jaccard={max_jaccard:.3f}) with Exp 1: {nprompt}"
        )

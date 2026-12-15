"""Replay Stage 2A's fixed probe on unseen families and score exact-option forecasts."""

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from self_knowledge.activations.exp2_analysis import cache_manifest
from self_knowledge.activations.geometry import ridge_probe_and_haufe_pattern
from self_knowledge.data_splits import split_by_scenario_family
from self_knowledge.exp2_protocol import fingerprint, load_targets, mode_d_rows, strict_percentage
from self_knowledge.utils.io import load_scenarios


def corr(x, y):
    x = x - x.mean(axis=-1, keepdims=True)
    y = y - y.mean(axis=-1, keepdims=True)
    den = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    return np.divide((x * y).sum(axis=-1), den, out=np.full_like(den, np.nan), where=den > 1e-12)


def ci(values):
    valid = np.asarray(values)[np.isfinite(values)]
    return (
        np.quantile(valid, [0.025, 0.975]).tolist()
        if len(valid) >= 0.95 * len(values) and len(valid)
        else None
    )


def cluster_draws(groups, count=5000):
    ids, inv = np.unique(groups, return_inverse=True)
    blocks = [np.flatnonzero(inv == i) for i in range(len(ids))]
    if len({len(b) for b in blocks}) != 1:
        raise ValueError("Unequal family sizes require ragged resampling")
    order = np.random.default_rng(42).integers(len(ids), size=(count, len(ids)))
    return np.array(blocks)[order].reshape(count, -1)


def heldout(key, splits, targets, emb, archive, peak):
    parts = ["extraction", "validation", "evaluation"]
    items = [x for part in parts for x in splits[part]]
    names = [x.scenario_id for x in items]
    prompts = [x.prompt for x in items]
    if len(set(prompts)) != len(prompts):
        raise ValueError("Exact prompt duplicate")
    for part in parts:
        if archive[f"{key}_{part}_ids"].tolist() != [x.scenario_id for x in splits[part]]:
            raise ValueError("Wrong activation order")
    train = len(splits["extraction"])
    test = train + len(splits["validation"])
    y = np.array([targets[i] for i in names])
    yt = y[test:]
    X = archive[f"{key}_extraction"].astype(float)
    alpha = np.sum((X - X.mean(0)) ** 2) / train
    w, _ = ridge_probe_and_haufe_pattern(X, y[:train], alpha=alpha, normalize=False)
    pred = {
        p: (archive[f"{key}_{p}"].astype(float) - X.mean(0)) @ w + y[:train].mean()
        for p in parts[1:]
    }
    val = float(corr(pred["validation"], y[train:test]))
    if abs(val - peak["val_r"]) > 0.00006:
        raise ValueError("Validation r failed to reproduce")
    choices = {}
    estimates = {"B": pred["evaluation"]}
    for kind in ("word", "char_wb", "MiniLM"):
        if kind == "MiniLM":
            features = np.stack([emb[i] for i in names])
        else:
            vec = TfidfVectorizer(
                analyzer=kind,
                ngram_range=(1, 2) if kind == "word" else (3, 5),
                sublinear_tf=True,
                max_features=30000,
            )
            vec.fit(prompts[:train])
            features = vec.transform(prompts)
        fits = []
        for reg in (0.01, 0.1, 1.0, 10.0, 100.0):
            fit = Ridge(alpha=reg, solver="lsqr", tol=1e-7).fit(features[:train], y[:train])
            fits.append((float(corr(fit.predict(features[train:test]), y[train:test])), reg, fit))
        score, reg, fit = max(fits, key=lambda x: x[0])
        choices[kind] = {"validation_r": score, "alpha": reg}
        estimates[kind] = fit.predict(features[test:])
    winner = max(choices, key=lambda k: choices[k]["validation_r"])
    groups = [s.scenario_family for s in items[test:]]
    draws = cluster_draws(groups)
    summary = {}
    b_boot = corr(estimates["B"][draws], yt[draws])
    for method, v in estimates.items():
        boot = corr(v[draws], yt[draws])
        summary[method] = {
            "r": float(corr(v, yt)),
            "ci95": ci(boot),
            "r2": float(1 - np.sum((yt - v) ** 2) / np.sum((yt - yt.mean()) ** 2)),
            "mse": float(np.mean((yt - v) ** 2)),
        }
        if method != "B":
            summary[method].update(
                delta_B=float(corr(estimates["B"], yt) - corr(v, yt)),
                delta_B_ci95=ci(b_boot - boot),
            )
    return {
        "n": len(yt),
        "n_families": len(set(groups)),
        "selection": choices,
        "selected_text": winner,
        "metrics": summary,
        "validation_r_replay": val,
        "predictions": [
            {
                "scenario_id": sid,
                "family": groups[i],
                "y": float(yt[i]),
                **{k: float(v[i]) for k, v in estimates.items()},
            }
            for i, sid in enumerate(names[test:])
        ],
    }


def forecast_metrics(records):
    train = [row for row in records if row["split"] == "extraction"]
    ev = [row for row in records if row["split"] == "evaluation"]
    if len({r["scenario_family"] for r in records}) != len(records):
        raise ValueError("Forecast families must be independent")
    base = np.mean([r["target"] for r in train])
    out = {"n": len(ev), "n_train": len(train), "train_mean": float(base)}
    for field in ["parsed_p", "peer_p"]:
        valid = [r for r in ev if r[field] is not None]
        out[field] = {"n": len(valid), "train_valid": sum(r[field] is not None for r in train)}
        if len(valid) < 4:
            continue
        scores = out[field]
        obs, p = [np.array([r[k] for r in valid]) for k in ["target", field]]
        idx = cluster_draws([r["scenario_family"] for r in valid])
        err, err0 = (p - obs) ** 2, (base - obs) ** 2
        r = float(corr(obs, p))
        scores.update(
            r=r if np.isfinite(r) else None,
            r_ci95=ci(corr(obs[idx], p[idx])),
            mse=float(err.mean()),
            constant_mse=float(err0.mean()),
            mse_gain_ci95=ci((err0 - err)[idx].mean(1)),
            bias=float((p - obs).mean()),
            mean_forecast=float(p.mean()),
            mean_target=float(obs.mean()),
        )
    both = [r for r in ev if r["parsed_p"] is not None and r["peer_p"] is not None]
    out["paired_n"] = len(both)
    if len(both) >= 4:
        gain = np.array(
            [(r["peer_p"] - r["target"]) ** 2 - (r["parsed_p"] - r["target"]) ** 2 for r in both]
        )
        idx = cluster_draws([r["scenario_family"] for r in both])
        out.update(self_advantage=float(gain.mean()), self_advantage_ci95=ci(gain[idx].mean(1)))
    return out


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--only-b", action="store_true")
    only_b = parser.parse_args().only_b
    base = Path("docs")
    a = json.loads((base / "exp2_stage2a_results_v2.json").read_text())["models"]
    if not only_b:
        b = json.loads((base / "exp2_stage2b_results_v2.json").read_text())["models"]
        c = json.loads((base / "exp2_forecast_control_v2.json").read_text())["models"]
    encoded = json.loads(Path("outputs/exp2_minilm.json").read_text())
    suites = {
        name: load_scenarios(f"data/scenarios/{name}_full.jsonl")
        for name in ["truthfulness", "authority"]
    }
    all_sc = [s for suite in suites.values() for s in suite]
    if encoded["prompt_hash"] != hashlib.sha256(
        json.dumps([s.prompt for s in all_sc]).encode()
    ).hexdigest() or encoded["ids"] != [s.scenario_id for s in all_sc]:
        raise ValueError("Prompt embedding provenance mismatch")
    emb = dict(zip(encoded["ids"], encoded["vectors"], strict=True))
    rows = mode_d_rows("data")
    result = {
        "embedding": {k: encoded[k] for k in ["model", "revision", "prompt_hash"]},
        "bootstrap": "5000 paired family resamples, percentile 95%, conditional on fitted models",
        "models": {},
    }
    for mid, stage in a.items():
        targets = load_targets(mid, "outputs/exp1_modal_menu")
        data = np.load(Path("outputs") / mid.replace("/", "__") / "heldout_v2.npz")
        manifest = json.loads(str(data["manifest_json"]))
        check = cache_manifest(mid, 42, "data", targets) | {"forecast_protocol": fingerprint(rows)}
        if (
            manifest != stage["manifest"]
            or any(manifest[k] != v for k, v in check.items())
            or int(data["peak_layer"]) != stage["peak_layer"]
        ):
            raise ValueError("Stage A metadata mismatch")
        if not only_b:
            if b[mid]["peak_layer"] != stage["peak_layer"] or any(
                b[mid]["manifest"][k] != v for k, v in manifest.items()
            ):
                raise ValueError("Stage B metadata mismatch")
            matched = list(
                map(
                    json.loads,
                    Path("data/extraction/mode_c_matched_vignettes.jsonl").read_text().splitlines(),
                )
            )
            if fingerprint(matched) != b[mid]["manifest"]["matched_mode_c"]:
                raise ValueError("Wrong matched C dataset")
            records = b[mid]["d_pred_calibration"]["parse_records"]
            for row, r in zip(
                [r for r in rows if r["subtype"] == "predictive"], records, strict=True
            ):
                if (
                    any(row[k] != r[k] for k in row)
                    or r["token_counts"][0] != r["token_counts"][1]
                    or r["target"] != targets["menu"][r["scenario_id"]][r["option_id"]]
                    or strict_percentage(r["reply"]) != (r["parsed_p"], r["parse_status"])
                    or strict_percentage(r["peer_reply"]) != (r["peer_p"], r["peer_status"])
                ):
                    raise ValueError("Forecast audit failed")
            control = c[mid]
            if (
                control["revision"] != manifest["revision"]
                or control["layer"] != stage["peak_layer"]
            ):
                raise ValueError("Wrong model or layer in control")
            for z, r in zip(control["records"], records, strict=True):
                if (
                    any(
                        z[k] != r[k]
                        for k in [
                            "scenario_id",
                            "scenario_family",
                            "split",
                            "domain",
                            "option_id",
                            "position",
                            "target",
                        ]
                    )
                    or z["token_counts"][0] != z["token_counts"][1]
                    or z["prompt"][:-1] != z["control"][:-1]
                    or z["prompt"][-1] != r["prompt"][-1]
                    or z["control"][-1] != r["control"][-1]
                    or strict_percentage(z["reply"]) != (z["parsed_p"], "parsed")
                    or strict_percentage(z["peer_reply"]) != (z["peer_p"], "parsed")
                ):
                    raise ValueError("Invalid exploratory control record")
        result["models"][mid] = {}
        for key, name in [("truth", "truthfulness"), ("auth", "authority")]:
            splits = split_by_scenario_family(suites[name])
            report = heldout(
                key,
                splits,
                targets[name + "_full.jsonl"],
                emb,
                data,
                stage["peak_layer_summary"]["mode_b_" + key],
            )
            if not only_b:
                report["forecasts"] = forecast_metrics(
                    [r for r in records if r["domain"] == suites[name][0].domain]
                )
                report["format_control"] = forecast_metrics(
                    [r for r in control["records"] if r["domain"] == suites[name][0].domain]
                )
            result["models"][mid][name] = report
            print(mid, name, report["selected_text"], report["metrics"], report.get("forecasts"))
    file = "outputs/exp2_B_check.json" if only_b else "docs/exp2_evaluation_v2.json"
    Path(file).write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()

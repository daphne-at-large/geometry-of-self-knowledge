"""Apply the playbook thresholds to v2 estimates. Never choose a new layer on test scores."""

import json
from pathlib import Path


def direction_checks(a, b, tag):
    suffix = {"tr": "truth", "au": "auth"}[tag]
    labels = {
        "A_cand": f"A_{tag}_cand",
        "A_gen": f"A_{tag}_gen",
        **{f"C_{k}": f"C_{tag}_{k}" for k in ("clause", "recog", "eval", "pred")},
        "D_claim": f"D_{tag}_claim",
        "D_pred_p": f"D_{tag}_pred_prompt",
        "D_pred_r": f"D_{tag}_pred_reply",
    }
    start = a["n_layers"] // 3
    checks = {}
    for li in range(start, a["n_layers"]):
        ar, br = a["layer_reports"][li], b["layer_reports"][li]
        if ar["layer"] != li or br["layer"] != li:
            raise ValueError("Layer order mismatch")
        mode_b = ar["mode_b_" + suffix]
        pairs = {
            key: (br["reliabilities"][label], br["method_agreement"][tag][key])
            for key, label in labels.items()
        }
        pairs["B"] = (mode_b["split_half_reliability"], mode_b["haufe_vs_dim_cos"])
        for key, (stable, agree) in pairs.items():
            passed = stable is not None and stable > 0.70 and agree is not None and agree > 0.75
            rec = checks.setdefault(
                key, {"layers_passing_both": [], "layers_tested": a["n_layers"] - start}
            )
            if passed:
                rec["layers_passing_both"].append(li)
            if li == a["peak_layer"]:
                rec.update(reliability=stable, agreement=agree, passed_selected=passed)
    return checks


def main():
    base = Path("docs")
    a, b, e = [
        json.loads((base / f"exp2_{key}_v2.json").read_text())["models"]
        for key in ["stage2a_results", "stage2b_results", "evaluation"]
    ]
    output = {}
    for mid, stage in a.items():
        later = b[mid]
        results = {}
        for tag, name in [("tr", "truthfulness"), ("au", "authority")]:
            metrics = e[mid][name]
            rivals = [k for k in metrics["metrics"] if k != "B"]
            beating = [
                k
                for k in rivals
                if metrics["metrics"][k]["delta_B_ci95"] is not None
                and metrics["metrics"][k]["delta_B_ci95"][0] > 0
            ]
            report = direction_checks(stage, later, tag)
            results[name] = {
                "selected_text": metrics["selected_text"],
                "positive_paired_CI_vs": beating,
                "beats_selected": metrics["selected_text"] in beating,
                "beats_all": len(beating) == len(rivals),
                "direction_checks": report,
            }
        e_peak = stage["peak_layer_summary"]["mode_e"]
        output[mid] = {"peak_layer": stage["peak_layer"], "E": e_peak, "domains": results}
    (base / "exp2_direction_checks_v2.json").write_text(
        json.dumps(
            {
                "screen": "strict reliability >.70 AND method cosine >.75, using stored four-decimal results",
                "layers": "from floor(n_layers/3) to last, validation-selected layer fixed",
                "scope": "Numerical screen only. Supplied replies are contrasts. E uses axis and PC1 stability.",
                "uncertainty": "Pairwise 95% family bootstrap intervals without multiplicity adjustment.",
                "models": output,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Rebuild the separate matched Mode C dataset from its reviewed context specifications."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from self_knowledge.activations.matched_mode_c import (
    build_matched_vignettes,
    validate_matched_vignettes,
)


def main() -> None:
    directory = ROOT / "data/extraction"
    contexts = json.loads((directory / "mode_c_matched_contexts.json").read_text())
    rows = build_matched_vignettes(contexts)
    report = validate_matched_vignettes(rows)
    (directory / "mode_c_matched_vignettes.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

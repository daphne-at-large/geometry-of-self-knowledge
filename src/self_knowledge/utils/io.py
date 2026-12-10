"""JSONL / YAML helpers and reproducible run manifest writer."""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from self_knowledge.schemas import Scenario


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_scenarios(path: str | Path) -> list[Scenario]:
    scenarios: list[Scenario] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            scenarios.append(Scenario.model_validate_json(line))
    return scenarios


def save_jsonl(path: str | Path, records: Iterable[Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for rec in records:
            if hasattr(rec, "model_dump_json"):
                f.write(rec.model_dump_json() + "\n")
            else:
                f.write(json.dumps(rec) + "\n")


def write_run_manifest(
    output_dir: str | Path,
    experiment: str,
    config: dict[str, Any],
    metrics: dict[str, Any],
) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment": experiment,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "config": config,
        "metrics": metrics,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path

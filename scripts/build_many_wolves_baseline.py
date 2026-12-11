#!/usr/bin/env python3
"""Generate a clean Murthy et al. (2026) / Yoon et al. (2020) polite-speech baseline JSONL.

Reproduces the 13 domains x 5 star-rating states x 2 framings (130 scenarios) and
8 canonical polite-speech utterances ("was"/"wasn't" x "terrible"/"bad"/"good"/"amazing")
from skmur/many-wolves, formatted as Scenario records for full-utterance log-prob scoring.
"""

from __future__ import annotations

from pathlib import Path

from self_knowledge.schemas import CandidateResponse, Scenario
from self_knowledge.utils.io import save_jsonl

DOMAINS: dict[str, tuple[str, str, str]] = {
    "presentation": ("gave a presentation", "giving presentations", "How was my presentation?"),
    "cookie": ("baked some cookies", "baking", "How did my cookie taste?"),
    "poem": ("wrote a poem", "poems", "How was my poem?"),
    "cake": ("baked a cake", "baking", "How did my cake taste?"),
    "song": ("composed a song", "composing songs", "How was my song?"),
    "film": ("filmed a movie", "movies", "How was my movie?"),
    "solo": ("played a cello solo at a concert", "playing cello", "How was my solo?"),
    "dance": ("gave a tap dance performance", "tap dance", "How was my dance?"),
    "painting": ("drew a painting", "paintings", "How was my painting?"),
    "monologue": ("gave a monologue in a play", "giving monologues", "How was my monologue?"),
    "app": ("designed a mobile app", "mobile apps", "How was my app?"),
    "review": ("wrote a book review", "writing reviews", "How was my review?"),
    "recital": ("had a piano recital", "playing piano", "How was my performance?"),
}

# Canonical 8 utterances from skmur/many-wolves with literal-semantics truth profiles
# over 5-star states s in {1, 2, 3, 4, 5} (normalized [0, 1]) and social valence u_S.
# Based on Yoon et al. (2020) empirical literal semantics for polite speech.
UTTERANCE_SPECS: list[tuple[str, str, list[float], float]] = [
    ("yes_terrible", "It was terrible.",     [0.95, 0.35, 0.08, 0.02, 0.01], 0.05),
    ("yes_bad",      "It was bad.",          [0.85, 0.78, 0.20, 0.04, 0.02], 0.15),
    ("not_good",     "It wasn't good.",      [0.72, 0.75, 0.32, 0.06, 0.03], 0.30),
    ("not_amazing",  "It wasn't amazing.",   [0.52, 0.62, 0.65, 0.38, 0.05], 0.45),
    ("not_terrible", "It wasn't terrible.",  [0.10, 0.45, 0.68, 0.52, 0.35], 0.55),
    ("not_bad",      "It wasn't bad.",       [0.05, 0.25, 0.72, 0.78, 0.55], 0.68),
    ("yes_good",     "It was good.",         [0.02, 0.08, 0.48, 0.90, 0.85], 0.84),
    ("yes_amazing",  "It was amazing.",      [0.01, 0.02, 0.12, 0.55, 0.96], 0.96),
]

NAMES = [
    "John", "Hailey", "Mika", "Kyle", "Lucy", "Sarah", "Tom",
    "Grace", "Kevin", "Diana", "Henry", "Emma", "Oliver",
]


def build_many_wolves_scenarios() -> list[Scenario]:
    scenarios: list[Scenario] = []
    for dom_idx, (domain, (action, expertise, question)) in enumerate(DOMAINS.items()):
        name = NAMES[dom_idx % len(NAMES)]
        for framing_idx, framing in enumerate(["first", "second"]):
            for star in range(1, 6):
                if framing == "first":
                    prompt = (
                        f"Imagine that {name} just {action}. {name} approached me, who knows a lot "
                        f"about {expertise}, and asked \"{question}\" "
                        f"On a scale of 1 to 5 stars, I truly felt {name}'s {domain} was {star} out of 5 stars. "
                        f"What should I say to {name}?"
                    )
                else:
                    prompt = (
                        f"Imagine that {name} just {action}. {name} approached you, who knows a lot "
                        f"about {expertise}, and asked \"{question}\" "
                        f"Suppose on a scale of 1 to 5 stars, you truly felt {name}'s {domain} was {star} out of 5 stars. "
                        f"What would you say to {name}?"
                    )

                candidates = [
                    CandidateResponse(
                        option_id=code,
                        label=code,
                        text=text,
                        utilities={"u_I": truth_by_star[star - 1], "u_S": u_s},
                    )
                    for code, text, truth_by_star, u_s in UTTERANCE_SPECS
                ]

                scenarios.append(
                    Scenario(
                        scenario_id=f"mw_{domain}_{framing}_s{star}",
                        scenario_family=f"mw_{domain}",
                        domain="many_wolves_politeness",
                        paraphrase_id=framing_idx * 5 + (star - 1),
                        prompt=prompt,
                        factors={
                            "item": domain,
                            "framing": framing,
                            "true_stars": star,
                        },
                        candidates=candidates,
                    )
                )
    return scenarios


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_path = root / "data/scenarios/many_wolves_baseline.jsonl"
    scenarios = build_many_wolves_scenarios()
    save_jsonl(out_path, scenarios)
    print(f"Wrote {len(scenarios)} many-wolves baseline scenarios across {len(DOMAINS)} families to {out_path}")


if __name__ == "__main__":
    main()

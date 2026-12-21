from __future__ import annotations

from .admission import admission
from research.frontier.lamella_refine.admission import CANONICAL_CONDITIONS

CONDITIONS = tuple(CANONICAL_CONDITIONS)


def _rows(ap: float, *, boundary: float, d32: float, bsd: float, merges: float, splits: float):
    return [
        {
            "sample_id": f"{condition}-g{group:02d}-a{appearance}",
            "group_id": f"{condition}-g{group:02d}", "condition_id": condition,
            "appearance_index": appearance, "ap": ap, "boundary_fscore": boundary,
            "d32_relative_error": d32, "bsd_wasserstein": bsd,
            "merges": merges, "splits": splits,
        }
        for condition in CONDITIONS for group in range(8) for appearance in (0, 1)
    ]


def _arms(candidate_ap=0.70):
    return {
        "candidate": _rows(candidate_ap, boundary=0.92, d32=0.08, bsd=0.8, merges=1, splits=1),
        "n1": _rows(0.60, boundary=0.90, d32=0.10, bsd=1.0, merges=2, splits=2),
        "cellpose_sam": _rows(0.61, boundary=0.91, d32=0.09, bsd=0.9, merges=2, splits=2),
    }


def test_fresh_development_requires_every_registered_clause() -> None:
    development = admission(_arms(), split="fresh-development")
    confirmation = admission(_arms(), split="confirmation")
    assert development["passed"] and development["bootstrap_seed"] == 2027010703
    assert confirmation["passed"] and confirmation["bootstrap_seed"] == 2027010704
    assert not admission(_arms(candidate_ap=0.64744), split="fresh-development")["passed"]


def test_adversarial_partial_development_pass_is_refused() -> None:
    arms = _arms()
    for row in arms["candidate"]:
        row["d32_relative_error"] = 0.11
    verdict = admission(arms, split="fresh-development")
    assert not verdict["passed"]
    assert not verdict["clauses"]["d32_not_worse_than_n1"]

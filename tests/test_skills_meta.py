"""Tests for jobfeed.skills_meta (effort-vs-chance table)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from jobfeed.skills_meta import (
    SKILL_META,
    effort_vs_chance,
    rank_missing_skills,
    verdict_for,
)

ONTOLOGY = Path(__file__).resolve().parent.parent / "data" / "skill_ontology.json"


def _ontology_names() -> list[str]:
    with open(ONTOLOGY, encoding="utf-8") as f:
        return [s["name"] for s in json.load(f)["skills"]]


def test_every_ontology_skill_has_meta():
    missing = [n for n in _ontology_names() if n not in SKILL_META]
    assert missing == []


def test_meta_values_are_well_formed():
    for name, meta in SKILL_META.items():
        assert isinstance(meta["effort_weeks"], int) and meta["effort_weeks"] > 0, name
        assert meta["demand"] in {"High", "Medium", "Low"}, name


def test_seed_values():
    assert SKILL_META["React"] == {"effort_weeks": 2, "demand": "High"}
    assert SKILL_META["Kubernetes"] == {"effort_weeks": 12, "demand": "High"}
    assert SKILL_META["Rust"] == {"effort_weeks": 24, "demand": "Low"}


@pytest.mark.parametrize(
    "effort,demand,expected",
    [
        (2, "High", "Quick win"),
        (3, "High", "Quick win"),
        (4, "High", "Worth it"),
        (8, "High", "Worth it"),
        (12, "High", "Worth it"),
        (3, "Medium", "Quick win"),
        (4, "Medium", "Worth it if relevant"),
        (8, "Medium", "Worth it if relevant"),
        (9, "Medium", "Skip for now"),
        (3, "Low", "Nice to have"),
        (4, "Low", "Skip for now"),
        (24, "Low", "Skip for now"),
    ],
)
def test_verdict_matrix(effort, demand, expected):
    assert verdict_for(effort, demand) == expected


def test_lookup_is_case_insensitive_and_alias_aware():
    assert effort_vs_chance("react")["skill"] == "React"
    assert effort_vs_chance("KUBERNETES")["effort_weeks"] == 12
    assert effort_vs_chance("k8s")["skill"] == "Kubernetes"
    assert effort_vs_chance("golang")["skill"] == "Go"


def test_unknown_skill_defaults():
    card = effort_vs_chance("Quantum Basket Weaving")
    assert card == {
        "skill": "Quantum Basket Weaving",
        "effort_weeks": 4,
        "demand": "Medium",
        "verdict": "Worth it if relevant",
        "estimated": True,
    }
    assert effort_vs_chance("React")["estimated"] is False


def test_rank_missing_skills_quick_wins_first():
    cards = rank_missing_skills(["Rust", "Kubernetes", "React", "Docker"])
    verdicts = [c["verdict"] for c in cards]
    assert verdicts[0] == "Quick win"
    assert {c["skill"] for c in cards[:2]} == {"React", "Docker"}
    assert cards[-1]["skill"] == "Rust"
    assert rank_missing_skills([]) == []

"""Effort-vs-chance metadata for every canonical skill in the ontology.

For each skill the table holds two numbers:

- ``effort_weeks``: a rough consensus estimate of how many weeks a student
  needs to learn the skill to a junior working level (part-time study next to
  coursework, building one small project with it).
- ``demand``: "High", "Medium" or "Low", a rough consensus estimate of how often
  the skill appears in early-career job postings.

These are hand-set estimates for a student learning the skill to a junior
working level. They are not measured, and they are not taken from any survey or
published dataset. They exist so the app can tell a student which missing skill
is worth learning first, and they should be read as a starting point, not as
fact.

Verdict matrix (effort is in weeks):

    demand  | effort < 4    | 4 <= effort <= 8        | effort > 8
    --------+---------------+-------------------------+--------------
    High    | Quick win     | Worth it                | Worth it
    Medium  | Quick win     | Worth it if relevant    | Skip for now
    Low     | Nice to have  | Skip for now            | Skip for now

A skill that is not in the table gets 4 weeks, Medium demand, and is flagged
``estimated=True``.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

DEFAULT_EFFORT_WEEKS = 4
DEFAULT_DEMAND = "Medium"

VERDICT_QUICK_WIN = "Quick win"
VERDICT_WORTH_IT = "Worth it"
VERDICT_WORTH_IF_RELEVANT = "Worth it if relevant"
VERDICT_NICE_TO_HAVE = "Nice to have"
VERDICT_SKIP = "Skip for now"

# Order used to sort a job's missing skills: quick wins first.
VERDICT_ORDER: Dict[str, int] = {
    VERDICT_QUICK_WIN: 0,
    VERDICT_WORTH_IT: 1,
    VERDICT_WORTH_IF_RELEVANT: 2,
    VERDICT_NICE_TO_HAVE: 3,
    VERDICT_SKIP: 4,
}
_DEMAND_ORDER: Dict[str, int] = {"High": 0, "Medium": 1, "Low": 2}


def _m(effort_weeks: int, demand: str) -> Dict[str, object]:
    return {"effort_weeks": effort_weeks, "demand": demand}


# Canonical skill name -> {"effort_weeks": int, "demand": "High"|"Medium"|"Low"}.
# Keys match the "name" field in data/skill_ontology.json exactly.
SKILL_META: Dict[str, Dict[str, object]] = {
    # programming_language
    "Python": _m(6, "High"),
    "Java": _m(8, "High"),
    "JavaScript": _m(6, "High"),
    "TypeScript": _m(3, "High"),
    "C": _m(8, "Medium"),
    "C++": _m(12, "Medium"),
    "C#": _m(8, "Medium"),
    "Go": _m(6, "Medium"),
    "Bash": _m(2, "Medium"),
    "SQL": _m(3, "High"),
    # web
    "HTML": _m(1, "High"),
    "CSS": _m(2, "High"),
    # frontend
    "React": _m(2, "High"),
    "Angular": _m(5, "Medium"),
    "Vue.js": _m(3, "Medium"),
    "Next.js": _m(2, "High"),
    "Redux": _m(1, "Medium"),
    "Tailwind CSS": _m(1, "Medium"),
    "Webpack": _m(2, "Low"),
    "Figma": _m(2, "Medium"),
    # mobile
    "React Native": _m(4, "Medium"),
    "Android": _m(10, "Medium"),
    "iOS": _m(10, "Medium"),
    "Flutter": _m(6, "Medium"),
    # backend
    "Node.js": _m(3, "High"),
    "Express.js": _m(2, "Medium"),
    "Django": _m(4, "Medium"),
    "Flask": _m(2, "Medium"),
    "FastAPI": _m(2, "Medium"),
    "Spring Boot": _m(6, "High"),
    "REST APIs": _m(2, "High"),
    "GraphQL": _m(2, "Medium"),
    "gRPC": _m(2, "Low"),
    "Microservices": _m(6, "Medium"),
    # database
    "PostgreSQL": _m(3, "High"),
    "MySQL": _m(2, "Medium"),
    "MongoDB": _m(2, "Medium"),
    "Redis": _m(1, "Medium"),
    "NoSQL": _m(2, "Medium"),
    "Snowflake": _m(3, "Medium"),
    "BigQuery": _m(2, "Medium"),
    # messaging
    "Apache Kafka": _m(4, "Medium"),
    "RabbitMQ": _m(2, "Low"),
    # cloud
    "AWS": _m(8, "High"),
    "Azure": _m(8, "Medium"),
    "GCP": _m(8, "Medium"),
    # devops
    "Docker": _m(2, "High"),
    "Kubernetes": _m(12, "High"),
    "Terraform": _m(4, "Medium"),
    "Jenkins": _m(2, "Low"),
    "GitHub Actions": _m(1, "Medium"),
    "CI/CD": _m(2, "High"),
    "Git": _m(1, "High"),
    "Linux": _m(4, "High"),
    # data
    "Pandas": _m(2, "High"),
    "NumPy": _m(1, "High"),
    "Apache Spark": _m(6, "Medium"),
    "Apache Airflow": _m(3, "Medium"),
    "ETL": _m(4, "Medium"),
    "Tableau": _m(2, "Medium"),
    "Power BI": _m(2, "High"),
    "Looker": _m(2, "Low"),
    "Excel": _m(1, "High"),
    "Google Analytics": _m(1, "Low"),
    "Data Visualization": _m(2, "Medium"),
    "Statistics": _m(8, "High"),
    "A/B Testing": _m(2, "Medium"),
    # ml_ai
    "Machine Learning": _m(12, "High"),
    "Deep Learning": _m(10, "Medium"),
    "Neural Networks": _m(6, "Medium"),
    "Natural Language Processing": _m(8, "Medium"),
    "Computer Vision": _m(8, "Medium"),
    "PyTorch": _m(4, "High"),
    "TensorFlow": _m(4, "Medium"),
    "scikit-learn": _m(2, "High"),
    "BERT": _m(2, "Low"),
    "CNN": _m(2, "Low"),
    "LLMs": _m(4, "High"),
    "RAG": _m(2, "High"),
    "MLOps": _m(8, "Medium"),
    "MLflow": _m(1, "Low"),
    "OpenCV": _m(2, "Low"),
    "YOLO": _m(2, "Low"),
    # embedded
    "Embedded Systems": _m(12, "Medium"),
    "Microcontrollers": _m(6, "Medium"),
    "RTOS": _m(6, "Low"),
    "Firmware Development": _m(10, "Medium"),
    "ARM": _m(6, "Low"),
    "PCB Design": _m(8, "Low"),
    "IoT": _m(6, "Medium"),
    # testing
    "pytest": _m(1, "Medium"),
    "Jest": _m(1, "Medium"),
    "Cypress": _m(2, "Low"),
    "Playwright": _m(2, "Medium"),
    "Unit Testing": _m(1, "High"),
    # fundamentals
    "Data Structures and Algorithms": _m(12, "High"),
    "Object-Oriented Programming": _m(4, "High"),
    "System Design": _m(8, "High"),
    "Distributed Systems": _m(12, "Medium"),
    # practices
    "Agile": _m(1, "Medium"),
    # Not in the ontology yet; kept as a reference point for niche skills.
    "Rust": _m(24, "Low"),
}

_LOOKUP: Dict[str, str] = {name.casefold(): name for name in SKILL_META}


def verdict_for(effort_weeks: int, demand: str) -> str:
    """Apply the verdict matrix from the module docstring.

    Args:
        effort_weeks: Estimated weeks to reach a junior working level.
        demand: "High", "Medium" or "Low" (anything else is treated as Medium).

    Returns:
        One of "Quick win", "Worth it", "Worth it if relevant",
        "Nice to have", "Skip for now".
    """
    if demand == "High":
        return VERDICT_QUICK_WIN if effort_weeks < 4 else VERDICT_WORTH_IT
    if demand == "Low":
        return VERDICT_NICE_TO_HAVE if effort_weeks < 4 else VERDICT_SKIP
    # Medium (and any unexpected value)
    if effort_weeks < 4:
        return VERDICT_QUICK_WIN
    if effort_weeks <= 8:
        return VERDICT_WORTH_IF_RELEVANT
    return VERDICT_SKIP


def _resolve(skill: str) -> Optional[str]:
    """Map a skill name or ontology alias to a SKILL_META key, case-insensitively."""
    if not skill or not skill.strip():
        return None
    key = skill.strip().casefold()
    if key in _LOOKUP:
        return _LOOKUP[key]
    try:
        from backend.matching.skill_extractor import get_default_extractor

        canonical = get_default_extractor().ontology.normalize(skill)
    except Exception:  # ontology unavailable: fall back to the plain lookup
        canonical = None
    if canonical is not None and canonical.casefold() in _LOOKUP:
        return _LOOKUP[canonical.casefold()]
    return None


def effort_vs_chance(skill: str) -> Dict[str, object]:
    """Return the effort-vs-chance card for one skill.

    Lookup is case-insensitive and understands ontology aliases
    ("k8s" -> Kubernetes, "reactjs" -> React).

    Returns:
        {"skill", "effort_weeks", "demand", "verdict", "estimated"}. "skill" is
        the canonical name when known, else the input as given. Unknown skills
        get 4 weeks, Medium demand and estimated=True.
    """
    name = _resolve(skill)
    if name is None:
        effort, demand, estimated = DEFAULT_EFFORT_WEEKS, DEFAULT_DEMAND, True
        display = (skill or "").strip()
    else:
        meta = SKILL_META[name]
        effort, demand, estimated = int(meta["effort_weeks"]), str(meta["demand"]), False
        display = name
    return {
        "skill": display,
        "effort_weeks": effort,
        "demand": demand,
        "verdict": verdict_for(effort, demand),
        "estimated": estimated,
    }


def rank_missing_skills(skills: Iterable[str]) -> List[Dict[str, object]]:
    """Build effort-vs-chance cards for missing skills, quick wins first.

    Sort key: verdict (Quick win, Worth it, Worth it if relevant, Nice to have,
    Skip for now), then fewer weeks, then higher demand, then name.
    """
    cards = [effort_vs_chance(s) for s in skills if s and str(s).strip()]
    cards.sort(
        key=lambda c: (
            VERDICT_ORDER.get(str(c["verdict"]), len(VERDICT_ORDER)),
            int(c["effort_weeks"]),
            _DEMAND_ORDER.get(str(c["demand"]), 1),
            str(c["skill"]).casefold(),
        )
    )
    return cards

"""Sort job postings into job-seeker categories for the category explorer.

The ranking funnel ranks technical roles only (its skill list is technical).
This module covers every sector a remote job seeker browses (customer service,
data entry, sales, writing, healthcare and so on) so the app can show live
counts per category and let a user browse any of them.

Rules, in order, first match wins:
    1. Title keywords (whole words, case-insensitive).
    2. The source's own sector hint (JobPosting.category: Remotive category,
       Arbeitnow tags, Jobicy industry), matched with the same keywords.
    3. "Other".

It is a keyword lookup, not a classifier, so it is fast and you can read why a
job landed where it did. It never changes the ranking.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class Category:
    slug: str
    name: str
    group: str
    technical: bool  # True: the skill-based ranker covers it
    pattern: re.Pattern


def _rx(*words: str) -> re.Pattern:
    return re.compile(r"\b(?:" + "|".join(words) + r")\b", re.IGNORECASE)


GROUPS = ("Tech and data", "Business", "Support and admin", "Creative and content", "Specialist")

# Order matters: specific categories come before broad ones ("Data Entry"
# before "Data Analyst", "Technical Support" before "Software Engineering").
CATEGORIES: tuple[Category, ...] = (
    Category("data-entry", "Data Entry", "Support and admin", False,
             _rx("data entry", "data[- ]entry", "typist", "typing", "data annotation", "data labell?ing", "annotator", "content (?:reviewer|moderator)", "content moderation")),
    Category("virtual-assistant", "Virtual Assistant", "Support and admin", False,
             _rx("virtual assistant", "executive assistant", "personal assistant", "va")),
    Category("admin", "Administrative", "Support and admin", False,
             _rx("administrative", "admin assistant", "office (?:assistant|manager|administrator)", "receptionist",
                 "secretary", "clerk", "back office", "admin & virtual assistance", "office")),
    Category("customer-service", "Customer Service", "Support and admin", False,
             _rx("customer service", "customer support", "customer success", "customer care", "customer experience",
                 "call center", "call centre", "chat support", "live chat", "client support", "helpdesk agent",
                 "support specialist", "support agent", "support representative", "passenger services",
                 "customer support & success")),
    Category("tech-support", "IT and Technical Support", "Tech and data", True,
             _rx("technical support", "it support", "help ?desk", "service desk", "desktop support",
                 "support engineer", "system administrator", "sysadmin", "it administrator",
                 "system and network administration", "it specialist")),
    Category("cybersecurity", "Cybersecurity", "Tech and data", True,
             _rx("security", "cyber ?security", "soc analyst", "penetration", "pentest", "infosec", "cybersecurity")),
    Category("devops", "DevOps and Cloud", "Tech and data", True,
             _rx("devops", "sre", "site reliability", "cloud engineer", "platform engineer", "infrastructure",
                 "kubernetes", "devops & infrastructure")),
    Category("data-science", "Data Science and AI", "Tech and data", True,
             _rx("data scientist", "data science", "machine learning", "ml engineer", "ml", "ai engineer",
                 "ai", "deep learning", "computer vision", "nlp", "llm", "research engineer", "data science & analytics")),
    Category("data-analyst", "Data Analyst", "Tech and data", True,
             _rx("data analyst", "business intelligence", "bi analyst", "analytics", "data engineer", "etl",
                 "sql developer", "database", "data and analytics", "reporting analyst")),
    Category("qa", "QA and Testing", "Tech and data", True,
             _rx("qa", "quality assurance", "test engineer", "tester", "sdet", "test automation")),
    Category("embedded", "Embedded and Hardware", "Tech and data", True,
             _rx("embedded", "firmware", "hardware", "fpga", "pcb", "electronics", "rf", "signal processing",
                 "vlsi", "asic", "iot")),
    Category("mobile", "Mobile Development", "Tech and data", True,
             _rx("ios", "android", "mobile developer", "mobile engineer", "flutter", "react native", "swift", "kotlin")),
    Category("frontend", "Frontend and Web", "Tech and data", True,
             _rx("frontend", "front[- ]end", "web developer", "react", "angular", "vue", "javascript", "wordpress",
                 "shopify developer", "ui developer")),
    Category("software", "Software Engineering", "Tech and data", True,
             _rx("software", "developer", "engineer", "engineering", "backend", "back[- ]end", "full[- ]?stack",
                 "programmer", "python", "java", "golang", "\\.net", "c\\+\\+", "development", "software development",
                 "software engineering", "r&d")),
    Category("ui-ux", "UI and UX Design", "Creative and content", False,
             _rx("ux", "ui", "ui/ux", "ux/ui", "product designer", "interaction designer", "user experience",
                 "user research", "product design")),
    Category("graphic-design", "Graphic Design", "Creative and content", False,
             _rx("graphic designer", "graphic design", "illustrator", "visual designer", "brand designer",
                 "creative designer", "motion designer", "designer", "grafikdesigner", "mediengestalter", "creative & design", "design")),
    Category("video", "Video and Media", "Creative and content", False,
             _rx("video editor", "video editing", "videographer", "animator", "content creator", "youtube",
                 "podcast", "media producer")),
    Category("social-media", "Social Media", "Creative and content", False,
             _rx("social media", "community manager", "tiktok", "instagram", "influencer", "social media manager")),
    Category("writing", "Writing and Editing", "Creative and content", False,
             _rx("writer", "writing", "copywriter", "copywriting", "content writer", "editor", "editing",
                 "proofread(?:er|ing)?", "technical writer", "journalist", "content & editorial", "blogger")),
    Category("translation", "Translation and Languages", "Creative and content", False,
             _rx("translator", "translation", "interpreter", "transcription", "transcriber", "localization",
                 "localisation", "linguist", "subtitl(?:er|ing)")),
    Category("marketing", "Marketing", "Business", False,
             _rx("marketing", "seo", "sem", "ppc", "growth", "content marketing", "email marketing", "brand",
                 "performance marketing", "digital marketing", "online marketing", "marketing assistant",
                 "marketing & sales")),
    Category("sales", "Sales", "Business", False,
             _rx("sales", "account executive", "business development", "sdr", "bdr", "account manager",
                 "inside sales", "closer", "lead generation", "partnerships", "commercial", "presales", "pre-sales", "verk[aä]ufer(?:in)?", "stores")),
    Category("product", "Product Management", "Business", False,
             _rx("product manager", "product owner", "product management", "product lead", "product & operations",
                 "product")),
    Category("project", "Project Management", "Business", False,
             _rx("project manager", "program manager", "project coordinator", "scrum master", "delivery manager",
                 "project & program management", "project management", "projektleiter", "pmo")),
    Category("operations", "Operations", "Business", False,
             _rx("operations", "ops manager", "logistics", "supply chain", "procurement", "purchasing",
                 "fulfillment", "fulfilment", "dispatcher")),
    Category("finance", "Finance and Accounting", "Business", False,
             _rx("finance", "financial", "accountant", "accounting", "bookkeeper", "bookkeeping", "payroll",
                 "controller", "audit(?:or)?", "tax", "billing", "accounts payable", "accounts receivable",
                 "finance & accounting", "controlling", "credit", "banking", "private banking")),
    Category("hr", "HR and Recruiting", "Business", False,
             _rx("hr", "human resources", "recruiter", "recruiting", "recruitment", "talent acquisition",
                 "people partner", "people operations", "sourcer", "personnel specialist",
                 "recruitment and selection")),
    Category("consulting", "Consulting and Strategy", "Business", False,
             _rx("consultant", "consulting", "strategy", "strategist", "business analyst", "advisor")),
    Category("legal", "Legal and Compliance", "Specialist", False,
             _rx("legal", "lawyer", "attorney", "paralegal", "compliance", "counsel", "regulatory", "contracts",
                 "legal & compliance")),
    Category("healthcare", "Healthcare and Medical", "Specialist", False,
             _rx("nurse", "nursing", "rn", "medical", "clinical", "healthcare", "health", "physician", "therapist",
                 "pharmacist", "pharmacy", "dental", "care coordinator", "healthcare & medical")),
    Category("education", "Education and Tutoring", "Specialist", False,
             _rx("teacher", "teaching", "tutor", "tutoring", "instructor", "trainer", "training", "curriculum",
                 "education", "e-learning", "academic", "lecturer", "education & e-learning")),
    Category("hospitality", "Travel and Hospitality", "Specialist", False,
             _rx("travel", "hospitality", "hotel", "tourism", "travel agent", "reservations", "airline")),
    Category("nonprofit", "Nonprofit and Public Sector", "Specialist", False,
             _rx("nonprofit", "non-profit", "ngo", "fundraising", "grant", "public health", "government",
                 "policy")),
)

OTHER = Category("other", "Other", "Specialist", False, re.compile(r"(?!x)x"))
BY_SLUG = {c.slug: c for c in CATEGORIES + (OTHER,)}
BY_NAME = {c.name: c for c in CATEGORIES + (OTHER,)}
TECH_SLUGS = frozenset(c.slug for c in CATEGORIES if c.technical)


def _field(job: Any, name: str) -> str:
    value = job.get(name) if isinstance(job, dict) else getattr(job, name, "")
    return "" if value is None else str(value)


def categorize(job: Any) -> Category:
    """Return the Category for one job (a JobPosting or a dict)."""
    title = _field(job, "title")
    for cat in CATEGORIES:
        if cat.pattern.search(title):
            return cat
    hint = _field(job, "category")
    if hint:
        for cat in CATEGORIES:
            if cat.pattern.search(hint):
                return cat
    return OTHER


def category_counts(jobs: Iterable[Any]) -> dict[str, int]:
    """Count jobs per category slug. Every category appears, zeros included."""
    counts = {c.slug: 0 for c in CATEGORIES}
    counts[OTHER.slug] = 0
    for job in jobs:
        counts[categorize(job).slug] += 1
    return counts


def jobs_in(jobs: Iterable[Any], slugs: Iterable[str]) -> list[Any]:
    """Jobs whose category is one of slugs, in feed order."""
    wanted = set(slugs)
    return [j for j in jobs if categorize(j).slug in wanted]


def suggest_categories(resume_text: str, limit: int = 3) -> list[str]:
    """Guess the categories a resume fits, from keyword hits in its text.

    Used only to pre-fill the wizard. The user can change the choice.
    """
    text = resume_text or ""
    # The resume's header: name and title sit in the first few non-empty lines.
    head = " ".join([ln.strip()[:120] for ln in text.splitlines() if ln.strip()][:3])
    scores: list[tuple[int, int, str]] = []
    for order, cat in enumerate(CATEGORIES):
        hits = len(cat.pattern.findall(text))
        if hits:
            in_head = bool(cat.pattern.search(head))
            # Non-technical lanes share generic words with technical resumes
            # ("PCB design", "customer requirements"). Suggest one only when
            # the resume's own title names it or the text keeps coming back to it.
            if not cat.technical and not in_head and hits < 3:
                continue
            # A hit in the first lines (the resume's own title) counts extra.
            bonus = 3 if in_head else 0
            scores.append((hits + bonus, -order, cat.slug))
    scores.sort(reverse=True)
    return [slug for _, _, slug in scores[:limit]]

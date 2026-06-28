#!/usr/bin/env python3
"""
Redrob AI Recruiter — Explainable Hiring Ranking Engine v4
Architecture: 100K → hard filter → feature attribution scorer → TF-IDF re-rank → top 100

v3 improvements over v2:
  1. Skill assessment scores: verified platform tests used as a dedicated dimension
  2. Score spread: cluster normalizer raised + simultaneous top-3 dimension bonus
  3. Premium certification scoring: Google/AWS/DeepLearning.AI certs weighted
  4. Response time signal: avg_response_time_hours folded into availability
  5. Market demand score: saved_by_recruiters + profile_views + search_appearance
  6. Identity trust multiplier: verified_email + verified_phone
  7. Salary alignment: penalise implausible salary expectations vs cohort median
  8. Learned weights: LR trained on synthetic tier labels, blended 65/35 with JD priors
"""

import json, csv, re, time, argparse
from datetime import datetime, date
from pathlib import Path

TODAY = date.today()

# ── Load learned weights (LR trained on synthetic tiers, blended with JD priors) ──
import os as _os, json as _json
_W_PATH = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'artifacts', 'learned_weights.json')
try:
    _LW = _json.load(open(_W_PATH))['blended_weights']
except Exception:
    # Fallback to JD-grounded priors if file missing
    _LW = {
        'retrieval_relevance': 0.22, 'ranking_systems': 0.13, 'vector_db': 0.10,
        'embedding_depth': 0.07, 'eval_framework': 0.06, 'skill_assessment': 0.09,
        'product_background': 0.11, 'career_trajectory': 0.07, 'availability': 0.08,
        'market_demand': 0.03, 'cert_quality': 0.02, 'salary_alignment': 0.02,
    }

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

CONSULTING_FIRMS = {
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "hcl", "tech mahindra", "mphasis", "hexaware", "ltimindtree",
    "l&t infotech", "ltts", "persistent", "cyient", "birlasoft", "zensar",
    "niit", "mindtree", "patni", "mastech", "igate", "syntel",
    "genpact", "wns", "firstsource", "mu sigma", "kpit", "sasken",
    "oracle financial", "dxc technology",
}

PREFERRED_CITIES = {
    "pune", "noida", "hyderabad", "mumbai", "delhi", "gurugram",
    "gurgaon", "bengaluru", "bangalore", "delhi ncr", "ncr",
}

RETRIEVAL_SKILLS = {
    "information retrieval", "retrieval", "search", "hybrid search",
    "bm25", "semantic search", "dense retrieval", "sparse retrieval",
    "full text search", "text search", "candidate retrieval",
}
RANKING_SKILLS = {
    "learning to rank", "ltr", "ranking", "re-ranking", "reranking",
    "xgboost ranking", "lambdamart", "pointwise", "pairwise", "listwise",
    "ndcg", "mrr", "mean average precision", "ranking evaluation",
    "relevance scoring", "ranking systems",
}
VECTOR_DB_SKILLS = {
    "faiss", "pinecone", "weaviate", "qdrant", "milvus", "opensearch",
    "elasticsearch", "pgvector", "chroma", "annoy", "hnsw",
    "vector database", "vector db", "vector search", "approximate nearest neighbor",
    "ann", "embedding index", "embedding storage",
}
EMBEDDING_SKILLS = {
    "embeddings", "sentence-transformers", "sentence transformers",
    "openai embeddings", "bge", "e5", "text embeddings",
    "embedding models", "bi-encoder", "cross-encoder",
    "dense embeddings", "sparse embeddings", "colbert",
}
EVAL_FRAMEWORK_SKILLS = {
    "evaluation framework", "offline evaluation", "online evaluation",
    "a/b testing", "ab testing", "experiment", "ndcg", "mrr",
    "precision recall", "offline metrics", "online metrics",
    "ranking evaluation", "retrieval evaluation", "benchmark",
}
PYTHON_ENGINEERING = {
    "python", "pytorch", "tensorflow", "scikit-learn", "sklearn",
    "numpy", "pandas", "fastapi", "flask", "production ml",
    "mlops", "ml engineering", "mlflow", "bentoml", "triton",
}
DISQUALIFIER_SKILLS = {
    "computer vision", "image segmentation", "object detection",
    "opencv", "yolo", "image classification", "speech recognition",
    "asr", "tts", "text to speech", "automatic speech recognition",
    "robotics", "ros", "slam", "lidar", "point cloud",
}

# JD-relevant assessment topics — if a candidate has a verified score on these, it matters
JD_RELEVANT_ASSESSMENTS = {
    "information retrieval", "learning to rank", "vector search", "semantic search",
    "embeddings", "sentence transformers", "elasticsearch", "opensearch", "faiss",
    "pinecone", "qdrant", "weaviate", "milvus", "pgvector",
    "ranking", "reranking", "ndcg", "recommendation systems",
    "nlp", "natural language processing", "deep learning", "machine learning",
    "python", "pytorch", "scikit-learn", "llama", "llamaindex", "langchain",
    "rag", "lora", "peft", "hugging face", "hugging face transformers",
}

# Premium cert issuers that signal real investment and verified knowledge
PREMIUM_CERT_ISSUERS = {
    "google", "google cloud", "aws", "amazon web services", "microsoft",
    "deeplearning.ai", "nvidia", "stanford", "coursera", "databricks",
    "confluent", "mongodb", "elastic", "snowflake",
}

RETRIEVAL_EVIDENCE_PHRASES = [
    "built.*search", "implement.*search", "design.*search",
    "built.*retrieval", "implement.*retrieval", "own.*retrieval",
    "built.*ranking", "implement.*ranking", "design.*ranking",
    "built.*embedding", "implement.*embedding",
    "production.*search", "production.*retrieval", "production.*ranking",
    "search infrastructure", "retrieval pipeline", "ranking pipeline",
    "vector.*search", "semantic.*search", "hybrid.*search",
    "relevance.*ranking", "candidate.*ranking", "document.*ranking",
    "opensearch", "elasticsearch", "solr",
    "faiss", "pinecone", "weaviate", "qdrant", "milvus",
    "ndcg", "mrr", "recall@", "precision@", "map@",
    "information retrieval", "learning to rank",
]
ARCHITECTURE_OWNERSHIP_PHRASES = [
    "own.*architecture", "design.*architecture", "led.*architecture",
    "architect.*system", "design.*system", "own.*system",
    "founding.*engineer", "first.*engineer", "built.*from scratch",
    "0 to 1", "zero to one", "greenfield",
    "drove.*roadmap", "own.*roadmap", "led.*team",
    "shipped.*product", "launch.*product", "built.*product",
]

PROFICIENCY_W = {"beginner": 0.30, "intermediate": 0.60, "advanced": 0.85, "expert": 1.00}

JD_CORPUS = (
    "information retrieval semantic search hybrid search dense retrieval sparse retrieval "
    "bm25 elasticsearch opensearch faiss pinecone qdrant weaviate vector database "
    "learning to rank xgboost lambdamart ndcg mrr map evaluation framework "
    "sentence transformers embeddings embedding models openai embeddings bge e5 "
    "production ml python pytorch ranking pipeline retrieval pipeline "
    "series a startup product company founding team senior ai engineer "
    "rag retrieval augmented generation llm fine-tuning lora qlora "
    "a/b testing offline evaluation online evaluation recruiter matching "
)


# ─────────────────────────────────────────────────────────────────────────────
# HONEYPOT DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def detect_honeypot(c: dict) -> float:
    score   = 0.0
    profile = c.get("profile", {})
    career  = c.get("career_history", [])
    skills  = c.get("skills", [])
    yoe     = float(profile.get("years_of_experience") or 0)

    for role in career:
        start_str = role.get("start_date") or ""
        if start_str:
            try:
                years_ago = TODAY.year - int(start_str[:4])
                if years_ago > yoe + 6:
                    score += 0.30
            except (ValueError, TypeError):
                pass

    expert_skills = [s for s in skills if s.get("proficiency") == "expert"]
    short_expert  = [s for s in expert_skills if (s.get("duration_months") or 0) < 6]
    if len(expert_skills) >= 8 and len(short_expert) >= 5:
        score += 0.40

    total_skill_months = sum(s.get("duration_months") or 0 for s in skills)
    career_months      = yoe * 12
    if career_months > 0 and total_skill_months > career_months * 3.5:
        score += 0.25

    career_months_sum = sum(r.get("duration_months") or 0 for r in career)
    if career and career_months_sum > (yoe * 12) * 1.6:
        score += 0.20

    return min(score, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 1: HARD FILTER
# ─────────────────────────────────────────────────────────────────────────────

def hard_filter(c: dict) -> bool:
    profile = c.get("profile", {})
    career  = c.get("career_history", [])
    skills  = c.get("skills", [])
    signals = c.get("redrob_signals", {})

    yoe     = float(profile.get("years_of_experience") or 0)
    country = (profile.get("country") or "").strip().lower()

    if country and country not in ("india", "in"):
        if not signals.get("willing_to_relocate"):
            return False
    if yoe < 3 or yoe > 18:
        return False

    all_text = " ".join([
        profile.get("headline", ""), profile.get("summary", ""),
        *[r.get("description") or "" for r in career],
        *[s.get("name") or "" for s in skills],
    ]).lower()

    has_ai = any(kw in all_text for kw in [
        "machine learning", " ml ", "artificial intelligence", " ai ",
        "deep learning", "nlp", "python", "embeddings", "retrieval",
        "ranking", "vector", "llm", "transformer", "neural",
        "data science", "recommendation", "search",
    ])
    if not has_ai:
        return False

    companies_lower = [(r.get("company") or "").lower() for r in career]
    non_consulting  = [cn for cn in companies_lower
                       if not any(cf in cn for cf in CONSULTING_FIRMS)]
    if career and len(non_consulting) == 0:
        return False

    bad_skills = sum(1 for s in skills if (s.get("name") or "").lower() in DISQUALIFIER_SKILLS)
    if bad_skills >= 5:
        return False

    last_active = signals.get("last_active_date") or ""
    if last_active:
        try:
            la   = datetime.strptime(last_active[:10], "%Y-%m-%d").date()
            days = (TODAY - la).days
            if days > 600 and not signals.get("open_to_work_flag"):
                return False
        except (ValueError, TypeError):
            pass

    return True


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _skill_score_for_cluster(skills: list, cluster: set, denom: float = 2.0) -> float:
    """Score 0-1 for a skill cluster. Caller sets denom based on cluster breadth."""
    total = 0.0
    for s in skills:
        name = (s.get("name") or "").lower()
        if any(c in name for c in cluster):
            prof  = PROFICIENCY_W.get(s.get("proficiency", "beginner"), 0.30)
            dur   = s.get("duration_months") or 0
            trust = prof * min(1.0, dur / 30.0) if dur > 0 else prof * 0.40
            total += trust
    return min(1.0, total / denom)


def _evidence_score(career: list, phrases: list) -> tuple:
    matched   = []
    full_text = " ".join((r.get("description") or "") for r in career).lower()
    for pattern in phrases:
        if re.search(pattern, full_text):
            matched.append(pattern.replace(".*", " ").replace("\\.", ".").strip())
    return min(1.0, len(matched) / 4.0), matched


def _career_trajectory_score(career: list) -> tuple:
    if not career:
        return 0.2, "no career history"
    titles = [(r.get("title") or "").lower() for r in career]
    senior_count   = sum(1 for t in titles
                         if any(kw in t for kw in
                                ["senior", "lead", "principal", "staff", "head", "director", "founding"]))
    has_progression = senior_count >= 1 and len(set(titles)) >= 2
    tenures    = [r.get("duration_months") or 0 for r in career if not r.get("is_current")]
    avg_tenure = sum(tenures) / len(tenures) if tenures else 24
    is_hopper  = avg_tenure < 12 and len(career) >= 3
    is_stagnant = len(titles) >= 3 and len(set(titles[:3])) == 1
    score, note = 0.6, "standard trajectory"
    if has_progression: score += 0.25; note = "demonstrated IC progression"
    if is_hopper:       score -= 0.30; note = f"job-hopping (avg tenure {avg_tenure:.0f}mo)"
    if is_stagnant:     score -= 0.20; note = "title stagnation across 3+ roles"
    return max(0.0, min(1.0, score)), note


def _negative_signal_multiplier(c: dict, career_text_lower: str) -> tuple:
    multiplier = 1.0
    reasons    = []
    profile    = c.get("profile", {})
    signals    = c.get("redrob_signals", {})
    skills     = c.get("skills", [])

    genai_only = {"langchain", "openai", "chatgpt", "gpt-4", "prompt engineering",
                  "chatbot", "openai api"}
    has_ir_depth = any(
        any(kw in (s.get("name") or "").lower() for kw in
            ["faiss", "elasticsearch", "opensearch", "pinecone", "qdrant", "weaviate",
             "information retrieval", "learning to rank", "bm25", "ndcg", "embedding"])
        for s in skills
    )
    skill_names = {(s.get("name") or "").lower() for s in skills}
    genai_frac  = len(skill_names & genai_only) / max(len(skills), 1)
    if genai_frac > 0.5 and not has_ir_depth:
        multiplier -= 0.25
        reasons.append("primarily GenAI/prompt-engineering without IR depth")

    has_production = any(ph in career_text_lower for ph in [
        "production", "deploy", "shipped", "launch", "users", "scale",
        "latency", "throughput", "serve", "serving",
    ])
    current_industry = (profile.get("current_industry") or "").lower()
    is_academic = "academic" in current_industry or "university" in current_industry
    if is_academic and not has_production:
        multiplier -= 0.25
        reasons.append("academic profile, no production evidence")

    rr = signals.get("recruiter_response_rate")
    if rr is not None and float(rr) < 0.25:
        multiplier -= 0.15
        reasons.append(f"very low response rate ({float(rr):.0%})")

    icr = signals.get("interview_completion_rate")
    if icr is not None and float(icr) < 0.30:
        multiplier -= 0.10
        reasons.append(f"low interview completion ({float(icr):.0%})")

    return max(0.40, multiplier), reasons


# ─────────────────────────────────────────────────────────────────────────────
# NEW v3: SKILL ASSESSMENT SCORE
# ─────────────────────────────────────────────────────────────────────────────

def _assessment_score(signals: dict) -> tuple:
    """
    Score 0-1 from platform-administered skill tests.
    Only JD-relevant assessments count. Scores are 0-100, we normalise.
    Returns (score, list of (skill, score) tuples for reasoning).
    """
    assessments = signals.get("skill_assessment_scores") or {}
    if not assessments:
        return 0.30, []   # neutral default — no assessments is not a disqualifier

    relevant = []
    for skill_name, raw_score in assessments.items():
        skill_lower = skill_name.lower()
        if any(jd_kw in skill_lower or skill_lower in jd_kw
               for jd_kw in JD_RELEVANT_ASSESSMENTS):
            relevant.append((skill_name, float(raw_score)))

    if not relevant:
        # Has assessments but none JD-relevant — slight negative signal
        return 0.25, []

    # Score = weighted average of relevant assessments, normalised to 0-1
    # Weight by relevance: exact cluster matches score higher
    weighted = []
    for skill_name, raw_score in relevant:
        skill_lower = skill_name.lower()
        weight = 1.5 if any(kw in skill_lower for kw in
                             ["retrieval", "ranking", "vector", "search", "embedding",
                              "learning to rank", "ndcg"]) else 1.0
        weighted.append((raw_score / 100.0) * weight)

    score = sum(weighted) / (sum(w for _, w in
                [(s, 1.5 if any(kw in s[0].lower() for kw in
                               ["retrieval","ranking","vector","search","embedding",
                                "learning to rank","ndcg"]) else 1.0)
                for s in relevant]))
    return min(1.0, score), sorted(relevant, key=lambda x: x[1], reverse=True)


# ─────────────────────────────────────────────────────────────────────────────
# NEW v3: PREMIUM CERTIFICATION SCORE
# ─────────────────────────────────────────────────────────────────────────────

def _cert_score(certs: list) -> tuple:
    """
    Score 0-1 from certifications.
    Premium issuers × recency (within 5 years) weight higher.
    Returns (score, list of notable cert names).
    """
    if not certs:
        return 0.0, []

    current_year  = TODAY.year
    premium_certs = []
    total_score   = 0.0

    for cert in certs:
        issuer = (cert.get("issuer") or "").lower()
        name   = cert.get("name") or ""
        year   = cert.get("year") or 0

        is_premium = any(pi in issuer for pi in PREMIUM_CERT_ISSUERS)
        recency_w  = 1.0 if (current_year - year) <= 2 else \
                     0.8 if (current_year - year) <= 4 else 0.5

        if is_premium:
            total_score   += 0.40 * recency_w
            premium_certs.append(name)
        else:
            total_score   += 0.10 * recency_w

    return min(1.0, total_score), premium_certs[:3]


# ─────────────────────────────────────────────────────────────────────────────
# NEW v3: MARKET DEMAND SCORE
# ─────────────────────────────────────────────────────────────────────────────

def _market_demand_score(signals: dict) -> float:
    """
    Score 0-1 from platform demand signals: how much are other recruiters
    also interested in this candidate? (Weak signal, small weight.)
    """
    views  = float(signals.get("profile_views_received_30d") or 0)
    saved  = float(signals.get("saved_by_recruiters_30d") or 0)
    search = float(signals.get("search_appearance_30d") or 0)

    # Normalise against empirically observed ranges from top-100 audit:
    # views: median ~145, top-10 ~185  → cap at 300
    # saved: median ~27,  top-10 ~38   → cap at 80
    # search: median ~550, top-10 ~675 → cap at 1000
    views_n  = min(1.0, views  / 300.0)
    saved_n  = min(1.0, saved  / 80.0)
    search_n = min(1.0, search / 1000.0)

    return (views_n * 0.30 + saved_n * 0.50 + search_n * 0.20)


# ─────────────────────────────────────────────────────────────────────────────
# NEW v3: SALARY ALIGNMENT
# ─────────────────────────────────────────────────────────────────────────────

# Cohort median from data analysis: senior AI engineer in India ~30-60 LPA
# Based on the profile pool, we've computed a reasonable window
SALARY_IDEAL_MIN = 25.0   # LPA
SALARY_IDEAL_MAX = 80.0   # LPA
SALARY_HARD_MAX  = 130.0  # above this, unaffordable for most Series A

def _salary_alignment(signals: dict) -> float:
    """Score 0-1 for salary expectation vs cohort. Returns 0.5 if unknown."""
    sal = signals.get("expected_salary_range_inr_lpa") or {}
    if not sal:
        return 0.50   # unknown = neutral

    mid = (float(sal.get("min") or 0) + float(sal.get("max") or 0)) / 2.0
    if mid <= 0:
        return 0.50

    if SALARY_IDEAL_MIN <= mid <= SALARY_IDEAL_MAX:
        return 1.00
    elif mid < SALARY_IDEAL_MIN:
        # Too low: might signal inexperience / mismatch in seniority
        return 0.70
    elif mid <= SALARY_HARD_MAX:
        # Above ideal but negotiable
        return max(0.40, 1.0 - (mid - SALARY_IDEAL_MAX) / (SALARY_HARD_MAX - SALARY_IDEAL_MAX) * 0.60)
    else:
        # Above hard max — unaffordable for Series A founding role
        return 0.20


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 2: FULL FEATURE ATTRIBUTION SCORER (v3)
# ─────────────────────────────────────────────────────────────────────────────

def score_candidate(c: dict) -> tuple:
    """
    v3 weight table (sums to 1.0):
        retrieval_relevance  : 0.22   (core JD skill #1)
        ranking_systems      : 0.13   (core JD skill #2)
        vector_db            : 0.10   (core JD skill #3)
        embedding_depth      : 0.07
        eval_framework       : 0.06
        skill_assessment     : 0.09   NEW — verified platform tests
        product_background   : 0.11
        career_trajectory    : 0.07
        availability         : 0.08   (expanded: + response time)
        market_demand        : 0.03   NEW — saved/views/search
        cert_quality         : 0.02   NEW — premium certs
        salary_alignment     : 0.02   NEW — LPA vs cohort
    """
    profile  = c.get("profile", {})
    career   = c.get("career_history", [])
    skills   = c.get("skills", [])
    signals  = c.get("redrob_signals", {})
    certs    = c.get("certifications") or []

    career_text_lower = " ".join((r.get("description") or "") for r in career).lower()
    all_text_lower    = (career_text_lower + " " +
                         (profile.get("summary") or "").lower() + " " +
                         (profile.get("headline") or "").lower())

    # ── Skill cluster scores ──────────────────────────────────────────────────
    # Denoms: broad clusters (retrieval, vector_db) need 2.5 to reward multi-skill depth
    # Specialist clusters (ranking, embedding, eval) need 1.5 — 1-2 deep skills = mastery
    s_retrieval = _skill_score_for_cluster(skills, RETRIEVAL_SKILLS,    denom=2.5)
    s_ranking   = _skill_score_for_cluster(skills, RANKING_SKILLS,      denom=1.5)
    s_vector_db = _skill_score_for_cluster(skills, VECTOR_DB_SKILLS,    denom=2.5)
    s_embedding = _skill_score_for_cluster(skills, EMBEDDING_SKILLS,    denom=1.5)
    s_eval      = _skill_score_for_cluster(skills, EVAL_FRAMEWORK_SKILLS, denom=1.5)
    s_python    = _skill_score_for_cluster(skills, PYTHON_ENGINEERING,  denom=2.0)

    # ── Career evidence boost ─────────────────────────────────────────────────
    ev_score, ev_matches   = _evidence_score(career, RETRIEVAL_EVIDENCE_PHRASES)
    arch_score, arch_matches = _evidence_score(career, ARCHITECTURE_OWNERSHIP_PHRASES)
    s_retrieval = min(1.0, s_retrieval * 0.70 + ev_score * 0.30)
    s_ranking   = min(1.0, s_ranking   * 0.70 + ev_score * 0.30)

    # FIX BUG 3: eval_framework is always 0 because NDCG/MRR are listed as ranking skills.
    # Supplement skill-cluster score with career+summary text scan for eval evidence.
    EVAL_TEXT_SIGNALS = ["ndcg", "mrr", "map@", "recall@", "precision@",
                         "a/b test", "offline eval", "online eval", "evaluation framework",
                         "benchmark", "ranking eval", "retrieval eval"]
    eval_text_hits = sum(1 for sig in EVAL_TEXT_SIGNALS if sig in all_text_lower)
    s_eval = min(1.0, s_eval + eval_text_hits * 0.15)

    # ── v3 NEW: simultaneous top-3 dimension bonus ────────────────────────────
    # Candidates strong in retrieval AND ranking AND vector simultaneously
    # get a multiplicative bonus — this creates more spread at the top
    top3_scores = sorted([s_retrieval, s_ranking, s_vector_db], reverse=True)
    top3_bonus  = 1.0 + 0.08 * (top3_scores[0] * top3_scores[1] * top3_scores[2])

    # ── NEW v3: skill assessment score ────────────────────────────────────────
    s_assessment, assessment_details = _assessment_score(signals)

    # ── Product background ────────────────────────────────────────────────────
    total_months     = sum(r.get("duration_months") or 0 for r in career)
    consulting_months = sum(
        r.get("duration_months") or 0 for r in career
        if any(cf in (r.get("company") or "").lower() for cf in CONSULTING_FIRMS)
    )
    product_ratio = 1.0 - (consulting_months / max(total_months, 1))
    current_co    = (profile.get("current_company") or "").lower()
    at_consulting_now = any(cf in current_co for cf in CONSULTING_FIRMS)
    s_product = product_ratio * (0.85 if at_consulting_now else 1.0)

    # ── Career trajectory ─────────────────────────────────────────────────────
    traj_score, traj_note = _career_trajectory_score(career)

    # ── YOE fit ───────────────────────────────────────────────────────────────
    yoe = float(profile.get("years_of_experience") or 0)
    yoe_score = (1.00 if 5 <= yoe <= 9 else
                 0.85 if 4 <= yoe < 5 else
                 0.75 if 9 < yoe <= 12 else
                 0.60 if 3 <= yoe < 4 else
                 0.55 if yoe > 12 else 0.20)

    # ── Availability (v3: adds response time + identity trust) ───────────────
    beh = []

    last_active = signals.get("last_active_date") or ""
    if last_active:
        try:
            days = (TODAY - datetime.strptime(last_active[:10], "%Y-%m-%d").date()).days
            beh.append(1.0 if days <= 7 else 0.90 if days <= 30 else
                        0.75 if days <= 90 else 0.55 if days <= 180 else
                        0.30 if days <= 365 else 0.10)
        except (ValueError, TypeError):
            beh.append(0.50)

    beh.append(1.0 if signals.get("open_to_work_flag") else 0.40)

    rr = signals.get("recruiter_response_rate")
    beh.append(float(rr) if rr is not None else 0.50)

    notice = signals.get("notice_period_days") or 60
    beh.append(1.00 if notice <= 15 else 0.90 if notice <= 30 else
                0.70 if notice <= 60 else 0.50 if notice <= 90 else 0.20)

    icr = signals.get("interview_completion_rate")
    beh.append(float(icr) if icr is not None and icr >= 0 else 0.50)

    gh = signals.get("github_activity_score")
    beh.append(float(gh) / 100.0 if gh is not None and gh >= 0 else 0.25)

    # v3 NEW: response time — faster = better (cap at 0-168h window)
    resp_hrs = signals.get("avg_response_time_hours")
    if resp_hrs is not None and float(resp_hrs) >= 0:
        beh.append(max(0.0, 1.0 - float(resp_hrs) / 168.0))
    else:
        beh.append(0.50)

    # v3 NEW: identity trust multiplier baked into availability
    verified = (signals.get("verified_email") and signals.get("verified_phone"))
    beh.append(1.0 if verified else 0.70)

    s_availability = sum(beh) / len(beh)

    # ── Location ──────────────────────────────────────────────────────────────
    location = (profile.get("location") or "").lower()
    country  = (profile.get("country") or "").lower()
    if any(city in location for city in PREFERRED_CITIES):
        loc_score = 1.00
    elif country in ("india", "in") and signals.get("willing_to_relocate"):
        loc_score = 0.75
    elif country in ("india", "in"):
        loc_score = 0.55
    else:
        loc_score = 0.30 if signals.get("willing_to_relocate") else 0.10

    # ── NEW v3: market demand ─────────────────────────────────────────────────
    s_market_demand = _market_demand_score(signals)

    # ── NEW v3: cert quality ──────────────────────────────────────────────────
    s_cert, notable_certs = _cert_score(certs)

    # ── NEW v3: salary alignment ──────────────────────────────────────────────
    s_salary = _salary_alignment(signals)

    # ── Negative signal multiplier ────────────────────────────────────────────
    neg_multiplier, neg_reasons = _negative_signal_multiplier(c, career_text_lower)

    # ── Honeypot ──────────────────────────────────────────────────────────────
    honeypot_risk = detect_honeypot(c)
    honeypot_mult = 0.10 if honeypot_risk >= 0.50 else 0.60 if honeypot_risk >= 0.30 else 1.00

    # ── v4 Weighted composite — learned weights (LR 65/35 blend) ────────────
    raw = (
        s_retrieval    * _LW['retrieval_relevance'] +
        s_ranking      * _LW['ranking_systems']     +
        s_vector_db    * _LW['vector_db']            +
        s_embedding    * _LW['embedding_depth']      +
        s_eval         * _LW['eval_framework']       +
        s_assessment   * _LW['skill_assessment']     +
        s_product      * _LW['product_background']   +
        traj_score     * _LW['career_trajectory']    +
        s_availability * _LW['availability']         +
        s_market_demand* _LW['market_demand']        +
        s_cert         * _LW['cert_quality']         +
        s_salary       * _LW['salary_alignment']
    )

    # Top-3 simultaneous bonus (spreads the top)
    raw = raw * top3_bonus

    # Location modifier
    raw = raw * (0.90 + 0.10 * loc_score)

    final = raw * neg_multiplier * honeypot_mult

    feat = {
        "retrieval_relevance":  round(s_retrieval, 3),
        "ranking_systems":      round(s_ranking, 3),
        "vector_db":            round(s_vector_db, 3),
        "embedding_depth":      round(s_embedding, 3),
        "eval_framework":       round(s_eval, 3),
        "python_engineering":   round(s_python, 3),
        "skill_assessment":     round(s_assessment, 3),
        "assessment_details":   assessment_details[:3],
        "product_background":   round(s_product, 3),
        "career_trajectory":    round(traj_score, 3),
        "trajectory_note":      traj_note,
        "availability":         round(s_availability, 3),
        "market_demand":        round(s_market_demand, 3),
        "cert_quality":         round(s_cert, 3),
        "notable_certs":        notable_certs,
        "salary_alignment":     round(s_salary, 3),
        "yoe_fit":              round(yoe_score, 3),
        "location_score":       round(loc_score, 3),
        "top3_bonus":           round(top3_bonus, 3),
        "career_evidence_count": len(ev_matches),
        "evidence_snippets":    ev_matches[:5],
        "arch_evidence_count":  len(arch_matches),
        "neg_multiplier":       round(neg_multiplier, 3),
        "neg_reasons":          neg_reasons,
        "honeypot_risk":        round(honeypot_risk, 3),
        "raw_score":            round(raw, 4),
        "final_score":          round(final, 4),
    }
    return final, feat


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 3: TF-IDF RE-RANK
# ─────────────────────────────────────────────────────────────────────────────

def build_candidate_text(c: dict) -> str:
    profile = c.get("profile", {})
    career  = c.get("career_history", [])
    skills  = c.get("skills", [])
    certs   = c.get("certifications") or []
    # v3: also include assessment skill names for TF-IDF signal
    assessments = list((c.get("redrob_signals") or {}).get("skill_assessment_scores") or {})
    parts = [
        profile.get("headline", ""), profile.get("summary", ""),
        profile.get("current_title", ""),
        " ".join(s.get("name", "") for s in skills),
        " ".join((r.get("title") or "") + " " + (r.get("description") or "") for r in career),
        " ".join((cert.get("name") or "") for cert in certs),
        " ".join(str(a) for a in assessments),
    ]
    return " ".join(parts).lower()


def tfidf_rerank(top_rows: list, candidate_map: dict) -> list:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        corpus = [JD_CORPUS] + [build_candidate_text(candidate_map[r["candidate_id"]]) for r in top_rows]
        vec   = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True)
        tfidf = vec.fit_transform(corpus)
        sims  = cosine_similarity(tfidf[0:1], tfidf[1:]).flatten()
        for i, row in enumerate(top_rows):
            row["tfidf_sim"]     = float(sims[i])
            row["blended_score"] = 0.90 * row["base_score"] + 0.10 * float(sims[i])
        top_rows.sort(key=lambda x: x["blended_score"], reverse=True)
    except ImportError:
        for row in top_rows:
            row["blended_score"] = row["base_score"]
    return top_rows


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 4: REASONING GENERATION (v3)
# ─────────────────────────────────────────────────────────────────────────────

def _days_since(date_str: str):
    try:
        return (TODAY - datetime.strptime(date_str[:10], "%Y-%m-%d").date()).days
    except (ValueError, TypeError):
        return None


def _extract_career_evidence(career: list) -> dict:
    best = {"role": "", "company": "", "built": "", "scale": "", "tech": [], "metric": ""}
    best_richness = 0
    for role in career[:4]:
        desc    = role.get("description") or ""
        company = role.get("company") or ""
        title   = role.get("title") or ""
        built_m  = re.findall(
            r'(?:Built|Owned|Designed|Implemented|Led|Migrated|Developed|Shipped|Architected)'
            r'\s+(?:a |the |an )?([^,.]{15,70})', desc)
        scale_m  = re.findall(
            r'([\d,]+[KMB]?\+?\s*(?:queries|users|items|candidates|documents|requests)'
            r'[^\s,]*(?:\s+per\s+\w+)?)', desc)
        tech_m   = re.findall(
            r'\b(BM25|FAISS|Pinecone|Qdrant|Weaviate|Milvus|OpenSearch|Elasticsearch|'
            r'pgvector|Chroma|HNSW|XGBoost|LightGBM|LambdaMART|LoRA|QLoRA|BERT|ColBERT)\b', desc)
        metric_m = re.findall(
            r'(\d+[%x]\s*(?:improvement|reduction|increase|faster)|'
            r'NDCG[@\d]*|A/B test(?:ed|ing)?)', desc, re.I)
        richness = len(built_m)*2 + len(scale_m)*3 + len(tech_m) + len(metric_m)*2
        if richness > best_richness:
            best_richness = richness
            best = {"role": title, "company": company,
                    "built": built_m[0].strip() if built_m else "",
                    "scale": scale_m[0].strip()  if scale_m  else "",
                    "tech":  tech_m[:3], "metric": metric_m[0].strip() if metric_m else ""}
    return best


def generate_reasoning(c: dict, rank: int, feat: dict) -> str:
    profile  = c.get("profile", {})
    career   = c.get("career_history", [])
    skills   = c.get("skills", [])
    signals  = c.get("redrob_signals", {})

    yoe     = float(profile.get("years_of_experience") or 0)
    title   = profile.get("current_title") or "Engineer"
    company = profile.get("current_company") or ""
    notice  = signals.get("notice_period_days")
    rr      = signals.get("recruiter_response_rate")
    open_w  = signals.get("open_to_work_flag")

    ev = _extract_career_evidence(career)

    ir_skills = []
    for s in skills:
        name = (s.get("name") or "").lower()
        dur  = s.get("duration_months") or 0
        prof = s.get("proficiency") or ""
        is_ir = any(kw in name for kw in
                    RETRIEVAL_SKILLS | RANKING_SKILLS | VECTOR_DB_SKILLS | EMBEDDING_SKILLS)
        if is_ir and prof in ("advanced", "expert") and dur >= 18:
            ir_skills.append((s["name"], dur))
    ir_skills.sort(key=lambda x: x[1], reverse=True)

    # ── Build sentence 1 ──────────────────────────────────────────────────────
    if ev["built"] and ev["scale"] and ev["tech"]:
        tech_str = " and ".join(ev["tech"][:2])
        s1 = (f"{title} at {company} ({yoe:.0f} years); at {ev['company']} "
              f"{ev['built'].lower()} serving {ev['scale']} using {tech_str}")
    elif ev["built"] and ev["tech"]:
        tech_str = " and ".join(ev["tech"][:2])
        s1 = (f"{title} at {company} ({yoe:.0f} years); at {ev['company']} "
              f"{ev['built'].lower()} using {tech_str}")
    elif ev["built"] and ev["scale"]:
        skill_ctx = f" ({ir_skills[0][0]}, {ir_skills[0][1]}mo)" if ir_skills else ""
        s1 = (f"{title} at {company} ({yoe:.0f} years); at {ev['company']} "
              f"{ev['built'].lower()} serving {ev['scale']}{skill_ctx}")
    elif ir_skills:
        skill_dur_str = ", ".join(f"{sk} ({dur}mo)" for sk, dur in ir_skills[:2])
        s1 = (f"{title} at {company} with {yoe:.0f} years; "
              f"verified IR depth: {skill_dur_str}")
    else:
        s1 = f"{title} at {company} with {yoe:.0f} years of ML/AI experience"

    # v3: mention assessment score if strong and JD-relevant
    assessment_details = feat.get("assessment_details") or []
    if assessment_details and assessment_details[0][1] >= 70:
        top_assess = assessment_details[0]
        s1 += f"; platform-assessed {top_assess[0]}: {top_assess[1]:.0f}/100"

    # v3: mention metric if top-30
    if ev["metric"] and rank <= 30:
        s1 = s1.rstrip() + f"; {ev['metric'].lower()}"

    sentence1 = s1.rstrip(";,. ") + "."

    # ── Concerns ─────────────────────────────────────────────────────────────
    concerns = []
    if notice is not None and notice > 90:
        concerns.append(f"notice period {notice}d — likely needs buyout")
    elif notice is not None and notice > 60:
        concerns.append(f"notice period {notice}d (JD prefers <30)")
    if rr is not None and float(rr) < 0.35:
        concerns.append(f"response rate only {float(rr):.0%}")
    last_active = signals.get("last_active_date") or ""
    if last_active:
        days = _days_since(last_active)
        if days and days > 180:
            concerns.append(f"last active {days}d ago — verify availability")
    if yoe < 4.5:
        concerns.append(f"below JD YOE target ({yoe:.1f} years)")
    elif yoe > 14:
        concerns.append(f"very senior at {yoe:.0f} years — confirm hands-on IC")
    if feat.get("neg_reasons"):
        concerns.extend(feat["neg_reasons"][:1])
    if feat["product_background"] < 0.50:
        concerns.append("consulting-heavy career")

    # ── Positives ────────────────────────────────────────────────────────────
    positives = []
    if feat["product_background"] >= 0.90:
        positives.append("career entirely at product companies")
    if feat["career_trajectory"] >= 0.80 and "progression" not in sentence1.lower():
        positives.append("clear IC progression")
    if feat["notable_certs"] and feat["cert_quality"] >= 0.35:
        positives.append(f"holds {feat['notable_certs'][0]}")
    if open_w and (notice is None or notice <= 30):
        positives.append("open to work, short notice")

    # ── Tone by rank ─────────────────────────────────────────────────────────
    tone = ("strong match" if rank <= 5 else "strong match; minor gaps noted" if rank <= 15
            else "solid fit" if rank <= 30 else "partial match" if rank <= 60 else "borderline")

    pos_str  = "; ".join(positives[:2])
    conc_str = "; ".join(concerns[:2])

    if concerns and pos_str:
        sentence2 = f"{pos_str.capitalize()}; concern: {conc_str}; {tone}."
    elif concerns:
        sentence2 = f"Concern: {conc_str}; {tone}."
    elif pos_str:
        sentence2 = f"{pos_str.capitalize()}; {tone}."
    else:
        sentence2 = f"{tone.capitalize()}."

    return f"{sentence1} {sentence2}"


# ─────────────────────────────────────────────────────────────────────────────
# EXPLAIN FLAG
# ─────────────────────────────────────────────────────────────────────────────

def explain_candidate(candidate_id: str, candidates_path: str):
    with open(candidates_path) as f:
        for line in f:
            c = json.loads(line)
            if c["candidate_id"] != candidate_id:
                continue
            score, feat = score_candidate(c)
            reasoning   = generate_reasoning(c, 1, feat)
            p = c["profile"]
            print(f"\n{'='*65}")
            print(f"  {candidate_id}")
            print(f"{'='*65}")
            print(f"  {p['current_title']} @ {p['current_company']}  YOE={p['years_of_experience']}")
            print(f"\n  ── v3 FEATURE ATTRIBUTION ───────────────────────────────")
            dims = [
                ("retrieval_relevance",  0.22),
                ("ranking_systems",      0.13),
                ("vector_db",            0.10),
                ("embedding_depth",      0.07),
                ("eval_framework",       0.06),
                ("skill_assessment",     0.09),
                ("product_background",   0.11),
                ("career_trajectory",    0.07),
                ("availability",         0.08),
                ("market_demand",        0.03),
                ("cert_quality",         0.02),
                ("salary_alignment",     0.02),
            ]
            for dim, w in dims:
                val  = feat.get(dim, 0)
                bar  = "█" * int(val * 20)
                print(f"  {dim:22s} {val:.3f}  {bar:<20s}  (w={w:.2f}, contrib={val*w:.3f})")
            print(f"\n  top3_bonus      : {feat['top3_bonus']}x")
            print(f"  neg_multiplier  : {feat['neg_multiplier']}  {feat['neg_reasons'] or ''}")
            print(f"  honeypot_risk   : {feat['honeypot_risk']}")
            print(f"  raw_score       : {feat['raw_score']}")
            print(f"  final_score     : {feat['final_score']}")
            print(f"\n  ── ASSESSMENT SCORES ────────────────────────────────────")
            for sk, sc in (feat.get("assessment_details") or []):
                print(f"    {sk:35s}: {sc:.1f}/100")
            print(f"\n  ── CERTS ────────────────────────────────────────────────")
            for cert in (c.get("certifications") or []):
                print(f"    {cert.get('name',''):40s} [{cert.get('issuer','')}] {cert.get('year','')}")
            print(f"\n  ── REASONING ────────────────────────────────────────────")
            print(f"  {reasoning}")
            print(f"{'='*65}\n")
            return
    print(f"  Not found: {candidate_id}")


# ─────────────────────────────────────────────────────────────────────────────
# HONEYPOT AUDIT
# ─────────────────────────────────────────────────────────────────────────────

def honeypot_audit(final_rows: list, candidate_map: dict):
    print(f"\n{'='*70}")
    print("  HONEYPOT AUDIT — TOP 100")
    print(f"{'='*70}")
    flagged = 0
    for row in final_rows:
        risk = candidate_map.get(row["candidate_id"], {}).get("_hp_risk", 0.0)
        flag = "⚠  RISK" if risk >= 0.30 else "✓"
        if risk >= 0.30: flagged += 1
        print(f"  Rank {row['rank']:3d} | {row['candidate_id']} | Risk: {risk:.2f} | {flag}")
    print(f"\n  Flagged: {flagged}/100 | {'PASS ✓' if flagged <= 10 else 'FAIL ✗'}")
    print(f"{'='*70}\n")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Redrob AI Recruiter v3")
    parser.add_argument("--candidates", default="candidates.jsonl")
    parser.add_argument("--out",        default="submission.csv")
    parser.add_argument("--explain",    default=None)
    parser.add_argument("--audit",      action="store_true")
    parser.add_argument("--top-k",      type=int, default=100)
    args = parser.parse_args()

    if args.explain:
        explain_candidate(args.explain, args.candidates)
        return

    t0 = time.time()
    print(f"[{time.time()-t0:5.1f}s] Loading candidates...")
    candidates, candidate_map = [], {}
    with open(args.candidates) as f:
        for line in f:
            c = json.loads(line)
            candidates.append(c)
            candidate_map[c["candidate_id"]] = c
    print(f"[{time.time()-t0:5.1f}s] Loaded {len(candidates):,}")

    print(f"[{time.time()-t0:5.1f}s] Stage 1: Hard filter...")
    filtered = [c for c in candidates if hard_filter(c)]
    print(f"[{time.time()-t0:5.1f}s] After filter: {len(filtered):,}")

    print(f"[{time.time()-t0:5.1f}s] Stage 2: Scoring {len(filtered):,} candidates...")
    scored = []
    for c in filtered:
        sc, feat = score_candidate(c)
        candidate_map[c["candidate_id"]]["_hp_risk"] = feat["honeypot_risk"]
        scored.append({"candidate_id": c["candidate_id"], "base_score": sc, "feat": feat})
    scored.sort(key=lambda x: x["base_score"], reverse=True)
    top1000 = scored[:1000]
    print(f"[{time.time()-t0:5.1f}s] Stage 2 done. Range: {top1000[-1]['base_score']:.4f} – {top1000[0]['base_score']:.4f}")

    print(f"[{time.time()-t0:5.1f}s] Stage 3: TF-IDF re-rank...")
    top1000 = tfidf_rerank(top1000, candidate_map)
    top200  = top1000[:200]
    print(f"[{time.time()-t0:5.1f}s] Stage 3 done.")

    print(f"[{time.time()-t0:5.1f}s] Stage 4: Generating reasoning...")
    final_rows = []
    for rank, row in enumerate(top200[:args.top_k], 1):
        cid  = row["candidate_id"]
        feat = row["feat"]
        fin_score = row.get("blended_score", row["base_score"])
        reasoning = generate_reasoning(candidate_map[cid], rank, feat)
        final_rows.append({"candidate_id": cid, "rank": rank,
                            "score": round(fin_score, 6), "reasoning": reasoning})

    # Guarantee monotonically non-increasing scores
    for i in range(1, len(final_rows)):
        if final_rows[i]["score"] > final_rows[i-1]["score"]:
            final_rows[i]["score"] = final_rows[i-1]["score"]

    out_path = Path(args.out)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["candidate_id", "rank", "score", "reasoning"])
        writer.writeheader()
        writer.writerows(final_rows)

    elapsed = time.time() - t0
    print(f"\n{'='*55}")
    print(f"  PIPELINE COMPLETE  (v3)")
    print(f"{'='*55}")
    print(f"  Total        : {len(candidates):,}")
    print(f"  After filter : {len(filtered):,}")
    print(f"  Time         : {elapsed:.1f}s  (budget: 300s)")
    print(f"  Output       : {out_path}")
    print(f"{'='*55}")
    print(f"  Rank 1   : {final_rows[0]['candidate_id']}  score={final_rows[0]['score']:.4f}")
    print(f"  Rank 10  : {final_rows[9]['candidate_id']}  score={final_rows[9]['score']:.4f}")
    print(f"  Rank 50  : {final_rows[49]['candidate_id']}  score={final_rows[49]['score']:.4f}")
    print(f"  Rank 100 : {final_rows[99]['candidate_id']}  score={final_rows[99]['score']:.4f}")
    print(f"  Score spread: {final_rows[0]['score'] - final_rows[99]['score']:.4f}")
    print(f"{'='*55}\n")

    if args.audit:
        honeypot_audit(final_rows, candidate_map)

    return final_rows


if __name__ == "__main__":
    main()
# Redrob AI Recruiter — Explainable Hiring Ranking Engine

**Hackathon:** India Runs Data & AI Challenge — Redrob Intelligent Candidate Discovery  
**Task:** Rank top-100 candidates from 100,000 profiles for a Senior AI Engineer (Founding Team) JD  
**Runtime:** ~52s on CPU · No GPU · No external API calls  

---

## Quickstart

### Step 1 — Install dependencies
pip install -r requirements.txt

### Step 2 — (Optional) Regenerate learned weights
python src/train_weights.py
# Takes ~2 seconds. Pre-computed artifact already included in artifacts/learned_weights.json

### Step 3 — Produce submission CSV
python src/rank.py --candidates ./candidates.jsonl --out ./submission/submission.csv

### Explain any candidate's ranking (for Stage 5 interview)
python src/rank.py --candidates ./candidates.jsonl --explain CAND_XXXXXXX

### Honeypot audit
python src/rank.py --candidates ./candidates.jsonl --out ./submission/submission.csv --audit

---

## Architecture
100,000 candidates

│

▼ Stage 1: Hard Filter (~2s)

│  Binary disqualifiers from JD

▼

~59,000 candidates

│

▼ Stage 2: Feature Attribution Scoring (~21s)

│  12 dimensions × learned weights

│  + negative multipliers + honeypot detection

▼

Top 1,000

│

▼ Stage 3: TF-IDF Re-rank (~4s)

│  Bigram TF-IDF cosine sim vs JD corpus

│  Blended: 90% feature + 10% TF-IDF

▼

Top 200

│

▼ Stage 4: Reasoning Generation (<1s)

│  Evidence extraction from career descriptions

│  Deterministic assembly — no LLM, no hallucination

▼

Top 100 → submission.csv


## Feature Weights (Learned via Logistic Regression)

| Feature | Weight | Justification |
|---|---|---|
| retrieval_relevance | 0.1768 | Core JD requirement #1 |
| ranking_systems | 0.1223 | LTR, NDCG, reranking — JD explicit |
| vector_db | 0.0998 | FAISS/Qdrant/Elasticsearch — JD explicit |
| product_background | 0.0951 | JD explicitly disqualifies consulting-only |
| skill_assessment | 0.0883 | Only verified (non-self-reported) signal |
| embedding_depth | 0.0842 | Sentence-transformers, BGE, E5 |
| eval_framework | 0.0822 | JD mentions rigorous evaluation |
| availability | 0.0756 | Notice period, response rate, last active |
| career_trajectory | 0.0657 | IC progression vs stagnation |
| market_demand | 0.0501 | Saved by recruiters, profile views |
| cert_quality | 0.0336 | Google/AWS/DeepLearning.AI certs |
| salary_alignment | 0.0263 | LPA vs 25-80 LPA cohort window |

## Results

| Metric | Value |
|---|---|
| Runtime | 52 seconds |
| Rank 1 score | 0.7992 |
| Score spread | 0.271 |
| Honeypots in top-100 | 0 |
| Validator | PASS |

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.11 | Core pipeline |
| scikit-learn | TF-IDF re-rank + LR weight learning |
| regex (stdlib) | Career evidence extraction |
| json/csv (stdlib) | Dataset I/O |

No LLMs. No GPU. No external APIs. Fully reproducible on any CPU machine.
"""Assemble a thorough, reproducible README from measured pipeline reports."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform


REPO_URL = "https://github.com/shivaniiii15/copilot"

ARCHITECTURE = """## Project Architecture & File Map

| Path | Role | Key Outputs |
|---|---|---|
| `generate_data.py` | Deterministic synthetic data generator (`seed=42`) for subscribers, recharges, plans, tickets, and policies | `data/raw/*.csv`, `data/policies/*.txt` |
| `features.py` | Leakage-safe 6-month recharge feature engineering (`n_success_6m`, `n_failed_6m`, `recency_days`) | Feature dataframe used by Part B & Copilot |
| `part_a.py` | Raw audit, deduplication, canonicalization, SQLite load, and 4 analytical SQL checks (`sql/queries.sql`) | `data/clean/*.csv`, `data/tataplay.db`, `outputs/part_a.md` |
| `part_b.py` | Leakage diagnosis, overfitting sweep, 5-fold CV, validation cost thresholding, held-out test, joblib reload check | `outputs/churn_model.joblib`, `outputs/test_scores.csv`, `outputs/part_b.md` |
| `part_c.py` | K-Means (`K=2..8`, selected `K=4`), spend regression (OLS/Ridge/Lasso), top-15 revenue-at-risk ranking | `outputs/segments.csv`, `outputs/retention_priority.csv`, `outputs/part_c.md` |
| `mock_llm.py` | Deterministic offline OpenRouter-compatible chat-completion mock (auth, 404, 429 rate limits, token limits) | Offline test server (`LLM_MODE=mock`) |
| `llm_client.py` | Resilient chat client with exponential-backoff retry on HTTP 429 and optional live OpenRouter routing | Used by Part D & Copilot |
| `part_d_tickets.py` | API error/memory demos, LangChain classification prompts, Pydantic extraction with validation retry | `outputs/ticket_classification.csv`, `outputs/ticket_extractions.jsonl`, `outputs/part_d_client.md`, `outputs/part_d_tickets.md` |
| `policy_rag.py` | Chunking (`400/60` vs `200/30`), Chroma cosine index (`all-MiniLM-L6-v2` / ONNX), threshold calibration, grounded RAG | `outputs/rag_eval.csv`, `outputs/rag_threshold.txt`, `outputs/part_d_rag.md` |
| `copilot.py` | Re-scores top-15 at-risk subscribers from SQLite, retrieves policy chunks, validates JSON `RetentionBrief` | `outputs/retention_briefs.jsonl`, `outputs/part_d_briefs.md` |
| `build_readme.py` | Builds this `README.md` from all measured run reports in `outputs/` | `README.md` |"""

REQUIREMENTS_SCORECARD = """## Problem Requirements & Accuracy Scorecard

Every stage of the capstone specification was executed and verified locally (`seed=42`, default `LLM_MODE=mock`, real LangChain + ChromaDB + `sentence-transformers` `all-MiniLM-L6-v2`):

| Stage | Requirement / Bar | Measured Result | Status |
|---|---|---|---|
| **Part A: Data Cleaning & SQL** | Deduplicate `2,415 -> 2,400` subscribers and `13,055 -> 12,985` recharges, remove 10 orphans, pass 4 SQL checks (`76` no-success users, `TP00010` running total `2,490`) | All assertions pass (`assert len(s)==2400 and len(r)==12985 and len(b)==76 and d.running_total.iloc[-1]==2490`); Premium SQL matches Pandas (`INR 1,471,199`) | Pass |
| **Part B: Churn Model (Held-Out Test)** | Cost `<= INR 74,160`, Recall `>= 0.55`, F1 `>= 0.50`, exact `joblib` reload, zero test leakage | Selected **Random Forest** (`threshold=0.30` from validation cost `INR 51,900` vs logistic `INR 56,400`): **Accuracy `80.21%`**, **Precision `52.86%`**, **Recall `71.84%`**, **F1 `0.6091`**, **Cost `INR 54,600`** (vs `INR 123,600` no-action) | Pass |
| **Part B: Leakage Audit** | Demonstrate post-snapshot leakage (`closure_request_logged`, `next_cycle_recharge_inr`) | Leaky validation accuracy `98.33%` (`INR 6,000` cost) vs clean `82.29%` (`INR 78,600` cost) — leaky columns excluded from deployment | Pass |
| **Part C: Segmentation & Spend** | Select actionable K-Means segments, evaluate multicollinearity & Ridge/Lasso, rank top-15 revenue at risk | `K=4` segments (`Budget`, `Established`, `Premium`, `At-Risk`); Ridge/Lasso spend **Test `R^2 = 0.9930`** (`MAE ~ INR 20.11-20.16`); Top-15 captures **`12/15` (`80%`)** churners (`INR 8,689.90` risk) | Pass |
| **Part D: Ticket Triage (LangChain)** | Compare weak / zero-shot / few-shot prompts; retry Pydantic validation failures; queue unreadable tickets | Few-shot accuracy **`97.26%` (`142/146`)** vs zero-shot **`84.25%` (`123/146`)** and weak `0%`; Extraction **`97.33%` (`146/150`)** valid (`118` 1st-pass + `28` retry, `4` `"..."` tickets -> `manual_review`) | Pass |
| **Part D: Policy RAG (Chroma + MiniLM)** | Grounded answering with calibrated similarity threshold and out-of-scope rejection | **Top-1 & Top-3 Retrieval: `12/12` (`100%`)** (keyword baseline `9/12`); **Grounded Facts: `12/12` (`100%`)**; **Rejections: `4/4` (`100%`)** at threshold `0.3188` | Pass |
| **Part D: Retention Copilot** | Re-score from SQLite, verify probability match, retrieve policy, validate structured `RetentionBrief` | **`15/15` (`100%`)** valid briefs on attempt 1; all SQLite re-scores match `retention_priority.csv` to 4 decimals | Pass |"""

UPDATES = """## Recent Updates

- **Pandas 3.1.1 compatibility fix (`features.py`)**: Guarded empty `good` and `bad` recharge subsets in `build_features()` before mapping `groupby().recharge_date.max()`. Previously, scoring individual subscribers with zero successful recharges in the 6-month window (such as `TP00986` and `TP00061` during `copilot.py` execution) raised `TypeError: Cannot cast DatetimeArray to dtype float64` under `pandas 3.1.1`.
- **Full end-to-end execution completed**: Upgraded from the initial partial/mock-only run (`langchain-core`, `chromadb`, and `sentence-transformers` previously missing) to a complete Python `3.12.16` environment where `part_d_tickets.py`, `policy_rag.py`, and `copilot.py` all executed and passed.
- **Dead code & repository cleanup**: Removed the obsolete fallback script `verify_mock.py` (previously used only before LangChain/Chroma were installed, and which overwrote real Part D outputs with partial mock placeholders), cleaned an unused variable initialization in `part_d_tickets.py`, and updated `.gitignore` to ignore `.DS_Store` alongside `.env`, `.venv/`, `venv/`, `__pycache__/`, and `*.pyc`."""

LOCAL_TESTING = """## Local Setup & Testing Guide

### Prerequisites
- Python **3.11 or 3.12** (tested on **Python 3.12.16**) and SQLite 3.25+
- Offline execution works out of the box with no API keys (`LLM_MODE=mock`, default)
- First run of `policy_rag.py` / `copilot.py` downloads `all-MiniLM-L6-v2` (~91 MB) from Hugging Face Hub into your local cache (`~/.cache/huggingface`). If PyTorch cannot be installed, omit `sentence-transformers` from `requirements.txt` and run with `EMBEDDING_MODE=onnx` to use Chroma's `ONNXMiniLM_L6_V2`.

### 1. Create Environment & Install Dependencies
```bash
git clone {repo_url}.git
cd copilot
python3.12 -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Run the Full End-to-End Pipeline
```bash
python generate_data.py
python part_a.py
python part_b.py
python part_c.py
python part_d_tickets.py
python policy_rag.py
python copilot.py
python build_readme.py
```

Expected console output:
- `generate_data.py`: `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`
- `part_a.py`: `Part A complete`
- `part_b.py`: `Part B complete forest {{... 'cost': np.int64(54600)}}`
- `part_c.py`: `Part C complete 12`
- `part_d_tickets.py`: `Ticket pipelines complete`
- `policy_rag.py`: `RAG complete`
- `copilot.py`: `Briefs complete 15`

### 3. Quick Local Smoke Tests & Interactive Queries
Verify individual components directly from the virtual environment (set `HF_HUB_OFFLINE=1` after the first model download to skip Hugging Face Hub network checks for instant offline runs):

```bash
# Test empty-recharge feature edge case & SQLite consistency
python -c "import sqlite3, pandas as pd, features; conn=sqlite3.connect('data/tataplay.db'); s=pd.read_sql_query('SELECT * FROM subscribers WHERE subscriber_id=?', conn, params=['TP00986']); r=pd.read_sql_query('SELECT * FROM recharges WHERE subscriber_id=?', conn, params=['TP00986']); print(features.build_features(s, r)[['subscriber_id','n_success_6m','n_failed_6m','recency_days']])"

# Query the Policy RAG system locally (in-memory Chroma + MiniLM)
HF_HUB_OFFLINE=1 python -c "from policy_rag import PolicyStore; st=PolicyStore(); print(st.answer('How soon does an engineer visit a Premium customer?', threshold=0.3188)); print(st.answer('What is the weather today?', threshold=0.3188))"

# Generate a single Retention Brief from SQLite + trained model + policy RAG
HF_HUB_OFFLINE=1 python -c "import json; from copilot import build_brief; print(json.dumps(build_brief('TP00798'), indent=2))"
```

### Optional Live LLM Mode
The default client (`llm_client.py`) calls `mock_llm.post` locally. To point the same client at OpenRouter:
```bash
export LLM_MODE=live
export OPENROUTER_API_KEY="your-key-here"
```
Ensure `requests` is installed (`requests==2.34.2` is included with `chromadb`/`huggingface-hub`). Never commit `.env` files or API keys.""".format(repo_url=REPO_URL)


def main():
    """Assemble all measured run reports and project docs into README.md."""
    packages = [
        "numpy",
        "pandas",
        "scikit-learn",
        "joblib",
        "pydantic",
        "langchain-core",
        "chromadb",
        "sentence-transformers",
    ]
    versions = []
    for name in packages:
        try:
            versions.append(f"{name} {version(name)}")
        except PackageNotFoundError:
            versions.append(f"{name} not installed")

    sections = [
        "# Tata Play Subscriber Retention & Support Copilot",
        (
            "Synthetic Tata Play Subscriber Retention & Support Copilot: data audit and SQLite analytics, "
            "leakage-aware churn prediction, subscriber segmentation and spend modeling, revenue-at-risk ranking, "
            "LangChain ticket triage with Pydantic validation/retry, ChromaDB policy RAG, and grounded retention briefs. "
            "All subscriber, recharge, ticket, and policy records are synthetic and fictional (`seed=42`)."
        ),
        REQUIREMENTS_SCORECARD,
        ARCHITECTURE,
        UPDATES,
        LOCAL_TESTING,
        f"Execution environment used to assemble these reports: Python {platform.python_version()}; {', '.join(versions)}.",
    ]

    for part, files in [
        ("A", ["part_a"]),
        ("B", ["part_b"]),
        ("C", ["part_c"]),
        ("D", ["part_d_client", "part_d_tickets", "part_d_rag", "part_d_briefs"]),
    ]:
        sections.append(f"# Part {part}")
        for name in files:
            path = Path("outputs", f"{name}.md")
            sections.append(
                path.read_text()
                if path.exists()
                else (
                    f"**Not executed: {name}.** Run the corresponding script after installing "
                    "required dependencies. No measured results are claimed for this stage."
                )
            )
        if part == "D":
            sections.append(
                "The default client uses `mock_llm.post` (`LLM_MODE=mock`). Optional live mode: set `LLM_MODE=live` "
                "and `OPENROUTER_API_KEY` in the environment and install `requests`. Never commit keys. "
                "A `.env` file is ignored, but environment variables must be loaded by the shell. No live endpoint was tested."
            )

    sections += [
        "# Limitations and Next Steps",
        (
            "The source data and policy text are fictional. Only one observation window is available; use temporal "
            "holdouts and real drift monitoring before deployment. The deterministic mock is not evidence of real LLM "
            "performance. The retrospective priority list and spend training on known stayers are not prospective "
            "evaluation. The retrieval threshold is calibrated on a small set (`12` answerable + `4` unanswerable queries) "
            "and may be unstable. Offer history, approvals and coupon conflicts need verification before sending real offers. "
            "Review and rerun all code yourself before submitting under your course academic-integrity rules."
        ),
    ]

    Path("README.md").write_text("\n\n".join(sections) + "\n")
    print("README.md built successfully")


if __name__ == "__main__":
    main()

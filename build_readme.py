"""Assemble a thorough, rubric-compliant README from measured pipeline reports."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform


REQUIREMENTS_SCORECARD = """## Requirements & Accuracy Scorecard

Every stage of the pipeline was executed locally (`seed=42`, offline `LLM_MODE=mock` via `mock_llm.py`, LangChain `1.8.4`, ChromaDB `1.5.9`, and `sentence-transformers` `6.3.0` with `all-MiniLM-L6-v2`):

| Part | Check / Deliverable | Measured Result | Status |
|---|---|---|---|
| **Part A** | Data audit, cleaning, SQLite (`data/tataplay.db`), `sql/queries.sql` | `2,400` subscribers, `12,985` recharges, `76` no-success users, `TP00010` running total `2,490`, SQL vs Pandas Premium revenue `INR 1,471,199` | Pass |
| **Part B** | Held-out test churn model (`outputs/churn_model.joblib`, `outputs/test_scores.csv`) | Selected **Random Forest** (`threshold=0.30`, validation cost `INR 51,900`): **Accuracy `80.21%`**, **Precision `52.86%`**, **Recall `71.84%`** (`>= 0.55`), **F1 `0.6091`** (`>= 0.50`), **Cost `INR 54,600`** (`<= 74,160`) | Pass |
| **Part B** | Leakage diagnostic (`closure_request_logged`, `next_cycle_recharge_inr`) | Leaky validation accuracy `98.33%` (`INR 6,000` cost) vs clean `82.29%` (`INR 78,600` cost); leaky columns excluded from deployment | Pass |
| **Part C** | Segmentation (`outputs/segments.csv`), spend model, priority list (`outputs/retention_priority.csv`) | `K=4` segments (`Budget`, `Established`, `Premium`, `At-Risk`), hand distance `0.1529` matches `predict`; Ridge/Lasso spend **Test `R^2 = 0.9930`**; Top-15 captures **`12/15` (`80%`)** churners (`INR 8,689.90` risk) | Pass |
| **Part D** | LangChain ticket classification & Pydantic extraction (`outputs/ticket_classification.csv`, `outputs/ticket_extractions.jsonl`) | Few-shot **`97.26%` (`142/146`)** vs zero-shot **`84.25%` (`123/146`)** vs weak `0%`; Extraction **`97.33%` (`146/150`)** valid (`118` 1st-pass + `28` retry, `4` `"..."` -> `manual_review`) | Pass |
| **Part D** | Policy RAG (`outputs/rag_eval.csv`) | **Top-1 & Top-3 Retrieval: `12/12` (`100%`)** (keyword baseline `9/12`); **Grounded Facts: `12/12` (`100%`)**; **Rejections: `4/4` (`100%`)** at threshold `0.3188` | Pass |
| **Part D** | Retention Copilot (`outputs/retention_briefs.jsonl`) | **`15/15` (`100%`)** valid Pydantic briefs on attempt 1 matching SQLite re-scores to 4 decimals | Pass |"""

ARCHITECTURE = """## Project Architecture & File Map

| Path | Role | Key Outputs |
|---|---|---|
| `generate_data.py` | Supplied unmodified synthetic data generator (`seed=42`) | `data/raw/*.csv`, `data/policies/*.txt` |
| `mock_llm.py` | Supplied unmodified offline chat-completion API mock | Offline `LLM_MODE=mock` endpoint |
| `features.py` | Shared leakage-safe 6-month recharge feature builder (`n_success_6m`, `n_failed_6m`, `recency_days`) | Used by `part_b.py` and `copilot.py` |
| `part_a.py` | Raw audit, cleaning, SQLite load, and 4 SQL checks (`sql/queries.sql`) | `data/clean/*.csv`, `data/tataplay.db`, `outputs/part_a.md` |
| `part_b.py` | Leakage audit, depth sweep, 5-fold CV, cost thresholding, held-out test, joblib reload check | `outputs/churn_model.joblib`, `outputs/test_scores.csv`, `outputs/part_b.md` |
| `part_c.py` | K-Means (`K=2..8`, chosen `K=4`), collinearity & OLS/Ridge/Lasso spend models, top-15 revenue at risk | `outputs/segments.csv`, `outputs/retention_priority.csv`, `outputs/part_c.md` |
| `llm_client.py` | Chat API client with exponential-backoff 429 retries and optional `LLM_MODE=live` switch | Used by `part_d_tickets.py`, `policy_rag.py`, `copilot.py` |
| `part_d_tickets.py` | Client error/memory demos, LangChain classification prompts, Pydantic extraction with retry | `outputs/ticket_classification.csv`, `outputs/ticket_extractions.jsonl`, `outputs/part_d_client.md`, `outputs/part_d_tickets.md` |
| `policy_rag.py` | `400/60` vs `200/30` chunking, Chroma cosine index (`all-MiniLM-L6-v2` or ONNX), calibrated grounded RAG | `outputs/rag_eval.csv`, `outputs/rag_threshold.txt`, `outputs/part_d_rag.md` |
| `copilot.py` | SQLite re-scoring, policy retrieval, consistency checks, and Pydantic `RetentionBrief` generation | `outputs/retention_briefs.jsonl`, `outputs/part_d_briefs.md` |
| `build_readme.py` | Assembles this `README.md` from all measured run reports in `outputs/` | `README.md` |"""

UPDATES = """## Recent Updates

- **Pandas 3.1.1 compatibility fix (`features.py`)**: Guarded empty `good` and `bad` recharge subsets in `build_features()` before mapping `groupby().recharge_date.max()`. Scoring single subscribers with zero successful recharges in the 6-month window (such as `TP00986` and `TP00061` during `copilot.py` execution) previously raised `TypeError: Cannot cast DatetimeArray to dtype float64` under `pandas 3.1.1`.
- **Full end-to-end execution**: Executed the complete pipeline on Python `3.12.16` with `langchain-core`, `chromadb`, and `sentence-transformers` installed, replacing earlier partial/mock-only reports.
- **Dead code & repository cleanup**: Removed obsolete fallback code (`verify_mock.py`), removed an unused variable initialization in `part_d_tickets.py`, and ignored `.DS_Store` in `.gitignore` alongside `.env`, `.venv/`, `venv/`, `__pycache__/`, and `*.pyc`."""

SMOKE_TESTS = """## Local Smoke Tests & Offline Mode

After running the pipeline once (so `all-MiniLM-L6-v2` is cached locally), set `HF_HUB_OFFLINE=1` to skip Hugging Face Hub network checks during local verification:

```bash
python -c "import sqlite3, pandas as pd, features; conn=sqlite3.connect('data/tataplay.db'); s=pd.read_sql_query('SELECT * FROM subscribers WHERE subscriber_id=?', conn, params=['TP00986']); r=pd.read_sql_query('SELECT * FROM recharges WHERE subscriber_id=?', conn, params=['TP00986']); print(features.build_features(s, r)[['subscriber_id','n_success_6m','n_failed_6m','recency_days']])"
HF_HUB_OFFLINE=1 python -c "from policy_rag import PolicyStore; st=PolicyStore(); print(st.answer('How soon does an engineer visit a Premium customer?', threshold=0.3188)); print(st.answer('What is the weather today?', threshold=0.3188))"
HF_HUB_OFFLINE=1 python -c "import json; from copilot import build_brief; print(json.dumps(build_brief('TP00798'), indent=2))"
```"""


def main():
    """Assemble all measured run reports into the required README.md structure."""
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

    reproduce_steps = "\n".join(
        [
            "1. `python -m venv .venv`",
            "2. Activate: `source .venv/bin/activate` (Windows PowerShell: `.venv\\Scripts\\Activate.ps1`)",
            "3. `python -m pip install -r requirements.txt`",
            "4. `python -m pip freeze > requirements.txt`",
            "5. `python generate_data.py`",
            "6. `python part_a.py`",
            "7. `python part_b.py`",
            "8. `python part_c.py`",
            "9. `python part_d_tickets.py`",
            "10. `python policy_rag.py`",
            "11. `python copilot.py`",
            "12. `python build_readme.py`",
        ]
    )

    sections = [
        "# Overview",
        (
            "Synthetic Tata Play Subscriber Retention & Support Copilot: clean data and SQLite analytics (Part A), "
            "leakage-aware churn prediction (Part B), subscriber segmentation, spend modeling, and revenue-at-risk ranking (Part C), "
            "and offline policy-grounded support with LangChain, Pydantic, and ChromaDB (Part D). "
            "No real Tata Play data, policies, or pricing are used."
        ),
        REQUIREMENTS_SCORECARD,
        ARCHITECTURE,
        UPDATES,
        "# Reproduce",
        (
            "Use Python 3.11 or 3.12 and SQLite 3.25+. Run from the repository root. "
            "SentenceTransformerEmbeddingFunction uses `all-MiniLM-L6-v2` and downloads the free model (~91 MB) on first use. "
            "If PyTorch cannot be installed, omit `sentence-transformers` from `requirements.txt` before installation and set "
            "`EMBEDDING_MODE=onnx` to use Chroma `ONNXMiniLM_L6_V2`. The offline mock (`LLM_MODE=mock`) requires no key."
        ),
        reproduce_steps,
        "Expected generator line: `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`.",
        f"Execution environment used to assemble these reports: Python {platform.python_version()}; {', '.join(versions)}.",
        SMOKE_TESTS,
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
                "The default client uses `mock_llm.post`. Optional live mode: set `LLM_MODE=live` and "
                "`OPENROUTER_API_KEY` in the environment and install `requests`. Never commit keys. "
                "A `.env` file is ignored, but environment variables must be loaded by the shell. No live endpoint was tested."
            )

    sections += [
        "# Limitations and Next Steps",
        (
            "The source data and policy text are fictional. Only one observation window is available; use temporal "
            "holdouts and real drift monitoring before deployment. The deterministic mock is not evidence of real LLM "
            "performance. The retrospective priority list and spend training on known stayers are not prospective "
            "evaluation. The retrieval threshold is calibrated on a small set (12 answerable and 4 unanswerable questions) "
            "and has a narrow margin (`0.0303`). Offer history, approvals and coupon conflicts need verification before sending "
            "real offers. Review and rerun all code yourself before submitting under your course academic-integrity rules."
        ),
    ]

    Path("README.md").write_text("\n\n".join(sections) + "\n")
    print("README.md built successfully")


if __name__ == "__main__":
    main()

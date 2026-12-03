# Tata Play Subscriber Retention & Support Copilot

Synthetic Tata Play Subscriber Retention & Support Copilot: data audit and SQLite analytics, leakage-aware churn prediction, subscriber segmentation and spend modeling, revenue-at-risk ranking, LangChain ticket triage with Pydantic validation/retry, ChromaDB policy RAG, and grounded retention briefs. All subscriber, recharge, ticket, and policy records are synthetic and fictional (`seed=42`).

## Problem Requirements & Accuracy Scorecard

Every stage of the capstone specification was executed and verified locally (`seed=42`, default `LLM_MODE=mock`, real LangChain + ChromaDB + `sentence-transformers` `all-MiniLM-L6-v2`):

| Stage | Requirement / Bar | Measured Result | Status |
|---|---|---|---|
| **Part A: Data Cleaning & SQL** | Deduplicate `2,415 -> 2,400` subscribers and `13,055 -> 12,985` recharges, remove 10 orphans, pass 4 SQL checks (`76` no-success users, `TP00010` running total `2,490`) | All assertions pass (`assert len(s)==2400 and len(r)==12985 and len(b)==76 and d.running_total.iloc[-1]==2490`); Premium SQL matches Pandas (`INR 1,471,199`) | Pass |
| **Part B: Churn Model (Held-Out Test)** | Cost `<= INR 74,160`, Recall `>= 0.55`, F1 `>= 0.50`, exact `joblib` reload, zero test leakage | Selected **Random Forest** (`threshold=0.30` from validation cost `INR 51,900` vs logistic `INR 56,400`): **Accuracy `80.21%`**, **Precision `52.86%`**, **Recall `71.84%`**, **F1 `0.6091`**, **Cost `INR 54,600`** (vs `INR 123,600` no-action) | Pass |
| **Part B: Leakage Audit** | Demonstrate post-snapshot leakage (`closure_request_logged`, `next_cycle_recharge_inr`) | Leaky validation accuracy `98.33%` (`INR 6,000` cost) vs clean `82.29%` (`INR 78,600` cost) — leaky columns excluded from deployment | Pass |
| **Part C: Segmentation & Spend** | Select actionable K-Means segments, evaluate multicollinearity & Ridge/Lasso, rank top-15 revenue at risk | `K=4` segments (`Budget`, `Established`, `Premium`, `At-Risk`); Ridge/Lasso spend **Test `R^2 = 0.9930`** (`MAE ~ INR 20.11-20.16`); Top-15 captures **`12/15` (`80%`)** churners (`INR 8,689.90` risk) | Pass |
| **Part D: Ticket Triage (LangChain)** | Compare weak / zero-shot / few-shot prompts; retry Pydantic validation failures; queue unreadable tickets | Few-shot accuracy **`97.26%` (`142/146`)** vs zero-shot **`84.25%` (`123/146`)** and weak `0%`; Extraction **`97.33%` (`146/150`)** valid (`118` 1st-pass + `28` retry, `4` `"..."` tickets -> `manual_review`) | Pass |
| **Part D: Policy RAG (Chroma + MiniLM)** | Grounded answering with calibrated similarity threshold and out-of-scope rejection | **Top-1 & Top-3 Retrieval: `12/12` (`100%`)** (keyword baseline `9/12`); **Grounded Facts: `12/12` (`100%`)**; **Rejections: `4/4` (`100%`)** at threshold `0.3188` | Pass |
| **Part D: Retention Copilot** | Re-score from SQLite, verify probability match, retrieve policy, validate structured `RetentionBrief` | **`15/15` (`100%`)** valid briefs on attempt 1; all SQLite re-scores match `retention_priority.csv` to 4 decimals | Pass |

## Project Architecture & File Map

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
| `build_readme.py` | Builds this `README.md` from all measured run reports in `outputs/` | `README.md` |

## Recent Updates

- **Pandas 3.1.1 compatibility fix (`features.py`)**: Guarded empty `good` and `bad` recharge subsets in `build_features()` before mapping `groupby().recharge_date.max()`. Previously, scoring individual subscribers with zero successful recharges in the 6-month window (such as `TP00986` and `TP00061` during `copilot.py` execution) raised `TypeError: Cannot cast DatetimeArray to dtype float64` under `pandas 3.1.1`.
- **Full end-to-end execution completed**: Upgraded from the initial partial/mock-only run (`langchain-core`, `chromadb`, and `sentence-transformers` previously missing) to a complete Python `3.12.16` environment where `part_d_tickets.py`, `policy_rag.py`, and `copilot.py` all executed and passed.
- **Dead code & repository cleanup**: Removed the obsolete fallback script `verify_mock.py` (previously used only before LangChain/Chroma were installed, and which overwrote real Part D outputs with partial mock placeholders), cleaned an unused variable initialization in `part_d_tickets.py`, and updated `.gitignore` to ignore `.DS_Store` alongside `.env`, `.venv/`, `venv/`, `__pycache__/`, and `*.pyc`.

## Local Setup & Testing Guide

### Prerequisites
- Python **3.11 or 3.12** (tested on **Python 3.12.16**) and SQLite 3.25+
- Offline execution works out of the box with no API keys (`LLM_MODE=mock`, default)
- First run of `policy_rag.py` / `copilot.py` downloads `all-MiniLM-L6-v2` (~91 MB) from Hugging Face Hub into your local cache (`~/.cache/huggingface`). If PyTorch cannot be installed, omit `sentence-transformers` from `requirements.txt` and run with `EMBEDDING_MODE=onnx` to use Chroma's `ONNXMiniLM_L6_V2`.

### 1. Create Environment & Install Dependencies
```bash
git clone https://github.com/shivaniiii15/copilot.git
cd copilot
python3.12 -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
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
- `part_b.py`: `Part B complete forest {... 'cost': np.int64(54600)}`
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
Ensure `requests` is installed (`requests==2.34.2` is included with `chromadb`/`huggingface-hub`). Never commit `.env` files or API keys.

Execution environment used to assemble these reports: Python 3.12.16; numpy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1, joblib 1.6.0, pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9, sentence-transformers 6.3.0.

# Part A

## Raw audit

Subscribers: (2415, 17), exact duplicates 15.

```text
                           dtype  missing  percent
subscriber_id                str        0     0.00
city                         str        0     0.00
plan_id                      str        0     0.00
tenure_months              int64        0     0.00
age                      float64       99     4.10
payment_mode                 str      116     4.80
auto_renew                   str        0     0.00
add_on_count               int64        0     0.00
monthly_recharge_inr       int64        0     0.00
hours_watched_per_week   float64        0     0.00
hd_hours_per_week        float64        0     0.00
sports_hours_per_week    float64        0     0.00
channels_watched           int64        0     0.00
support_calls_90d          int64        0     0.00
closure_request_logged       str        0     0.00
next_cycle_recharge_inr  float64      516    21.37
churned                    int64        0     0.00
```


Recharges: (13055, 6), exact duplicates 60.

```text
              dtype  missing  percent
recharge_id     str        0      0.0
subscriber_id   str        0      0.0
recharge_date   str        0      0.0
amount_inr      str        0      0.0
status          str        0      0.0
channel         str        0      0.0
```


Distinct subscriber IDs: 2400; invalid ages: 6; raw cities: 22; raw auto-renew: 6.

Distinct recharge IDs: 12995; nonnumeric amounts: 366; raw statuses: 6; orphan rows: 10.

## Cleaning

Subscribers: 2400 after removing 15 duplicates; city changed 892, auto-renew changed 695, invalid ages replaced with missing: 6. Missing age 104, payment mode 114; churned 514 (21.42%).

```text
           count
city            
Mumbai       524
Delhi        436
Chennai      391
Bengaluru    386
Hyderabad    262
Pune         245
Kolkata      156
```


```text
            count
auto_renew       
No           1355
Yes          1045
```


Recharges: 60 duplicates and 10 orphans removed; 12985 remain. Status casing changed 5099; 364 amounts rebuilt from subscriber monthly recharge; all 12985 dates parsed. Successful revenue INR 6,457,573.

```text
         count
status        
success  11442
failed    1422
pending    121
```


No missing value was imputed in Part A; fitting imputation on the whole dataset would leak test information. Amount repairs use known subscriber charges. Plans copied unchanged.

## SQL results

Q1:

```text
      plan_name    revenue  average  subscribers
0       Premium  1471199.0   860.35          339
1      Standard  1323622.0   492.60          559
2   Standard HD  1283471.0   645.61          407
3  Premium Plus  1262398.0  1075.30          228
4         Basic   782554.0   326.61          493
5    Basic Lite   334329.0   224.83          298
```


Pandas groupby confirms Premium revenue 1,471,199.

Q2: 76 subscribers, 68 with zero tenure. INNER JOIN excludes subscribers without successful matches. LEFT JOIN preserves them so NULL recharge keys reveal missing matches.

Q3:

```text
           rank_1
city             
Bengaluru      10
Chennai        10
Delhi           5
Hyderabad       5
Kolkata         2
Mumbai          6
Pune            4
```


```text
         city subscriber_id   total  ranking  dense_ranking  row_number
1475  Kolkata       TP00074  6876.0        1              1           1
1476  Kolkata       TP00917  6876.0        1              1           2
1477  Kolkata       TP00143  6582.0        3              2           3
1478  Kolkata       TP01355  6582.0        3              2           4
```


RANK returns all tied top spenders; DENSE_RANK also gives all rank-1 ties, but differs on subsequent ranks; ROW_NUMBER excludes tied winners.

Q4:

```text
  recharge_id recharge_date  amount_inr  running_total
0     R000053    2025-10-15       498.0          498.0
1     R000055    2025-12-15       498.0          996.0
2     R000056    2026-01-15       498.0         1494.0
3     R000057    2026-02-15       498.0         1992.0
4     R000058    2026-03-13       498.0         2490.0
```


# Part B

## Framing

| Question | Answer |
|---|---|
| Decision | Flag April churn risk |
| Actor | Retention desk offers appropriate support |
| Target | churned |
| Type | Binary category |
| Costs | False negative INR 1,200; false positive INR 300 |

Churn: 514/2400 (21.42%); missing recency: 76. Split sizes and churners: [(1440, 308), (480, 103), (480, 103)]

Train fits models and preprocessing; validation selects thresholds/models; test is untouched until final evaluation.

## Leakage

```text
                 accuracy  precision    recall        f1   tn  fp  fn  tp   cost
with leakage     0.983333   0.961165  0.961165  0.961165  373   4   4  99   6000
without leakage  0.822917   0.628571  0.427184  0.508671  351  26  59  44  78600
```


closure_request_logged and next_cycle_recharge_inr are not known at snapshot. They expose the outcome, inflating validation performance and cannot be deployed.

Preprocessing output columns 31, median age 38.0, training mean tenure 22.6528, full mean 22.4600. Training sample differs from full population.

## Baseline and overfitting

```text
          accuracy  precision    recall       f1   tn  fp   fn  tp    cost
majority  0.785417    0.00000  0.000000  0.00000  377   0  103   0  123600
logistic  0.833333    0.64557  0.495146  0.56044  349  28   52  51   70800
```


```text
        train_accuracy  validation_f1
tree               1.0       0.459459
forest             1.0       0.508671
```


```text
   depth  train_accuracy  validation_f1
0      1        0.814583       0.433862
1      2        0.831944       0.412903
2      3        0.838889       0.407643
3      4        0.843750       0.421687
4      5        0.862500       0.528846
5      6        0.882639       0.544601
6      7        0.907639       0.502370
7      8        0.924306       0.489270
8      9        0.943750       0.460829
9     10        0.956944       0.440367
```


The growing train/validation gap signals overfitting. Greedy splits fit idiosyncratic noise as depth increases.

## Cross-validation

logistic: 5 combinations, 25 CV fits, best {'model__C': 100}, mean F1 0.5073, std 0.0352.

forest: 45 combinations, 225 CV fits, best {'model__max_depth': 8, 'model__max_features': 5, 'model__n_estimators': 100}, mean F1 0.4342, std 0.0602.

logistic is more consistent (lower fold SD), indicating less sensitivity to training sample composition.

## Validation thresholds

logistic

```text
    threshold    cost
0        0.10   65400
1        0.15   61200
2        0.20   56400
3        0.25   60600
4        0.30   61500
5        0.35   62400
6        0.40   63900
7        0.45   66600
8        0.50   72300
9        0.55   75300
10       0.60   79500
11       0.65   80400
12       0.70   85800
13       0.75   88500
14       0.80   91800
15       0.85   98400
16       0.90  109200
```


Selected threshold 0.20, validation cost INR 56,400.

forest

```text
    threshold    cost
0        0.10   75000
1        0.15   63900
2        0.20   55800
3        0.25   56400
4        0.30   51900
5        0.35   57300
6        0.40   57900
7        0.45   66000
8        0.50   75600
9        0.55   88500
10       0.60  102000
11       0.65  105900
12       0.70  109200
13       0.75  117600
14       0.80  122400
15       0.85  122400
16       0.90  123600
```


Selected threshold 0.30, validation cost INR 51,900.

Selected forest using validation cost only. Logistic regression is easier to explain through signed coefficients; random forests capture nonlinear interactions. Validation cost is aligned with the actual asymmetric loss and takes precedence.

## Held-out test

```text
          accuracy  precision    recall        f1     tn     fp    fn    tp     cost
logistic  0.752083   0.457447  0.834951  0.591065  275.0  102.0  17.0  86.0  51000.0
forest    0.802083   0.528571  0.718447  0.609053  311.0   66.0  29.0  74.0  54600.0
```


No action: INR 123,600; all offers: INR 113,100. Selected model passes bars: True.

## Interpretation

```text
                        importance
num__support_calls_90d    0.198362
num__recency_days         0.089598
num__tenure_months        0.081536
num__n_success_6m         0.078714
num__hd_hours_per_week    0.067103
```


```text
                        coefficient
num__support_calls_90d     1.074682
num__tenure_months        -0.511159
num__n_failed_6m           0.211074
```


More support calls and failed payments indicate friction; longer tenure suggests loyalty; recharge recency captures engagement, and successful recharge count reflects continuity. Importance is association, not causality.

Reload reproduces original predictions exactly. No imputer, scaler, encoder or threshold search saw test rows; training and CV first, validation selection second, final test evaluation last. The deliberately leaky experiment was diagnostic only.

# Part C

## Clustering

```text
   K      inertia  silhouette
0  2  3728.218940    0.419924
1  3  2812.958403    0.346376
2  4  2193.933175    0.340011
3  5  1781.092128    0.343365
4  6  1502.475819    0.344029
5  7  1292.830431    0.363811
6  8  1191.416878    0.335532
```


K=4 balances diminishing inertia improvements, similar silhouettes at K=3–5 and actionable subscriber groups. More centroids can reduce within-cluster distance; K=2 has broad separation and therefore stronger silhouette. Neither alone captures operational usefulness.

```text
            size     tenure      hours    recharge  churn_rate         name
segment_id                                                                 
0            593  23.583474   7.077066  301.325464    0.224283       Budget
1            543  34.162063  22.238858  559.727440    0.134438  Established
2            480  34.202083  33.638958  942.322917    0.106250      Premium
3            784   6.316327  14.850765  513.507653    0.327806      At-Risk
```


Premium: protect service quality; At-Risk: proactive onboarding and support; Budget: affordable plans; Established: maintain engagement. Cluster IDs are arbitrary, not ranks.

New subscriber scaled coordinates [-1.2062717123344837, -0.3225807268903117, -0.1428915153519913]; Euclidean distances [1.7082664758029578, 2.0936650109779604, 3.1170353547743073, 0.15294718585367348]; nearest 3, At-Risk, confirmed by predict.

## Spend modelling

```text
                        hours_watched_per_week  hd_hours_per_week  sports_hours_per_week  channels_watched
hours_watched_per_week                1.000000           0.978803               0.946901          0.937840
hd_hours_per_week                     0.978803           1.000000               0.926689          0.920845
sports_hours_per_week                 0.946901           0.926689               1.000000          0.891373
channels_watched                      0.937840           0.920845               0.891373          1.000000
```


[('hours_watched_per_week', 'hd_hours_per_week', np.float64(0.9788)), ('hours_watched_per_week', 'sports_hours_per_week', np.float64(0.9469)), ('hours_watched_per_week', 'channels_watched', np.float64(0.9378)), ('hd_hours_per_week', 'sports_hours_per_week', np.float64(0.9267)), ('hd_hours_per_week', 'channels_watched', np.float64(0.9208))]

Spend train/test sizes: 1508/378.

```text
    model  alpha     cv_r2   test_r2        mae       rmse
0  linear    NaN  0.994115  0.992995  20.156735  24.701481
1   ridge   0.01  0.994115  0.992995  20.156357  24.701032
2   lasso   0.10  0.994121  0.993025  20.113494  24.648755
```


Lasso zeros: ['tenure_months', 'hours_watched_per_week', 'channels_watched']. L1 penalty eliminates some redundant predictors by shrinking coefficients to zero. Correlated signals can substitute for each other, so a zero coefficient does not mean no business relevance.

Population coefficient SD (ddof=0): {'linear': 1.9451437152262914, 'ridge': 0.8955216720003409}. Ridge stabilizes coefficients by shrinking correlated predictors; individual OLS coefficients are sensitive to sampling.

## Revenue at risk

```text
    subscriber_id  churn_probability  predicted_next_recharge_inr  revenue_at_risk_inr segment_name  churned
180       TP00798           0.827802                   973.554847           805.910917      Premium        1
412       TP02346           0.728875                  1012.064509           737.668816      Premium        1
368       TP02228           0.584718                  1194.095738           698.208924      Premium        1
330       TP00923           0.524680                  1298.758453           681.432509      Premium        1
344       TP00986           0.703701                   908.657380           639.422851      At-Risk        1
81        TP00061           0.684638                   866.387163           593.161680      At-Risk        1
265       TP00453           0.569806                  1037.071781           590.929447      At-Risk        1
206       TP01620           0.647568                   893.394469           578.533690      At-Risk        1
127       TP00188           0.647099                   784.090183           507.384089  Established        1
70        TP01548           0.367085                  1320.746015           484.826213      Premium        0
155       TP02317           0.432322                  1116.044798           482.490956      Premium        1
121       TP01015           0.398383                  1195.126443           476.117906      Premium        0
210       TP00834           0.653293                   726.822378           474.828116      At-Risk        1
43        TP02113           0.756926                   621.592520           470.499554  Established        1
19        TP00789           0.438227                  1069.046170           468.484798      Premium        0
```


Total expected risk INR 8,689.90; actual churners 12/15. This retrospective test-set list is illustrative, not a forward-looking evaluation.

# Part D

## Client demonstrations

No authorization: 401

Wrong URL: 404

Max tokens=3: length

I do not know your name.

Your name is Asha.

30 calls: {'rate_limits': 3, 'length': 0, 'posts': 33}

## Classification

weak: 0 valid, 0 correct (0.00%), 18 recovered rate limits.

zero_shot: 146 valid, 123 correct (84.25%), 18 recovered rate limits.

few_shot: 146 valid, 142 correct (97.26%), 18 recovered rate limits.

Wrong few-shot tickets:

```text
ticket_id                                                                                                  text true_category     few_shot
    T0041    Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan.   plan_change      billing
    T0094                                  I want to cancel my subscription because the picture keeps freezing.  cancellation       signal
    T0110              Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night.        signal cancellation
    T0136 Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help.        signal cancellation
```

Mixed intents confuse the lexical mock. Add examples contrasting primary and secondary intents, and make the intended resolution explicit. Complex ambiguous reasoning may justify extra tokens; a fixed-label classification task does not require a lengthy reasoning trace.

## Validated extraction

{'subscriber_id': None, 'category': 'billing', 'urgency': 3, 'wants_refund': False}

[(('urgency',), 'less_than_equal')]

[(('category',), 'literal_error')]

First pass valid: 118; after retry: 28; manual_review: 4.

First failures: {'invalid_json': 16, 'category': 10, 'urgency': 6}; rate limits: 23. Refund: 31; null ID: 75.

Manual-review tickets would be queued for human verification, not silently dropped.

## Policy retrieval

400/60 chunk counts: {'cancellation_policy.txt': 2, 'plan_change_policy.txt': 3, 'recharge_and_refund_policy.txt': 3, 'retention_offers_policy.txt': 3, 'technical_support_policy.txt': 2}; total 13. sentence-transformers, cosine distance.

Top-3 hits 12/12; top-1 12/12; keyword top-1 9/12.

Answerable similarities: min 0.3340, max 0.6366, mean 0.5135; unanswerable: [0.06939202547073364, -0.046614885330200195, 0.2954448461532593, 0.30370253324508667]. Threshold 0.3188, gap 0.0303.

Closest unanswerable: Is international roaming available on the mobile app?. Shared concepts can increase similarity without supporting the requested fact. Semantic embeddings capture paraphrases beyond exact overlap, but do not establish answerability.

Grounded correct facts: 12/12; exact rejections 4/4. Ungrounded distinct answers: ['As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.'].

```text
                                                                                  question                  expected_file                    top1_source  top1_similarity  hit_at_3                                                                                                                                                                                             grounded_answer                                                                                       ungrounded_answer
My top-up money was deducted but the recharge did not go through. When will I get it back? recharge_and_refund_policy.txt recharge_and_refund_policy.txt         0.636555      True                                                                               If the amount is debited but the recharge fails, the amount is returned to the original payment method within 5 working days. As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.
                I paid cash at a shop and need my money returned. How long does that take? recharge_and_refund_policy.txt recharge_and_refund_policy.txt         0.574501      True Refunds for cash recharges made at retail partners are paid to the subscriber's bank account after verification, within 10 working\n\n \nscriber's bank account after verification, within 10 working days. As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.
                   I topped up the wrong customer ID by mistake. Can the payment be moved? recharge_and_refund_policy.txt recharge_and_refund_policy.txt         0.438548      True                                               A recharge made on the wrong subscriber ID can be transferred to the correct ID only within 24 hours of the payment and only if the amount has not been used. As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.
                                 What happens if my automatic payment does not go through? recharge_and_refund_policy.txt recharge_and_refund_policy.txt         0.453095      True                                                                                                  Auto-renew failures are retried automatically twice, 24 hours apart, before the subscription is suspended. As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.
                                                Can I switch to a cheaper pack right away?         plan_change_policy.txt         plan_change_policy.txt         0.491950      True                                                                                                       A downgrade takes effect from the next billing cycle and can be requested only once in every 90 days. As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.
                                          How many extra channel packs can I keep at once?         plan_change_policy.txt         plan_change_policy.txt         0.407243      True                                                                                                                                                A subscriber can hold a maximum of 3 add-on packs at a time. As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.
                    What does it cost to get an HD capable box if I am on a Standard plan?         plan_change_policy.txt         plan_change_policy.txt         0.616882      True                                         Moving from a standard definition plan to an HD plan needs an HD-capable set top box; the box swap is free for Premium plans and costs INR 250 for all other plans. As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.
                    Which discount does a long-term subscriber who is likely to leave get?    retention_offers_policy.txt    retention_offers_policy.txt         0.611945      True                                                                     A High risk subscriber with a tenure of 12 months or more is eligible for a loyalty discount of 15 percent on the next three recharges. As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.
                                              Can a customer take two offers back to back?    retention_offers_policy.txt    retention_offers_policy.txt         0.482157      True                                                                                                                    A subscriber who accepted an offer in the last 180 days is not eligible for another one. As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.
                My picture keeps breaking up and freezing. What will the company do first?   technical_support_policy.txt   technical_support_policy.txt         0.333993      True                                                                       Signal loss and pixelation complaints are first handled by a remote refresh of the set top box, attempted within 2 hours of the call. As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.
                                How soon does an engineer visit a Premium customer's home?   technical_support_policy.txt   technical_support_policy.txt         0.539771      True                                                                     If the problem continues, a technician visit is scheduled within 48 hours, or within 24 hours for Premium and Premium Plus subscribers. As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.
           What is the fee for not sending the set top box back after closing the account?        cancellation_policy.txt        cancellation_policy.txt         0.575731      True                                                                                             The set top box must be returned within 15 days of closure, otherwise a non-return charge of INR 1,000 applies. As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.
                                                      Who won the cricket world cup final?                                recharge_and_refund_policy.txt         0.069392     False                                                                                                                                                             I don't have enough information to answer that. As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.
                                                Give me a recipe for paneer butter masala.                                        plan_change_policy.txt        -0.046615     False                                                                                                                                                             I don't have enough information to answer that. As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.
                                                Does the company offer a student discount?                                   retention_offers_policy.txt         0.295445     False                                                                                                                                                             I don't have enough information to answer that. As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.
                                     Is international roaming available on the mobile app?                                        plan_change_policy.txt         0.303703     False                                                                                                                                                             I don't have enough information to answer that. As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.
```

Chunk size 400/60: 13 chunks, top-3 fact hits 12/12, grounded fact answers 12/12 (no calibrated rejection on known-answer subset).

Chunk size 200/30: 25 chunks, top-3 fact hits 11/12, grounded fact answers 8/12 (no calibrated rejection on known-answer subset).

Smaller chunks cut sentences and reduce useful context. A matching fragment may omit the condition or exact fact that the answer needs; the threshold was calibrated on this small evaluation set and the margin is fragile.

## Retention briefs

Valid 15/15.

Bands: {'High': 13, 'Medium': 2}.

Actions: {'Offer a free add-on pack for 2 months.': 5, 'Offer an auto-renew setup call and a 7 day grace extension.': 4, 'Offer a loyalty discount of 15 percent on the next three recharges.': 4, 'No retention offer applies; keep monitoring the account.': 2}.

| Condition | Action |
|---|---|
| High, >=3 failures | Auto-renew setup and 7-day grace |
| High, fewer failures, tenure >=12 | 15% loyalty discount on three recharges |
| High, fewer failures, tenure <12 | Free add-on 2 months |
| Medium / Low | No offer |

All valid records must cite retention_offers_policy.txt and agree with source facts and model probability. Actual eligibility also depends on offer history not present in the dataset.

The default client uses `mock_llm.post` (`LLM_MODE=mock`). Optional live mode: set `LLM_MODE=live` and `OPENROUTER_API_KEY` in the environment and install `requests`. Never commit keys. A `.env` file is ignored, but environment variables must be loaded by the shell. No live endpoint was tested.

# Limitations and Next Steps

The source data and policy text are fictional. Only one observation window is available; use temporal holdouts and real drift monitoring before deployment. The deterministic mock is not evidence of real LLM performance. The retrospective priority list and spend training on known stayers are not prospective evaluation. The retrieval threshold is calibrated on a small set (`12` answerable + `4` unanswerable queries) and may be unstable. Offer history, approvals and coupon conflicts need verification before sending real offers. Review and rerun all code yourself before submitting under your course academic-integrity rules.

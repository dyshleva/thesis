## Overview

Performance marketing on Meta platforms (Facebook and Instagram) relies on advertising creatives as the primary growth driver, but the production of new creatives is mostly an intuition-based process. At scale, hundreds of creative ideas are considered each planning cycle, and the existing evaluation framework does not match that volume — leading to missed growth opportunities, inefficient budget utilisation, and inconsistent decisions across teams.

This work develops and validates an **explainable pre-launch ranking tool** on a dataset of **27,573 creatives** delivered through Meta Business Suite by a fashion subscription e-commerce product over twenty months. The task is formulated as a **ranking problem** evaluated under a **rolling bi-weekly backtest** that mirrors the team's planning cadence, with **Precision@K** as the primary metric.

After benchmarking five model families across three imbalance-handling strategies and Optuna-tuning the finalists, an L2-regularised logistic regression with Bloom-filter feature selection reaches **Precision@100 = 0.245** — a **2.9× lift over random ordering** and roughly a **3× improvement over the team's intuition-driven prioritisation**.

The selected model is deployed as a **Streamlit application** with three functions: `rank`, `explain` (per-creative SHAP waterfall), and `suggest` (cost-adjusted single-attribute recommendation).

---

## Repository structure

```
thesis_codes/
├── data_prep.ipynb              # Cleaning, deduplication, and feature engineering
├── ex1_baseline.ipynb           # Model × imbalance-strategy benchmark (13 combos)
├── ex2_pareto.ipynb             # Bloom-filter (Pareto) topic/conception encoding
├── ex2_1_lasso.ipynb            # Lasso feature-selection alternative
├── ex5_tool_prototype.ipynb     # Final model + SHAP + suggest engine prototype
├── marketing_tool/              # Production Streamlit application
│   ├── streamlit_app.py         #   Main app: rank / explain / suggest
│   └── requirements.txt         #   Python dependencies
└── produced files/              # Cached models, encoders, and figures
```

---

## Key results

| Configuration                                      | Strategy        | P@100  | Lift   |
| -------------------------------------------------- | --------------- | ------ | ------ |
| **Logistic Regression** (Bloom-filter θ=15, tuned) | No correction   | **0.2450** | **2.9×** |
| Random Forest (Bloom-filter θ=40, tuned)           | Class-weight    | 0.2288 | 2.7×   |
| ExtraTrees (Bloom-filter θ=40, tuned)              | Class-weight    | 0.2337 | 2.8×   |
| XGBoost (Lasso, tuned)                             | No correction   | 0.2413 | 2.9×   |
| LightGBM (Bloom-filter θ=40, tuned)                | Class-weight    | 0.2300 | 2.7×   |

Evaluation: rolling bi-weekly backtest, mean over the last 8 target periods.

---

## Running the Streamlit tool

```bash
cd marketing_tool
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The app opens in the browser and accepts:

- a **CSV** with `ad_name` column, or
- a **manual list** of `ad_name` strings pasted into the text area.

Each creative is then ranked, explained, and (optionally) improved through the `suggest` function.

The `ad_name` follows the structured format used by the marketing team:

```
date_designerInitials_format_headline_grid_cta_conception_topic_id_language_resize_creativeType
```

---

## Reproducing the experiments

The experiments are organised as standalone Jupyter notebooks. Run them in this order:

1. `data_prep.ipynb` — produces the cleaned dataset.
2. `ex1_baseline.ipynb` — runs the 13-combination benchmark. Includes bi-weekly indexing and cold-start handling experiments.
3. `ex2_pareto.ipynb` (threshold exsperiment) and `ex2_1_lasso.ipynb`(lasso experiment) — feature-encoding and parameter hypertuning experiments.
4. `ex5_tool_prototype.ipynb` — fits the final model and exports artifacts consumed by the Streamlit app.

The dataset itself is **not** included in this repository for confidentiality reasons.

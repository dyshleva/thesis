"""
Marketing decision-support tool - local Streamlit app.

Two capabilities:
  1. Rank    - upload a batch of creatives (or paste ad_names); the tool
                parses each ad_name into its attributes and scores it under
                the champion (trained on the entire historical dataset).
  2. Suggest - enter one ad_name; the tool parses it, scores it, and proposes
                the single-attribute change with the best Δ / difficulty.

Run:
    streamlit run marketing_tool/streamlit_app.py
"""
from __future__ import annotations

                                                                        
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import logging
for _lg in ("streamlit", "streamlit.runtime.scriptrunner_utils.script_run_context",
            "streamlit.runtime.state.session_state_proxy"):
    logging.getLogger(_lg).setLevel(logging.ERROR)

import json
import re
from collections import namedtuple
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


                                                                          
                    
                                                                          
st.set_page_config(
    page_title="Creative Decision Support",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main .block-container { max-width: 1280px; padding-top: 2rem; }
        h1, h2, h3 { letter-spacing: -0.01em; }
        div[data-testid="stMetric"] {
            background: #F7F9FC;
            border: 1px solid #E4E9F2;
            padding: 12px 18px;
            border-radius: 8px;
        }
        .stTabs [data-baseweb="tab-list"] { gap: 4px; }
        .stTabs [data-baseweb="tab"] {
            padding: 10px 20px; background: #F7F9FC;
            border-radius: 6px 6px 0 0;
        }
        .stTabs [aria-selected="true"] {
            background: #4C78A8 !important; color: white !important;
        }
        .brief-card {
            background: #F7F9FC;
            border-left: 4px solid #4C78A8;
            padding: 12px 16px; border-radius: 4px;
            margin-bottom: 16px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


                                                                          
         
                                                                          
ROOT            = Path(__file__).resolve().parent.parent
                                                                              
                                                             
                                                                         
                                                                       
                                                                        
                          
_DATA_CANDIDATES = [
    ROOT / "clean_df_full.csv",                                                                   
    ROOT.parent / "clean_df_full.csv",                                                   
]
DATA_PATH       = next((p for p in _DATA_CANDIDATES if p.exists()), _DATA_CANDIDATES[0])
TUNED_JSON      = ROOT / "ex2_tuned_hyperparams.json"
CHAMPION_KEY    = "LogReg | No correction | thr=15"
TARGET          = "high_spend"
DATE_COL        = "date"
RANDOM_STATE    = 42
THR             = 15

                                                                            
                                                                          
                                                                        
TRAIN_CUTOFF    = pd.Timestamp("2025-12-15")

MIN_IMPROVEMENT = 0.01
MIN_SUPPORT     = 30
TIE_TOLERANCE   = 0.002

HEADLINE_FLAG_COLS = [
    "headline_has_number", "headline_is_question", "headline_has_question_word",
    "headline_has_curiosity_phrase", "headline_has_direct_benefit_language",
    "headline_has_list_language", "headline_has_personalization",
    "headline_has_problem_solution_language", "headline_has_transformation_language",
]
FLAG_ABBREV = {
    "headline_has_number":                    "number",
    "headline_is_question":                   "question",
    "headline_has_question_word":             "question_word",
    "headline_has_curiosity_phrase":          "curiosity",
    "headline_has_direct_benefit_language":   "benefit",
    "headline_has_list_language":             "list",
    "headline_has_personalization":           "personal",
    "headline_has_problem_solution_language": "problem_solution",
    "headline_has_transformation_language":   "transformation",
}

                                                                    
                                                                          
                                         
DIFFICULTY = {
    "day_of_week":       1,                
    "cta_family":        2,                
    "headline":          1,                  
    "language":          3,                 
    "grid":              4,               
    "resize_type":       4,               
    "designer_initials": 4,              
    "conception":        5,                       
    "format":            6,                              
    "creative_type":     6,
}
DIFFICULTY_LABELS = {1: "Very easy", 2: "Easy", 3: "Moderate",
                      4: "Hard", 5: "Very hard", 6: "Extreme"}


                                                                           
                                                                           
                                                             
                                                
FEATURE_DESCRIPTIONS = {
                                
    "conception_prior_high_spend_rate":         "Historical success rate of this conception",
    "topic_prior_high_spend_rate":              "Historical success rate of this topic",
    "format_prior_high_spend_rate":             "Historical success rate of this format",
    "grid_prior_high_spend_rate":               "Historical success rate of this grid layout",
    "language_prior_high_spend_rate":           "Historical success rate for this language",
    "creative_type_prior_high_spend_rate":      "Historical success rate of this creative type",
    "resize_type_prior_high_spend_rate":        "Historical success rate of this aspect ratio",
    "designer_initials_prior_high_spend_rate":  "Historical success rate of this designer",
    "cta_family_prior_high_spend_rate":         "Historical success rate of this CTA family",
                                 
    "is_new_topic":                             "Topic is brand-new this period",
    "is_new_conception":                        "Conception is brand-new this period",
    "is_new_conception_topic_combo":            "This conception × topic combo is brand-new",
    "days_since_topic_first_seen":              "Days since topic first appeared",
    "days_since_conception_first_seen":         "Days since conception first appeared",
    "times_seen_last_30d":                      "Times this conception × topic combo was tried in the last 30 days",
                           
    "headline_has_number":                      "Headline contains a number",
    "headline_is_question":                     "Headline is phrased as a question",
    "headline_has_question_word":               "Headline uses a question word (what / why / how)",
    "headline_has_curiosity_phrase":            "Headline uses a curiosity phrase",
    "headline_has_direct_benefit_language":     "Headline promises a direct benefit",
    "headline_has_list_language":               "Headline uses list language (top 5, 3 ways, …)",
    "headline_has_personalization":             "Headline addresses the reader (you / your)",
    "headline_has_problem_solution_language":   "Headline frames a problem / solution",
    "headline_has_transformation_language":     "Headline promises transformation",
                         
    "headline_word_count":                      "Headline word count",
    "headline_char_length":                     "Headline character length",
    "headline_avg_word_length":                 "Average headline word length",
    "headline_exclamation_count":               "Number of ! in headline",
    "headline_question_mark_count":             "Number of ? in headline",
    "headline_colon_count":                     "Number of : in headline",
}

                                                                           
_CAT_PREFIX_LABEL = {
    "topic_thr_":         "Topic",
    "conception_thr_":    "Conception",
    "format_":            "Format",
    "grid_":              "Grid",
    "language_":          "Language",
    "creative_type_":     "Creative type",
    "resize_type_":       "Aspect ratio",
    "cta_family_":        "CTA family",
    "dow_":               "Day of week",
    "day_of_week_":       "Day of week",
}


def humanize_feature(feature: str) -> str:
    """Translate a raw feature name into a short human-readable description.
    Falls back to the feature name unchanged if no rule matches."""
    if feature in FEATURE_DESCRIPTIONS:
        return FEATURE_DESCRIPTIONS[feature]
    for pfx, label in _CAT_PREFIX_LABEL.items():
        if feature.startswith(pfx):
            tail = feature[len(pfx):]
            if tail.endswith("_other"):
                return f"{label} = {tail.rsplit('_', 1)[0]} (unseen → routed to `*_other`)"
            return f"{label} = {tail}"
    return feature

ATTRS_WITH_PRIOR = {
    "conception":        "conception_prior_high_spend_rate",
    "format":            "format_prior_high_spend_rate",
    "grid":              "grid_prior_high_spend_rate",
    "language":          "language_prior_high_spend_rate",
    "creative_type":     "creative_type_prior_high_spend_rate",
    "resize_type":       "resize_type_prior_high_spend_rate",
    "designer_initials": "designer_initials_prior_high_spend_rate",
}


                                                                          
                                                 
                                                                          
Lookups = namedtuple("Lookups", [
    "prior_lookup", "first_period", "first_date",
    "first_combo_period", "combo_dates",
    "value_counts", "target_base_rate",
])

def _threshold_keep(series, min_obs):
    """Collect categories that meet the minimum observation threshold."""
    counts = series.fillna("__missing__").value_counts()
    return set(counts[counts >= min_obs].index)

def _apply_threshold(series, keep, other_label):
    """Map rare or unseen categories into the fallback other label."""
    s = series.fillna("__missing__")
    return s.where(s.isin(keep), other=other_label)

def build_features_at_threshold(tr, te, min_obs, base_cols):
    """Build aligned train and test features for the chosen Pareto threshold."""
    X_tr = tr[base_cols].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)
    X_te = te[base_cols].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)
    tr_r = tr.reset_index(drop=True)
    te_r = te.reset_index(drop=True)
    keep_sets = {}
    for col in ["topic", "conception"]:
        keep = _threshold_keep(tr_r[col], min_obs)
        keep_sets[col] = keep
        other_label = f"{col}_other"
        tr_col = _apply_threshold(tr_r[col], keep, other_label)
        te_col = _apply_threshold(te_r[col], keep, other_label)
        dummies_tr = pd.get_dummies(tr_col, prefix=f"{col}_thr", dtype=int)
        dummies_te = pd.get_dummies(te_col, prefix=f"{col}_thr", dtype=int)
        dummies_te = dummies_te.reindex(columns=dummies_tr.columns, fill_value=0)
        X_tr = pd.concat([X_tr, dummies_tr], axis=1)
        X_te = pd.concat([X_te, dummies_te], axis=1)
    return X_tr, X_te, list(X_tr.columns), keep_sets


                                                                          
                                                                        
                                                                          
                           
                                                                                           
                                                                                        
 
               
                
                             
                  
                                               
                                   
                               
                              
                      
                 
                    
                                                                          

CREATIVE_TYPE_PATTERNS = [
    ("hookcreatorscriptvisual", "hookcreatorscriptvisual"),
    ("fullcreatorvisual",       "fullcreatorvisual"),
    ("hookscript",              "hookscript"),
    ("fullscript",              "fullscript"),
    ("fullcreator",             "fullcreator"),
    ("vercolour",               "vercolour"),
    ("verbackground",           "verbackground"),
    ("veroutfit",               "veroutfit"),
    ("ref",                     "ref"),
    ("ada",                     "ada"),
    ("org",                     "org"),
    ("ver",                     "ver"),
]

_RECORD_ID_RE = re.compile(r"^rec[a-zA-Z0-9]{10,}$")


def _normalize_resize_type(raw):
    """Bucket raw resize_type tokens into the 5 canonical categories used by
    training data (per data_prep.ipynb Section 5, cell with `np.select`):
        reel | post | story | portrait | horizontal

    Anything that doesn't prefix-match is nullified so the model imputes it.
    Example: `postver` → `post`, `reelv2` → `reel`, `horisontical` → `horizontal`.
    """
    if not raw: return None
    r = str(raw).lower()
    if r.startswith("reel"):       return "reel"
    if r.startswith("post"):       return "post"
    if r.startswith("story"):      return "story"
    if r.startswith("portrait"):   return "portrait"
    if r.startswith("horizontal"): return "horizontal"
    if r.startswith("horisontical"):                                 
        return "horizontal"
    return None


def _smart_reassign(out: dict, known_values: dict) -> dict:
    """After positional parse, sanity-check each categorical value against the
    set of values actually seen in training. If a value doesn't belong to the
    field it landed in but matches another field's known set, migrate it.
    Values that belong nowhere become None (imputer handles them)."""
                                                                              
                                 
    for field in ["conception", "topic", "grid", "cta", "language",
                  "format", "resize_type", "creative_type"]:
        val = out.get(field)
        if val is None or val == "": continue
        known_self = known_values.get(field, set())
        if not known_self: continue                                        
        if val in known_self: continue                  

                                                              
        migrated = False
        for other in ["grid", "conception", "topic", "format",
                      "cta", "resize_type", "creative_type"]:
            if other == field: continue
            known_other = known_values.get(other, set())
            if val not in known_other: continue
            other_val = out.get(other)
                                                                       
            if other_val is None or other_val not in known_values.get(other, set()):
                out[other] = val
            out[field] = None
            migrated = True
            break
        if not migrated:
            out[field] = None
    return out


def parse_ad_name(ad_name: str, known_values: dict | None = None) -> dict:
    """Split an ad_name into brief attributes using the data_prep convention,
    then validate each categorical against known training values.

    Example input:
        2023-08-06_MY_Image_Affordable-WG-WCTA_Poster_Money_recd17ze3JIC36uzk_eng_postver

    - Airtable-style record IDs (rec + 10+ alphanumeric chars) are stripped
      before positional parsing.
    - If the positional slot produces a value that isn't in the training set
      for its field (e.g. `Poster` as conception when it's actually a grid),
      the value is migrated to the matching field or nullified.
    """
    out = {"ad_name": ad_name}
    if not ad_name or not isinstance(ad_name, str):
        return out

    raw_parts = ad_name.split("_")
    parts = [p for p in raw_parts if not _RECORD_ID_RE.match(p)]

                           
    if len(parts) >= 1:
        try:
            out["date"] = pd.to_datetime(parts[0], errors="coerce")
        except Exception:
            out["date"] = pd.NaT
    if len(parts) >= 2:
        out["designer_initials"] = parts[1] or None
    if len(parts) >= 3:
        out["format"] = parts[2] or None

                                     
    if len(parts) >= 4:
        hgc = parts[3]
        hgc_parts = hgc.split("-")
        if len(hgc_parts) >= 3:
            out["grid"]     = hgc_parts[-2]
            out["cta"]      = hgc_parts[-1]
            out["headline"] = "".join(hgc_parts[:-2])
        elif len(hgc_parts) == 2:
            out["grid"]     = hgc_parts[0]
            out["cta"]      = hgc_parts[1]
            out["headline"] = ""
        else:
            out["headline"] = hgc

                                                            
    n = len(parts)
    if n >= 2:
        out["language"] = parts[-2] or None
    if n >= 1:
        last = parts[-1]
        if "-" in last:
            rparts = last.split("-")
            raw_resize = rparts[-2] if len(rparts) >= 2 else last
        else:
            raw_resize = last or None
                                                                      
                                                                         
                                                    
        rt_low = (raw_resize or "").lower()
        for pattern, value in CREATIVE_TYPE_PATTERNS:
            if pattern in rt_low:
                out["creative_type"] = value
                break
                                                                         
                                                                            
                                                                  
        out["resize_type"] = _normalize_resize_type(raw_resize)
    if n >= 4:
        out["topic"] = parts[-3] or None                                    
    if n >= 5:
        out["conception"] = parts[-4] or None                   

                                                                  
    if out.get("language") and out["language"].lower().startswith("en"):
        out["language"] = "en"

                                                                         
                                                                        
    if known_values:
        _smart_reassign(out, known_values)

                                                           
    out.update(compute_headline_flags(out.get("headline", "")))

    return out


                                                                           
_QUESTION_WORDS = {"what", "why", "how", "when", "where", "who", "which"}
_CURIOSITY_PHRASES = [
    "secret", "nobody tells", "you wont believe", "you won't believe",
    "what nobody", "the truth about", "things you didn", "why most",
    "thats why", "that's why", "reason why", "reasons you",
]
_BENEFIT_TOKENS = [
    "save", "boost", "grow", "earn", "faster", "easier", "without",
    "effortless", "fix", "stop", "get ", "unlock",
]
_LIST_PATTERNS = [
    r"\btop\s*\d+\b", r"\b\d+\s*ways\b", r"\b\d+\s*reasons\b",
    r"\b\d+\s*steps\b", r"\b\d+\s*tips\b", r"\b\d+\s*things\b",
]
_PROBLEM_SOLUTION_TOKENS = [
    "problem", "struggle", "tired of", "stuck", "no more",
    "fix", "solve", "solution",
]
_TRANSFORMATION_TOKENS = [
    "turn into", "become", "unlock", "transform", "change your",
    "from ", "into a", "master",
]
_PERSONAL_TOKENS = [" you ", " your ", "yours", "you're", "youve", "you've"]


def _has_any(text_low: str, tokens: list) -> int:
    """Return 1 if any token is present in the lowercased text."""
    return int(any(t in text_low for t in tokens))

def compute_headline_flags(headline: str) -> dict:
    """Compute the 8-9 binary headline flags from raw headline text.

    The training data was built by similar keyword rules in
    `data_prep.ipynb` Section "Better headline features". Approximated here;
    the exact regexes live in the notebook and aren't exported. The model
    tolerates the approximation because each flag is re-binarised at fit time.
    """
    t = headline or ""
    t_low = " " + t.lower() + " "
                                                         
    t_spaced = " " + re.sub(r"(?<=[a-z])(?=[A-Z])", " ", t).lower() + " "

    flags = {
        "headline_has_number":                       int(bool(re.search(r"\d", t))),
        "headline_is_question":                      int(t.strip().endswith("?")),
        "headline_has_question_word":                int(any(w in t_spaced for w in (f" {w} " for w in _QUESTION_WORDS))),
        "headline_has_curiosity_phrase":             _has_any(t_spaced, _CURIOSITY_PHRASES),
        "headline_has_direct_benefit_language":      _has_any(t_spaced, _BENEFIT_TOKENS),
        "headline_has_list_language":                int(any(re.search(p, t_spaced) for p in _LIST_PATTERNS)),
        "headline_has_personalization":              _has_any(t_spaced, _PERSONAL_TOKENS),
        "headline_has_problem_solution_language":    _has_any(t_spaced, _PROBLEM_SOLUTION_TOKENS),
        "headline_has_transformation_language":      _has_any(t_spaced, _TRANSFORMATION_TOKENS),
    }
    return flags


def pattern_to_label(pattern_tuple):
    """Convert a binary headline-flag tuple into a short readable label."""
    on = [FLAG_ABBREV.get(c, c) for c, v in zip(HEADLINE_FLAG_COLS, pattern_tuple) if int(v) == 1]
    return "(none)" if not on else "(" + ", ".join(on) + ")"

def brief_pattern(brief):
    """Extract the headline-flag tuple from a brief dictionary."""
    return tuple(int(brief.get(c, 0)) if pd.notna(brief.get(c, 0)) else 0 for c in HEADLINE_FLAG_COLS)


                                                                          
                                                              
                                                                          
@st.cache_resource(show_spinner="Loading data and training champion (one-time, ~30s)...")
def bootstrap_champion():
    """Load training data, fit the champion model, and build scoring lookups."""
                                                                             
                                                                           
                                                                        
                                                                        
                                  
    full_df = pd.read_csv(DATA_PATH, low_memory=False)
    full_df["date"] = pd.to_datetime(full_df["date"], errors="coerce")
    full_df = full_df[full_df["date"].notna()].sort_values("date").reset_index(drop=True)
    full_df["biweekly_period"] = (
        full_df["date"].dt.to_period("M").astype(str)
        + "-H" + np.where(full_df["date"].dt.day <= 15, "1", "2")
    )
                                                                            
                                                     
    for c in full_df.columns:
        s = full_df[c]
        if s.dtype == "object":
            uniq = set(s.dropna().astype(str).str.lower().unique())
            if uniq <= {"true", "false"}:
                full_df[c] = s.astype(str).str.lower().map({"true": 1, "false": 0}).astype("Int64")

                                                                 
                                                                                
                                                                      
                                      
    df = full_df[full_df["date"] < TRAIN_CUTOFF].reset_index(drop=True)

    perf_re          = re.compile(r"^(total_|log_total_|ltv_)", re.IGNORECASE)
    topic_concept_re = re.compile(r"(topic|concept)", re.IGNORECASE)
    TOPIC_CONCEPT_ALLOWLIST = {
        "is_new_topic", "is_new_conception", "is_new_conception_topic_combo",
        "days_since_topic_first_seen", "days_since_conception_first_seen",
        "times_seen_last_30d",
    }
                                                                            
                                                                            
                                                                    
    DROP_RAW = {
        "ad_name", "ad_name_norm", "headline", "headline_clean",
        "cta", "cta_clean", "designer_initials",
        "format", "grid", "language", "creative_type", "resize_type",
        "conception", "topic", "biweekly_period", "conception_topic_combo",
        "day_of_week", "month",
        "headline_exclamation_count",
        "headline_question_mark_count",
        "headline_colon_count",
    }
    DROP_META = {TARGET, DATE_COL}

    def _is_base(col):
        """Check whether a column belongs in the model feature matrix."""
        if col in DROP_RAW or col in DROP_META: return False
        if perf_re.search(col): return False
        if topic_concept_re.search(col):
            return col in TOPIC_CONCEPT_ALLOWLIST or col.endswith("_prior_high_spend_rate")
        return True

    base_feature_cols = [c for c in df.columns if _is_base(c)]
    base_feature_cols = [c for c in base_feature_cols if df[c].dtype != "object"]

                                                                           
                                                                       
    X_train, _X_te, model_features, keep_sets = build_features_at_threshold(
        df, df.head(1), THR, base_feature_cols
    )
    y_train = df[TARGET].astype(int).values
    train_means = X_train.mean(numeric_only=True)
    X_train_imp = X_train.fillna(train_means).fillna(0)

                                  
    tuned_C = 1.0
    if TUNED_JSON.exists():
        try:
            payload = json.load(open(TUNED_JSON))
            if CHAMPION_KEY in payload:
                bp = payload[CHAMPION_KEY].get("best_params", {})
                tuned_C = float(bp.get("C", 1.0))
        except Exception:
            pass

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train_imp)

    champion = LogisticRegression(
        penalty="l2", C=tuned_C, solver="liblinear",
        max_iter=2000, random_state=RANDOM_STATE,
    )
    champion.fit(X_train_sc, y_train)

                                               
    base_rate = float(df[TARGET].mean())
    prior_lookup = {}
    for attr in ATTRS_WITH_PRIOR:
        if attr not in df.columns: continue
        grp = df.groupby(attr, dropna=False)[TARGET].agg(["sum", "count"])
        prior_lookup[attr] = (grp["sum"] / grp["count"]).to_dict()

    conc = df.dropna(subset=["conception"])[[c for c in ["conception", "biweekly_period", DATE_COL] if c in df.columns]].sort_values(DATE_COL)
    first_period = conc.groupby("conception")["biweekly_period"].first().to_dict() if "biweekly_period" in conc.columns else {}
    first_date   = conc.groupby("conception")[DATE_COL].first().to_dict()

                                                                                     
    top = df.dropna(subset=["topic"])[[c for c in ["topic", "biweekly_period", DATE_COL] if c in df.columns]].sort_values(DATE_COL)
    first_period_topic = top.groupby("topic")["biweekly_period"].first().to_dict() if "biweekly_period" in top.columns else {}
    first_date_topic   = top.groupby("topic")[DATE_COL].first().to_dict()

    tvd = df.dropna(subset=["conception", "topic"]).copy()
    tvd["combo_key"] = tvd["conception"].astype(str) + "::" + tvd["topic"].astype(str)
    first_combo_period = tvd.sort_values(DATE_COL).groupby("combo_key")["biweekly_period"].first().to_dict() if "biweekly_period" in tvd.columns else {}
    combo_dates = {k: np.sort(g[DATE_COL].values.astype("datetime64[ns]"))
                   for k, g in tvd.groupby("combo_key")}

                                                                        
                                                                          
                                                                           
                                                                          
    extra_priors = {}
    for attr, col in [("topic", "topic_prior_high_spend_rate"),
                      ("cta_family", "cta_family_prior_high_spend_rate")]:
        if attr in df.columns and col in df.columns:
            grp = df.groupby(attr, dropna=False)[TARGET].agg(["sum", "count"])
            extra_priors[attr] = (grp["sum"] / grp["count"]).to_dict()

                                                                    
                                                                        
    cta_to_family = {}
    if "cta" in df.columns and "cta_family" in df.columns:
        cta_to_family = (
            df.dropna(subset=["cta", "cta_family"])
              .groupby("cta")["cta_family"]
              .agg(lambda s: s.mode().iloc[0] if len(s.mode()) else None)
              .to_dict()
        )

    CATEGORICAL_MUTABLE = ["conception", "format", "grid", "language",
                            "creative_type", "resize_type", "cta_family",
                            "day_of_week", "designer_initials"]
    value_counts = {}
    for attr in CATEGORICAL_MUTABLE + ["topic"]:
        if attr in df.columns:
            value_counts[attr] = df[attr].value_counts(dropna=True).to_dict()
    if all(c in df.columns for c in HEADLINE_FLAG_COLS):
        pat = df[HEADLINE_FLAG_COLS].fillna(0).astype(int).apply(tuple, axis=1)
        value_counts["headline"] = pat.value_counts().to_dict()

    lookups = Lookups(prior_lookup, first_period, first_date,
                      first_combo_period, combo_dates, value_counts, base_rate)

    MUTABLE_ATTRS = [a for a in CATEGORICAL_MUTABLE if a in df.columns] + ["headline"]

                                                                             
                                                                            
                                                            
    known_values = {}
    for field in ["topic", "conception", "grid", "cta", "cta_family",
                  "language", "format", "resize_type", "creative_type",
                  "designer_initials", "day_of_week"]:
        if field in df.columns:
            known_values[field] = set(df[field].dropna().astype(str).unique().tolist())

                                                                          
                                                                        
                                                                  
    full_ad_name_positions = (
        pd.Series(full_df.index.values, index=full_df["ad_name"].astype(str))
          .groupby(level=0).last()
          .to_dict()
    )

                                                                              
                                                             
                                       
    import shap as _shap
    shap_explainer = _shap.LinearExplainer(champion, X_train_sc)

    return {
        "df":                      df,
        "full_df":                 full_df,
        "full_ad_name_positions":  full_ad_name_positions,
        "base_feature_cols":       base_feature_cols,
        "model_features":          model_features,
        "keep_sets":               keep_sets,
        "train_means":             train_means,
        "scaler":                  scaler,
        "champion":                champion,
        "tuned_C":                 tuned_C,
        "X_train_sc":              X_train_sc,
        "shap_explainer":          shap_explainer,
        "lookups":                 lookups,
        "MUTABLE_ATTRS":           MUTABLE_ATTRS,
        "known_values":            known_values,
                                                                            
        "extra_priors":            extra_priors,
        "cta_to_family":           cta_to_family,
        "first_period_topic":      first_period_topic,
        "first_date_topic":        first_date_topic,
    }


def get_shap_explainer(_champion, _X_background):
    """Build a SHAP LinearExplainer on demand.

    NOT cached via @st.cache_resource: the underscore-prefixed args aren't
    hashed, so a stale explainer from a previous code path (e.g. an older
    sub-sampled background) could persist and silently produce wrong SHAP
    values. Building the explainer for a 24K × ~300 matrix takes ~1 s, so
    the cost of rebuilding each click is negligible.
    """
    import shap
    return shap.LinearExplainer(_champion, _X_background)


                                                                          
                            
                                                                          
def score_brief(brief_row, ctx):
    """Score one brief and return both probability and scaled feature row."""
    one_df = pd.DataFrame([brief_row])
    _, X_brief, _, _ = build_features_at_threshold(
        ctx["df"], one_df, THR, ctx["base_feature_cols"]
    )
    X_imp = X_brief.fillna(ctx["train_means"]).fillna(0).reindex(
        columns=ctx["model_features"], fill_value=0
    )
    X_sc  = ctx["scaler"].transform(X_imp)
    return float(ctx["champion"].predict_proba(X_sc)[0, 1]), X_sc


def brief_to_feature_row(brief_row, ctx) -> pd.Series:
    """Return the full pre-scaled feature vector the model consumes for `brief_row`.

    The returned Series is indexed by `ctx["model_features"]` (all 250–300
    columns after threshold-15 one-hot encoding and mean imputation). This is
    what `score_brief` passes to the scaler before `predict_proba`.
    """
    one_df = pd.DataFrame([brief_row])
    _, X_brief, _, _ = build_features_at_threshold(
        ctx["df"], one_df, THR, ctx["base_feature_cols"]
    )
    X_imp = X_brief.fillna(ctx["train_means"]).fillna(0).reindex(
        columns=ctx["model_features"], fill_value=0
    )
    return X_imp.iloc[0]


def _is_new_combo(conc, topic, current_period, first_combo_period):
    """Flag whether a conception-topic pair is new in the current period."""
    if conc is None or topic is None: return 0
    combo = f"{conc}::{topic}"
    first = first_combo_period.get(combo)
    if first is None: return 1
    return int(first == current_period)

def _times_seen_last_30d(conc, topic, query_date, combo_dates):
    """Count prior same-combo briefs seen within the last 30 days."""
    if conc is None or topic is None: return 0
    combo = f"{conc}::{topic}"
    dates = combo_dates.get(combo, np.array([], dtype="datetime64[ns]"))
    qd = np.datetime64(query_date)
    cutoff = qd - np.timedelta64(30, "D")
    return int(np.searchsorted(dates, qd, side="left")
               - np.searchsorted(dates, cutoff, side="left"))


def recompute_derived(row, attr, new_value, lookups):
    """Refresh dependent derived features after changing one brief attribute."""
    modified = row.copy()
    query_date     = row.get(DATE_COL)
    current_period = row.get("biweekly_period")

    if attr == "headline":
        for col, v in zip(HEADLINE_FLAG_COLS, new_value):
            modified[col] = int(v)
        return modified

    modified[attr] = new_value
    if attr in ATTRS_WITH_PRIOR:
        rates = lookups.prior_lookup.get(attr, {})
        new_prior = rates.get(new_value, np.nan)
        if np.isnan(new_prior): new_prior = lookups.target_base_rate
        modified[ATTRS_WITH_PRIOR[attr]] = new_prior
    if attr == "conception":
        fp = lookups.first_period.get(new_value)
        modified["is_new_conception"] = int(fp == current_period) if fp is not None else 1
        fd = lookups.first_date.get(new_value)
        if fd is None or pd.isna(fd):
            modified["days_since_conception_first_seen"] = 0
        else:
            modified["days_since_conception_first_seen"] = int((query_date - fd).days)
    if attr in {"conception", "topic"}:
        new_c = new_value if attr == "conception" else row.get("conception")
        new_t = new_value if attr == "topic"      else row.get("topic")
        if "is_new_conception_topic_combo" in modified:
            modified["is_new_conception_topic_combo"] = _is_new_combo(
                new_c, new_t, current_period, lookups.first_combo_period)
        if "times_seen_last_30d" in modified:
            modified["times_seen_last_30d"] = _times_seen_last_30d(
                new_c, new_t, query_date, lookups.combo_dates)
    return modified


PRESETS = {
    "Full scope":               None,
    "Copy only":                ["cta_family", "headline"],
    "Structure only":           ["format", "grid", "resize_type", "creative_type"],
    "No topic":                 ["conception", "format", "grid", "language",
                                 "creative_type", "resize_type", "cta_family",
                                 "day_of_week", "designer_initials", "headline"],
    "No topic / no conception": ["format", "grid", "language", "creative_type",
                                 "resize_type", "cta_family", "day_of_week",
                                 "designer_initials", "headline"],
}


def _alt_values(attr, brief, lookups):
    """List supported alternative values for one mutable attribute."""
    vc = lookups.value_counts.get(attr, {})
    return sorted([v for v, c in vc.items() if c >= MIN_SUPPORT], key=str)


def _readable(attr, value):
    """Format an attribute value for suggestion output."""
    if attr == "headline":
        return pattern_to_label(value)
    return str(value)


def suggest_improvement(brief, ctx, only=None, return_all=False,
                         min_improvement=None):
    """Generate higher-scoring attribute edits for a parsed brief."""
    threshold = MIN_IMPROVEMENT if min_improvement is None else min_improvement
    attrs = list(ctx["MUTABLE_ATTRS"])
    if only is not None:
        attrs = [a for a in attrs if a in set(only)]

    base_score, _ = score_brief(brief, ctx)
    candidates = []
    for attr in attrs:
        current = brief_pattern(brief) if attr == "headline" else brief.get(attr)
        for alt in _alt_values(attr, brief, ctx["lookups"]):
            if alt == current: continue
            modified = recompute_derived(brief, attr, alt, ctx["lookups"])
            new_score, _ = score_brief(modified, ctx)
            delta = new_score - base_score
            if delta < threshold: continue
            c = DIFFICULTY.get(attr, 3)
            candidates.append({
                "attribute":        attr,
                "old_value":        _readable(attr, current),
                "new_value":        _readable(attr, alt),
                "base_score":       round(base_score, 4),
                "new_score":        round(new_score, 4),
                "Δ":                round(delta, 4),
                "difficulty":       c,
                "Δ/difficulty":     round(delta / c, 5),
                "seen_in_history":  ctx["lookups"].value_counts.get(attr, {}).get(alt, 0),
            })
    if not candidates:
        return None if not return_all else pd.DataFrame()
    df_cands = pd.DataFrame(candidates).sort_values(
        ["Δ/difficulty", "Δ", "seen_in_history"], ascending=[False, False, False]
    ).reset_index(drop=True)
    if return_all:
        return df_cands
    best_val = df_cands["Δ/difficulty"].iloc[0]
    tied = df_cands[df_cands["Δ/difficulty"] >= best_val - TIE_TOLERANCE]
    return tied.sort_values("seen_in_history", ascending=False).iloc[0].to_dict()


                                                                          
             
                                                                          
COLD_FIELDS = ("topic", "conception")
COLD_BADGE = (
    '<span style="background:#F4D3D3; color:#B71C1C; padding:1px 8px; '
    'border-radius:10px; font-size:0.75em; font-weight:600; margin-left:8px;">'
    'COLD</span>'
)


def _is_cold(field: str, value, keep_sets: dict | None) -> bool:
    """True if `value` for `field` is outside the training keep-set."""
    if keep_sets is None or field not in COLD_FIELDS or value is None:
        return False
    return value not in keep_sets.get(field, set())


def brief_card(brief, keep_sets=None):
    """Render a compact HTML summary card for one brief."""
    html = '<div class="brief-card">'
    for label, col in [("Ad name",    "ad_name"),
                       ("Topic",      "topic"),
                       ("Conception", "conception"),
                       ("Format",     "format"),
                       ("CTA",        "cta"),
                       ("Grid",       "grid"),
                       ("Language",   "language"),
                       ("Resize",     "resize_type"),
                       ("Designer",   "designer_initials"),
                       ("Date",       "date")]:
        v = brief.get(col)
        if v is None or (isinstance(v, float) and pd.isna(v)):
            continue
        if isinstance(v, pd.Timestamp):
            v = v.strftime("%Y-%m-%d")
        cold_tag = COLD_BADGE if _is_cold(col, v, keep_sets) else ""
        html += (
            f"<div style='margin:2px 0;'><b>{label}:</b> "
            f"<span style='color:#333'>{v}</span>{cold_tag}</div>"
        )
    hp = pattern_to_label(brief_pattern(brief))
    html += (
        f"<div style='margin:2px 0;'><b>Headline pattern:</b> "
        f"<span style='color:#333'>{hp}</span></div>"
    )
    if brief.get("headline"):
        html += (
            f"<div style='margin:8px 0 0 0; font-style:italic; color:#555;'>"
            f"&ldquo;{brief['headline']}&rdquo;</div>"
        )
    html += "</div>"
    return html


def _compute_headline_continuous(headline: str) -> dict:
    """Continuous headline features matching data_prep.ipynb's rules."""
    h = headline or ""
    words = re.findall(r"[A-Za-z0-9]+", h)
    return {
        "headline_word_count":           len(words),
        "headline_char_length":          len(h),
        "headline_avg_word_length":      (sum(len(w) for w in words) / len(words)) if words else 0.0,
        "headline_exclamation_count":    h.count("!"),
        "headline_question_mark_count":  h.count("?"),
        "headline_colon_count":          h.count(":"),
    }


def _derive_brief_features(brief: dict, ctx) -> dict:
    """Populate as many model features as possible from lookups, instead of
    imputing with train_means. Runs on the parse-and-derive path (ad_name not
    in the full dataset)."""
    lookups = ctx["lookups"]

                                           
    if not brief.get("biweekly_period"):
        d = brief.get(DATE_COL)
        if isinstance(d, pd.Timestamp) and pd.notna(d):
            brief["biweekly_period"] = (
                f"{d.to_period('M')}-H" + ("1" if d.day <= 15 else "2")
            )
        else:
            brief["biweekly_period"] = ctx["df"]["biweekly_period"].iloc[-1]
            brief[DATE_COL] = ctx["df"][DATE_COL].iloc[-1]

    date = brief.get(DATE_COL)
    biwp = brief.get("biweekly_period")

                                                                                   
    if date is not None and not brief.get("day_of_week"):
        brief["day_of_week"] = pd.Timestamp(date).day_name()

                                                                          
    if brief.get("cta") and not brief.get("cta_family"):
        fam = ctx.get("cta_to_family", {}).get(brief["cta"])
        if fam is not None:
            brief["cta_family"] = fam

                                                  
    prior_targets = dict(ATTRS_WITH_PRIOR)
    prior_targets.setdefault("topic",      "topic_prior_high_spend_rate")
    prior_targets.setdefault("cta_family", "cta_family_prior_high_spend_rate")
    for attr, col in prior_targets.items():
        val = brief.get(attr)
        if val is None:
            continue
        rates = lookups.prior_lookup.get(attr) or ctx.get("extra_priors", {}).get(attr, {})
        p = rates.get(val)
        if p is None or (isinstance(p, float) and np.isnan(p)):
            continue
        brief[col] = float(p)

                          
    if brief.get("conception"):
        fp = lookups.first_period.get(brief["conception"])
        brief.setdefault("is_new_conception",
                          int(fp == biwp) if fp is not None else 1)
        fd = lookups.first_date.get(brief["conception"])
        if date is not None and fd is not None and not pd.isna(fd):
            brief.setdefault("days_since_conception_first_seen",
                              int((pd.Timestamp(date) - pd.Timestamp(fd)).days))
        else:
            brief.setdefault("days_since_conception_first_seen", 0)

                     
    if brief.get("topic"):
        fpt = ctx.get("first_period_topic", {}).get(brief["topic"])
        brief.setdefault("is_new_topic",
                          int(fpt == biwp) if fpt is not None else 1)
        fdt = ctx.get("first_date_topic", {}).get(brief["topic"])
        if date is not None and fdt is not None and not pd.isna(fdt):
            brief.setdefault("days_since_topic_first_seen",
                              int((pd.Timestamp(date) - pd.Timestamp(fdt)).days))
        else:
            brief.setdefault("days_since_topic_first_seen", 0)

                                          
    c, t = brief.get("conception"), brief.get("topic")
    if c and t:
        combo_key = f"{c}::{t}"
        first_combo = lookups.first_combo_period.get(combo_key)
        brief.setdefault("is_new_conception_topic_combo",
                          int(first_combo == biwp) if first_combo is not None else 1)
        if date is not None:
            dates = lookups.combo_dates.get(combo_key,
                                              np.array([], dtype="datetime64[ns]"))
            qd = np.datetime64(pd.Timestamp(date))
            cutoff = qd - np.timedelta64(30, "D")
            brief.setdefault("times_seen_last_30d",
                              int(np.searchsorted(dates, qd, side="left")
                                  - np.searchsorted(dates, cutoff, side="left")))

                                  
    for k, v in _compute_headline_continuous(brief.get("headline", "") or "").items():
        brief.setdefault(k, v)

    return brief


def _fill_missing_with_train_means(brief: dict, ctx) -> dict:
    """For every feature the model will see, substitute a training-window
    mean if the brief still doesn't carry it after derivation."""
    for c in ctx["base_feature_cols"]:
        if c in brief and brief[c] is not None and not (isinstance(brief[c], float) and pd.isna(brief[c])):
            continue
        brief[c] = ctx["train_means"].get(c, 0.0)
    return brief


def render_derived_features_panel(brief: dict, ctx) -> None:
    """Render the full derivation of a brief on screen - every feature the
    parse-and-derive pipeline produces from an ad_name, grouped by category."""

                                          
    def _fmt(v, pct=False):
        """Format one derived feature value for on-screen display."""
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return "-"
        if isinstance(v, bool) or (isinstance(v, (int, np.integer)) and pct is False):
            return str(int(v))
        if isinstance(v, float) or isinstance(v, np.floating):
            return f"{v * 100:.2f}%" if pct else f"{v:.4g}"
        if isinstance(v, pd.Timestamp):
            return v.strftime("%Y-%m-%d")
        return str(v)

    def _table(rows):
        """Render one feature group as a small Streamlit table."""
        if not rows: return
        df = pd.DataFrame(rows, columns=["Feature", "Description", "Value"])
        st.dataframe(
            df, width="stretch", hide_index=True,
            column_config={
                "Feature":     st.column_config.TextColumn("Feature",     width="medium"),
                "Description": st.column_config.TextColumn("Description", width="large"),
                "Value":       st.column_config.TextColumn("Value",       width="medium"),
            },
        )

    in_csv = brief.get("ad_name") in ctx.get("full_ad_name_positions", {})
    source_note = (
        "Features below come from the **precomputed row in the full CSV** "
        "(ad_name already existed in the dataset)."
        if in_csv else
        "Features below were **derived from the pasted ad_name** via "
        "`parse_ad_name` → `_derive_brief_features` (priors and novelty from "
        "training lookups; remaining gaps filled with training-window means)."
    )
    st.markdown(source_note)

                                                           
    st.markdown("#### 1. Positional parse")
    positional = [
        ("ad_name",           "The raw ad_name string",                       brief.get("ad_name")),
        ("date",              "Launch date (parts[0])",                       brief.get("date")),
        ("designer_initials", "Designer initials (parts[1])",                 brief.get("designer_initials")),
        ("format",            "Format / media type (parts[2])",               brief.get("format")),
        ("headline",          "Headline text (parts[3] before last two '-')", brief.get("headline")),
        ("grid",              "Grid layout (parts[3][-2] after '-' split)",   brief.get("grid")),
        ("cta",               "Raw CTA token (parts[3][-1])",                 brief.get("cta")),
        ("conception",        "Conception (parts[-4], after record-ID strip)",brief.get("conception")),
        ("topic",             "Topic (parts[-3])",                             brief.get("topic")),
        ("language",          "Language, normalised to 'en' for any en*",     brief.get("language")),
        ("resize_type",       "Aspect ratio bucket (prefix match: reel/post/story/portrait/horizontal)", brief.get("resize_type")),
        ("creative_type",     "Creative type detected in raw resize token (ver/ada/hookscript/…)", brief.get("creative_type")),
    ]
    _table([(k, d, _fmt(v)) for k, d, v in positional])

                                            
    st.markdown("#### 2. Meta - derived from date and raw tokens")
    meta = [
        ("biweekly_period", "Bi-weekly window the launch date falls in (H1 = day ≤15, H2 = day >15)", brief.get("biweekly_period")),
        ("day_of_week",     "Day-of-week label derived from the date",                                 brief.get("day_of_week")),
        ("cta_family",      "Training-learned mapping from raw cta token to cta_family (mode per cta)", brief.get("cta_family")),
    ]
    _table([(k, d, _fmt(v)) for k, d, v in meta])

                                                                
    st.markdown("#### 3. Prior high-spend rates (historical success rate per value)")
    prior_rows = [
        ("conception_prior_high_spend_rate",        "Historical success rate of this conception"),
        ("topic_prior_high_spend_rate",             "Historical success rate of this topic"),
        ("format_prior_high_spend_rate",            "Historical success rate of this format"),
        ("grid_prior_high_spend_rate",              "Historical success rate of this grid layout"),
        ("language_prior_high_spend_rate",          "Historical success rate of this language"),
        ("creative_type_prior_high_spend_rate",     "Historical success rate of this creative type"),
        ("resize_type_prior_high_spend_rate",       "Historical success rate of this aspect ratio"),
        ("designer_initials_prior_high_spend_rate", "Historical success rate of this designer"),
        ("cta_family_prior_high_spend_rate",        "Historical success rate of this CTA family"),
    ]
    _table([(col, desc, _fmt(brief.get(col), pct=True)) for col, desc in prior_rows])
    st.caption(
        "Values shown as percentage of training creatives with that attribute value "
        "that reached the high-spend threshold. Training base rate ≈ "
        f"**{ctx['lookups'].target_base_rate * 100:.2f}%** - treat this as the reference baseline."
    )

                             
    st.markdown("#### 4. Novelty - conception")
    _table([
        ("is_new_conception",                "1 if conception first seen in current biweekly period (or never seen), else 0", _fmt(brief.get("is_new_conception"))),
        ("days_since_conception_first_seen", "Days between conception's first training appearance and this brief's date",       _fmt(brief.get("days_since_conception_first_seen"))),
    ])

                        
    st.markdown("#### 5. Novelty - topic")
    _table([
        ("is_new_topic",                "1 if topic first seen in current biweekly period (or never seen), else 0", _fmt(brief.get("is_new_topic"))),
        ("days_since_topic_first_seen", "Days between topic's first training appearance and this brief's date",      _fmt(brief.get("days_since_topic_first_seen"))),
    ])

                                             
    st.markdown("#### 6. Novelty - combo (conception × topic)")
    _table([
        ("is_new_conception_topic_combo", "1 if this conception × topic combo first seen in current biweekly period",        _fmt(brief.get("is_new_conception_topic_combo"))),
        ("times_seen_last_30d",           "How many times the combo appeared in the 30 days before this brief's date",        _fmt(brief.get("times_seen_last_30d"))),
    ])

                              
    st.markdown("#### 7. Headline binary flags")
    flag_desc = {
        "headline_has_number":                    "Contains a digit",
        "headline_is_question":                   "Ends with '?'",
        "headline_has_question_word":             "Uses what / why / how / when / where / who / which",
        "headline_has_curiosity_phrase":          "Uses a curiosity phrase (secret, nobody tells, …)",
        "headline_has_direct_benefit_language":   "Uses benefit tokens (save, boost, grow, faster, …)",
        "headline_has_list_language":             "Uses list phrasing (top 5, 7 ways, …)",
        "headline_has_personalization":           "Addresses the reader (you / your)",
        "headline_has_problem_solution_language": "Mentions a problem / solution",
        "headline_has_transformation_language":   "Promises transformation (turn into, become, unlock, …)",
    }
    _table([(k, d, _fmt(brief.get(k))) for k, d in flag_desc.items()])

                            
    st.markdown("#### 8. Headline continuous features")
    _table([
        ("headline_word_count",          "Number of words in the headline",         _fmt(brief.get("headline_word_count"))),
        ("headline_char_length",         "Character length of the headline",        _fmt(brief.get("headline_char_length"))),
        ("headline_avg_word_length",     "Average word length",                     _fmt(brief.get("headline_avg_word_length"))),
        ("headline_exclamation_count",   "Number of '!' characters",                _fmt(brief.get("headline_exclamation_count"))),
        ("headline_question_mark_count", "Number of '?' characters",                _fmt(brief.get("headline_question_mark_count"))),
        ("headline_colon_count",         "Number of ':' characters",                _fmt(brief.get("headline_colon_count"))),
    ])


def build_brief_from_ad_name(ad_name: str, ctx) -> dict:
    """Build a brief dict from an ad_name.

    Precedence:
      1. Exact match against `full_df["ad_name"]` → reuse the precomputed
         row. This matches notebook behaviour exactly.
      2. Otherwise parse the ad_name positionally, then derive priors,
         novelty counters, cta_family, day_of_week, and headline continuous
         features from the training lookups - only truly unknown features
         fall back to train_means.
    """
    idx = ctx.get("full_ad_name_positions", {}).get(str(ad_name))
    if idx is not None:
        row = ctx["full_df"].iloc[int(idx)].to_dict()
                                                                        
        row["ad_name"] = ad_name
        return row

    parsed = parse_ad_name(ad_name, known_values=ctx.get("known_values"))
    parsed = _derive_brief_features(parsed, ctx)
    return _fill_missing_with_train_means(parsed, ctx)


                                                                          
      
                                                                          
ctx = bootstrap_champion()

with st.sidebar:
    st.markdown("### How it works")
    st.markdown(
        "- **Rank**: upload a CSV (or paste ad_names); tool parses "
        "each ad_name into attributes, scores them, returns a ranked list.\n\n"
        "- **Suggest**: enter one ad_name; tool proposes the single-attribute "
        "change with the best Δ / difficulty.\n\n"
        f"Training cutoff: **{TRAIN_CUTOFF.strftime('%Y-%m-%d')}** - the "
        "champion is fit only on creatives dated on or before this day. "
        "Anything later is scored as genuine out-of-sample."
    )
    st.caption(
        f"Training CSV: `{DATA_PATH.relative_to(ROOT.parent) if DATA_PATH.is_relative_to(ROOT.parent) else DATA_PATH}`  \n"
        f"Tuned hyperparameters: `{TUNED_JSON.name}` "
        f"{'✓' if TUNED_JSON.exists() else '✗ (fallback C=1.0)'}"
    )
    st.divider()
    with st.expander("ad_name format expected"):
        st.markdown(
            "`date_designer_format_headline-grid-cta_conception_topic_language_resize`\n\n"
            "Example:\n"
            "`2025-12-26_BM_Video_WennDuAnSilvester-Q-Quiz_Brands_WomenOverFifty_en_ver`"
        )
    with st.expander("How unknown topics / conceptions are handled"):
        st.markdown(
            "The champion uses a **Pareto threshold = 15**: any topic or "
            "conception seen fewer than 15 times across the full training "
            "history is collapsed into a shared `*_other` dummy variable "
            "(`topic_thr_topic_other`, `conception_thr_conception_other`).\n\n"
            "This means:\n"
            "- A creative with a brand-new topic/conception **still gets a "
            "  score** - the model uses the average pattern of all rare values.\n"
            "- Such creatives are flagged as **COLD** in the parsed brief and "
            "  in the SHAP breakdown.\n"
            "- The threshold was chosen in *ex2_pareto.ipynb* Section 13 - "
            "  it gave the best validation Precision@100 / recall trade-off "
            "  for the LogReg champion."
        )
    with st.expander("Resize buckets"):
        st.markdown(
            "`resize_type` is bucketed into one of five canonical values used "
            "in training (per *data_prep.ipynb* Section 5):\n\n"
            "- `reel` &nbsp;·&nbsp; `post` &nbsp;·&nbsp; `story` "
            "&nbsp;·&nbsp; `portrait` &nbsp;·&nbsp; `horizontal`\n\n"
            "Raw tokens like `postver`, `reelada`, `storyhookscript` are "
            "bucketed by prefix match; the suffix (e.g. `ver`, `ada`, "
            "`hookscript`) is used to detect **creative_type**."
        )

st.markdown("# Creative Decision Support")
st.markdown(
    "Prioritise a backlog, improve individual creatives - cost-aware ranking "
    "with SHAP explanations."
)

tab_rank, tab_suggest = st.tabs(["Rank briefs", "Suggest improvements"])


                                                                          
                                              
                                                                          
with tab_rank:
    st.markdown("## Prioritise a batch of creatives")
    st.markdown(
        "Upload a CSV with at minimum an `ad_name` column. The tool parses "
        "each ad_name into attributes (topic, conception, format, ...), scores "
        "the batch under the champion, and returns a ranked list with SHAP "
        "top features per row."
    )

    input_mode = st.radio(
        "Input",
        ["Upload CSV", "Paste ad_names"],
        horizontal=True,
    )

    ad_names_raw = None
    uploaded_df = None

    if input_mode == "Upload CSV":
        uploaded = st.file_uploader("CSV file with ad_name column", type=["csv"])
        if uploaded is not None:
            uploaded_df = pd.read_csv(uploaded, low_memory=False)
            if "ad_name" not in uploaded_df.columns:
                st.error("CSV must contain an `ad_name` column.")
                uploaded_df = None
            else:
                ad_names_raw = uploaded_df["ad_name"].astype(str).tolist()
    else:
        pasted = st.text_area(
            "Paste ad_names, one per line",
            height=200,
            placeholder=(
                "2025-12-26_BM_Video_WennDuAnSilvester-Q-Quiz_Brands_WomenOverFifty_en_ver\n"
                "2025-12-27_KH_Reel_EveryWomanShouldUseAI-H-Shop_AI_WomenOverFifty_en_story\n"
                "..."
            ),
        )
        if pasted.strip():
            ad_names_raw = [line.strip() for line in pasted.splitlines() if line.strip()]

    if ad_names_raw:
        st.caption(f"{len(ad_names_raw)} creative(s) to rank.")
        if st.button("Rank now", type="primary"):
            with st.spinner("Parsing and scoring..."):
                rows = []
                feature_rows = []                                              
                for an in ad_names_raw:
                    b = build_brief_from_ad_name(an, ctx)
                    score, _ = score_brief(b, ctx)
                    rows.append({
                        "ad_name":           b.get("ad_name"),
                        "predicted_score":   round(score, 4),
                        "topic":             b.get("topic"),
                        "conception":        b.get("conception"),
                        "format":            b.get("format"),
                        "grid":              b.get("grid"),
                        "cta":               b.get("cta"),
                        "resize_type":       b.get("resize_type"),
                        "creative_type":     b.get("creative_type"),
                        "language":          b.get("language"),
                        "designer_initials": b.get("designer_initials"),
                        "headline":          b.get("headline"),
                        "topic_in_keep_set":      b.get("topic") in ctx["keep_sets"].get("topic", set()),
                        "conception_in_keep_set": b.get("conception") in ctx["keep_sets"].get("conception", set()),
                    })
                    feature_rows.append(brief_to_feature_row(b, ctx))
                ranked = pd.DataFrame(rows)
                ranked["rank"] = pd.Series(-ranked["predicted_score"].to_numpy()).rank(method="min").astype(int).values
                                                                         
                ranked["predicted_pct"] = (ranked["predicted_score"] * 100).round(2)
                ranked = ranked.sort_values("rank").reset_index(drop=True)

                                                                                 
                features_df = pd.DataFrame(feature_rows).reset_index(drop=True)
                features_df.insert(0, "ad_name",         [r["ad_name"]          for r in rows])
                features_df.insert(1, "predicted_score", [r["predicted_score"]  for r in rows])
                                               
                order_idx = (-features_df["predicted_score"].to_numpy()).argsort(kind="mergesort")
                features_df = features_df.iloc[order_idx].reset_index(drop=True)
                st.session_state["features_df"] = features_df

                                  
            m_cols = st.columns(4)
            m_cols[0].metric("Briefs ranked", f"{len(ranked):,}")
            m_cols[1].metric("Mean predicted",
                              f"{ranked['predicted_pct'].mean():.2f}%")
            m_cols[2].metric("Max predicted",
                              f"{ranked['predicted_pct'].max():.2f}%")
            cold_n = int(((~ranked["topic_in_keep_set"]) | (~ranked["conception_in_keep_set"])).sum())
            m_cols[3].metric("Cold briefs", f"{cold_n}",
                              help="Topic or conception unseen in training")

            display_cols = [
                "rank", "predicted_pct", "ad_name",
                "topic", "conception",
                "format", "creative_type",
                "grid", "resize_type",
                "cta",
                "language", "designer_initials",
                "topic_in_keep_set", "conception_in_keep_set",
            ]
            st.dataframe(
                ranked[display_cols],
                width="stretch",
                column_config={
                    "rank": st.column_config.NumberColumn("Rank", width="small"),
                    "predicted_pct": st.column_config.ProgressColumn(
                        "Predicted probability",
                        min_value=0.0,
                        max_value=float(max(ranked["predicted_pct"].max(), 1.0)),
                        format="%.2f%%",
                        help="Model's estimated probability that this creative reaches the high-spend threshold.",
                    ),
                    "topic":             st.column_config.TextColumn("Topic"),
                    "conception":        st.column_config.TextColumn("Conception"),
                    "format":            st.column_config.TextColumn("Format"),
                    "creative_type":     st.column_config.TextColumn("Creative type"),
                    "grid":              st.column_config.TextColumn("Grid"),
                    "resize_type":       st.column_config.TextColumn("Resize"),
                    "cta":               st.column_config.TextColumn("CTA"),
                    "language":          st.column_config.TextColumn("Language"),
                    "designer_initials": st.column_config.TextColumn("Designer"),
                    "topic_in_keep_set":      st.column_config.CheckboxColumn("Warm topic"),
                    "conception_in_keep_set": st.column_config.CheckboxColumn("Warm conception"),
                },
                hide_index=True,
                height=480,
            )

            dl_c1, dl_c2 = st.columns(2)
            dl_c1.download_button(
                "Download ranked CSV (predictions + parsed brief)",
                ranked.to_csv(index=False).encode(),
                file_name="ranked_briefs.csv",
                mime="text/csv",
                width="stretch",
            )
            if "features_df" in st.session_state:
                dl_c2.download_button(
                    f"Download full-features CSV ({len(st.session_state['features_df'].columns) - 2} model inputs)",
                    st.session_state["features_df"].to_csv(index=False).encode(),
                    file_name="ranked_briefs_features.csv",
                    mime="text/csv",
                    width="stretch",
                    help="Every feature the champion actually sees - one row per brief, "
                         "one column per model input (after threshold-15 one-hot encoding and "
                         "mean imputation). Pre-scaling; the standardiser is applied before "
                         "`predict_proba` but is deterministic, so these values carry the "
                         "same information.",
                )

            st.session_state["ranked"] = ranked


                                                                          
    if "ranked" in st.session_state:
        ranked_ss = st.session_state["ranked"]
        st.markdown("### Explain one creative's score")
        st.caption(
            "Pick any ranked creative and see a waterfall of how its predicted "
            "probability was built up from the training base rate. Each step "
            "is a feature's contribution in percentage-points; green steps raised "
            "the probability, red steps lowered it."
        )
        picked_shap = st.selectbox(
            "Creative to explain",
            range(len(ranked_ss)),
            format_func=lambda i: (
                f"#{int(ranked_ss.iloc[i]['rank']):>3}  "
                f"{ranked_ss.iloc[i]['predicted_pct']:.2f}%  "
                f"{ranked_ss.iloc[i]['ad_name']}"
            ),
            key="shap_pick",
        )
                                                                               
                                                                              
                                                                              
                                                                     
        _sel_ad = ranked_ss.iloc[int(picked_shap)]["ad_name"]

        if st.button("Show SHAP explanation"):
            st.session_state["shap_trigger_ad"] = _sel_ad

        shap_ad = st.session_state.get("shap_trigger_ad")
        _shap_ready = False
        if shap_ad == _sel_ad:
            import matplotlib.pyplot as plt
            try:
                b_sel = build_brief_from_ad_name(_sel_ad, ctx)
                                                                              
                                                                              
                explainer = ctx["shap_explainer"]
                score_sel, X_sc_sel = score_brief(b_sel, ctx)
                sv = explainer.shap_values(X_sc_sel)
                sv = np.asarray(sv[1] if isinstance(sv, list) and len(sv) > 1 else sv)
                row_sv = sv[0]
                                                                             
                ev = explainer.expected_value
                if hasattr(ev, "__len__"):
                    base_value = float(np.mean(np.asarray(ev).ravel()))
                else:
                    base_value = float(ev)
                _shap_ready = True
            except Exception as _shap_err:
                import traceback
                st.error(f"Could not compute SHAP explanation: {type(_shap_err).__name__}: {_shap_err}")
                with st.expander("Traceback"):
                    st.code(traceback.format_exc())
        if _shap_ready:

                                                                         
                                                                    
                                                                       
                                                                         
                                                                        
                                                                         
                                                                      
            def _sigmoid(x):
                """Convert log-odds into probability space."""
                return 1.0 / (1.0 + np.exp(-x))


            TOP_N = 10
            order_full = np.argsort(-np.abs(row_sv))
            top_idx    = order_full[:TOP_N]
            other_idx  = order_full[TOP_N:]
            top_feats  = [ctx["model_features"][j] for j in top_idx]
            top_vals   = [float(row_sv[j]) for j in top_idx]
            other_sum  = float(row_sv[other_idx].sum()) if len(other_idx) else 0.0

                                                                      
            contribs = list(zip(top_feats, top_vals))
            if abs(other_sum) > 1e-9:
                contribs.append(("__OTHER__", other_sum))

            base_prob  = _sigmoid(base_value)
            cum        = base_value
            probs      = [base_prob]
            step_pp    = []                                                  
            for _, v in contribs:
                new_cum = cum + v
                step_pp.append((_sigmoid(new_cum) - _sigmoid(cum)) * 100)
                probs.append(_sigmoid(new_cum))
                cum = new_cum
            final_prob = probs[-1]                                 

                                                                        
            keep_topics = ctx["keep_sets"].get("topic", set())
            keep_conc   = ctx["keep_sets"].get("conception", set())
            brief_topic      = b_sel.get("topic")
            brief_conception = b_sel.get("conception")

            labels, value_snips = [], []
            for feat, _ in contribs:
                if feat == "__OTHER__":
                    labels.append("Other features (combined)")
                    value_snips.append(f"{len(other_idx)} features")
                    continue
                label = humanize_feature(feat)
                                                     
                if feat.startswith("topic_thr_") and brief_topic not in keep_topics and brief_topic is not None:
                    label = "[COLD topic → *_other]  " + label
                elif feat.startswith("conception_thr_") and brief_conception not in keep_conc and brief_conception is not None:
                    label = "[COLD conception → *_other]  " + label
                labels.append(label)
                                                                       
                if feat in b_sel:
                    v = b_sel[feat]
                    if isinstance(v, float):
                        value_snips.append(f"= {v:.3g}")
                    else:
                        value_snips.append(f"= {v}")
                else:
                    value_snips.append("")

                                                                         
            n_steps = len(contribs)
            fig, ax = plt.subplots(figsize=(10.5, 0.55 * n_steps + 2.2))

            y_positions = list(range(n_steps, 0, -1))                             
            base_y      = n_steps + 1
            final_y     = 0

                           
            ax.scatter([base_prob * 100], [base_y], color="#555", zorder=5, s=40)
            ax.text(base_prob * 100, base_y + 0.25,
                    f"Base rate: {base_prob * 100:.2f}%",
                    ha="center", fontsize=10, color="#333")

                                                                               
            for i, (feat_label, (feat, sv_val)) in enumerate(zip(labels, contribs)):
                p_before = probs[i] * 100
                p_after  = probs[i + 1] * 100
                pp       = step_pp[i]
                y        = y_positions[i]
                up_color   = "#2CA02C"                              
                down_color = "#D62728"                               
                color = up_color if pp >= 0 else down_color

                x0, x1 = min(p_before, p_after), max(p_before, p_after)
                ax.barh(y, x1 - x0, left=x0, color=color,
                        edgecolor="#333", linewidth=0.4, height=0.55, alpha=0.85)

                                                                
                pad = max(0.4, 0.02 * (max(probs) - min(probs)) * 100)
                anno = f"{pp:+.2f} pp"
                if pp >= 0:
                    ax.text(x1 + pad, y, anno, va="center", ha="left",
                            fontsize=9, color="#1B5E20", weight="bold")
                else:
                    ax.text(x0 - pad, y, anno, va="center", ha="right",
                            fontsize=9, color="#8B0000", weight="bold")

                                                                          
                if value_snips[i]:
                    ax.text(-0.01, y,
                            f"{value_snips[i]}",
                            transform=ax.get_yaxis_transform(),
                            va="center", ha="right", fontsize=8,
                            color="#888", fontstyle="italic")

                                  
            ax.scatter([final_prob * 100], [final_y], color="#111", zorder=5, s=50)
            ax.text(final_prob * 100, final_y - 0.35,
                    f"Final prediction: {final_prob * 100:.2f}%",
                    ha="center", fontsize=10, color="#111", weight="bold")

                                                                             
            for i in range(n_steps):
                p_after = probs[i + 1] * 100
                y_top = y_positions[i]
                y_bot = y_positions[i + 1] if i + 1 < n_steps else final_y
                ax.plot([p_after, p_after], [y_top - 0.3, y_bot + 0.3],
                        color="#888", linestyle=":", linewidth=0.8, alpha=0.7)
                                                   
            ax.plot([base_prob * 100, base_prob * 100],
                    [base_y - 0.3, y_positions[0] + 0.3],
                    color="#888", linestyle=":", linewidth=0.8, alpha=0.7)

            ax.set_yticks([base_y] + y_positions + [final_y])
            ax.set_yticklabels(["Base rate"] + labels + ["Final prediction"],
                                fontsize=10)
            ax.set_xlim(0, max(max(probs) * 100 + 8, 25))
            ax.set_xlabel("Predicted probability of high-spend (%)")
            ad_label = ranked_ss.iloc[int(picked_shap)]['ad_name']
            ax.set_title(
                f"How the model got to {final_prob * 100:.2f}%\n{ad_label}",
                loc="left", fontsize=11,
            )
            ax.grid(True, axis="x", alpha=0.25)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig)

                                                                        
            with st.expander("Full derivation - every feature the model sees for this creative", expanded=False):
                render_derived_features_panel(b_sel, ctx)

                                                                        
            exp_rows = []
            for i, (feat, sv_val) in enumerate(contribs):
                exp_rows.append({
                    "Feature":       labels[i],
                    "Your value":    value_snips[i],
                    "Raw feature":   feat if feat != "__OTHER__" else f"({len(other_idx)} others)",
                    "Log-odds Δ":    round(float(sv_val), 4),
                    "Probability Δ (pp)": round(step_pp[i], 3),
                })
            exp_df = pd.DataFrame(exp_rows)
            with st.expander("Feature-by-feature breakdown (numeric)"):
                st.dataframe(
                    exp_df, width="stretch", hide_index=True,
                    column_config={
                        "Feature":             st.column_config.TextColumn("What the feature means"),
                        "Your value":          st.column_config.TextColumn("Value on this creative"),
                        "Raw feature":         st.column_config.TextColumn("Internal feature name"),
                        "Log-odds Δ":          st.column_config.NumberColumn(
                            "SHAP (log-odds)", format="%+.4f",
                            help="Raw SHAP value - contribution to the model's log-odds output."),
                        "Probability Δ (pp)":  st.column_config.NumberColumn(
                            "Probability impact (pp)", format="%+.3f",
                            help="How much this feature shifted the predicted probability, "
                                 "in percentage-points. Sums to (final − base)."),
                    },
                )

                                                                        
            cold_topic      = brief_topic      and brief_topic      not in keep_topics
            cold_conception = brief_conception and brief_conception not in keep_conc
            if cold_topic or cold_conception:
                bits = []
                if cold_topic:
                    bits.append(f"topic `{brief_topic}` → `topic_thr_topic_other`")
                if cold_conception:
                    bits.append(f"conception `{brief_conception}` → `conception_thr_conception_other`")
                st.warning(
                    "**Unknown value handling (threshold = 15):** this creative "
                    "uses " + " and ".join(bits) + ". The champion collapses any topic "
                    "or conception that appeared fewer than **15 times** in the full "
                    "training history into the shared `*_other` dummy, so the score is "
                    "driven by the average behaviour of *all rare* topics/conceptions - "
                    "not a learned signal for this specific value. Treat the prediction "
                    "as a broad prior and validate with a small live spend before scaling."
                )


                                                                          
                                      
                                                                          
with tab_suggest:
    st.markdown("## Improve a single creative")
    st.markdown(
        "Enter a creative's `ad_name` - the tool parses it into attributes "
        "(topic, conception, format, …), scores it, and proposes the "
        "single-attribute change with the best Δ / difficulty."
    )

    ad_name_input = st.text_input(
        "ad_name",
        placeholder="2025-12-26_BM_Video_WennDuAnSilvester-Q-Quiz_Brands_WomenOverFifty_en_ver",
    )
    scope = st.selectbox("Scope of changes", list(PRESETS.keys()), index=0)

    if ad_name_input:
        brief = build_brief_from_ad_name(ad_name_input.strip(), ctx)

        st.markdown("### Parsed brief")
        st.markdown(brief_card(brief, keep_sets=ctx["keep_sets"]),
                    unsafe_allow_html=True)

        with st.expander("Full derivation - every feature the model sees", expanded=False):
            render_derived_features_panel(brief, ctx)

                                                                      
        _single_features = brief_to_feature_row(brief, ctx).to_frame().T
        _single_features.insert(0, "ad_name", brief.get("ad_name"))
        st.download_button(
            f"Download features CSV ({len(_single_features.columns) - 1} model inputs)",
            _single_features.to_csv(index=False).encode(),
            file_name="brief_features.csv",
            mime="text/csv",
            help="Full pre-scaled feature vector for this brief - exactly what "
                 "the champion consumes before standardisation and "
                 "`predict_proba`. One row, one column per model input.",
        )

        base_score, _ = score_brief(brief, ctx)
        m1, m2 = st.columns(2)
        m1.metric("Current predicted probability", f"{base_score * 100:.2f}%",
                  help="Model's estimated probability that this creative reaches the high-spend threshold.")
        warm = (brief.get("topic") in ctx["keep_sets"].get("topic", set())) and \
               (brief.get("conception") in ctx["keep_sets"].get("conception", set()))
        m2.metric("Warm brief", "Yes" if warm else "No",
                  help="Both topic and conception appeared ≥15 times in training")

                                                                        
                                                                       
                                                                           
        _sug_key = (ad_name_input.strip(), scope)
        if st.button("Compute suggestions", type="primary"):
            try:
                with st.spinner("Enumerating single-attribute alternatives..."):
                    cands = suggest_improvement(
                        brief, ctx,
                        only=PRESETS[scope],
                        return_all=True,
                        min_improvement=-1.0,
                    )
                st.session_state["suggest_payload"] = {
                    "key":   _sug_key,
                    "cands": cands,
                }
            except Exception as _sug_err:
                st.error(f"Could not compute suggestions: {type(_sug_err).__name__}: {_sug_err}")
                st.exception(_sug_err)

        sug_payload = st.session_state.get("suggest_payload")
        if sug_payload and sug_payload.get("key") == _sug_key:
            cands = sug_payload["cands"]
            if cands is None or len(cands) == 0:
                st.warning("No candidate change produced a positive Δ.")
            else:
                cands = cands[cands["Δ"] > 0].reset_index(drop=True)
                if cands.empty:
                    st.warning(
                        "No candidate change produced a positive Δ for this scope. "
                        "Try a different scope, or a different creative."
                    )
                else:
                    best_per_attr = (
                        cands.sort_values("Δ/difficulty", ascending=False)
                             .drop_duplicates(subset=["attribute"], keep="first")
                             .reset_index(drop=True)
                    )
                    best_per_attr["clears_threshold"] = best_per_attr["Δ"] >= MIN_IMPROVEMENT

                                                                              
                    best_per_attr["Δ_pct"]          = (best_per_attr["Δ"]           * 100).round(2)
                    best_per_attr["base_score_pct"] = (best_per_attr["base_score"]  * 100).round(2)
                    best_per_attr["new_score_pct"]  = (best_per_attr["new_score"]   * 100).round(2)
                                                                           
                    best_per_attr["lift_per_diff_pp"] = (best_per_attr["Δ/difficulty"] * 100).round(3)

                    st.markdown("### Menu - best change per attribute")
                    n_above = int(best_per_attr["clears_threshold"].sum())
                    st.caption(
                        f"{len(best_per_attr)} attributes with positive-Δ alternatives - "
                        f"{n_above} clear the worth-doing threshold "
                        f"(Δ ≥ {MIN_IMPROVEMENT * 100:.1f} percentage-points)."
                    )
                    st.dataframe(
                        best_per_attr[[
                            "attribute", "old_value", "new_value",
                            "Δ_pct", "difficulty", "lift_per_diff_pp",
                            "base_score_pct", "new_score_pct",
                            "seen_in_history", "clears_threshold",
                        ]],
                        width="stretch",
                        column_config={
                            "attribute":        st.column_config.TextColumn("Attribute"),
                            "old_value":        st.column_config.TextColumn("Current value"),
                            "new_value":        st.column_config.TextColumn("Proposed value"),
                            "Δ_pct":            st.column_config.NumberColumn(
                                "Δ (pp)", format="%+.2f",
                                help="How many percentage-points the predicted probability changes."),
                            "difficulty":       st.column_config.NumberColumn(
                                "Difficulty", format="%d",
                                help="How hard this change is to implement. "
                                     "1 = very easy (text rewrite / scheduling), "
                                     "6 = extreme (re-shoot, new format). "
                                     "Primary ranking metric is Δ ÷ difficulty."),
                            "lift_per_diff_pp": st.column_config.NumberColumn(
                                "Δ / difficulty (pp)", format="%+.3f",
                                help="Primary ranking metric - percentage-points of "
                                     "lift per unit of implementation effort."),
                            "base_score_pct":   st.column_config.NumberColumn(
                                "Current %", format="%.2f%%"),
                            "new_score_pct":    st.column_config.NumberColumn(
                                "After change %", format="%.2f%%"),
                            "seen_in_history":  st.column_config.NumberColumn(
                                "Seen in history", format="%,d",
                                help="How many historical creatives used this value. "
                                     "Higher = more trustworthy estimate."),
                            "clears_threshold": st.column_config.CheckboxColumn("Worth doing"),
                        },
                        hide_index=True,
                    )

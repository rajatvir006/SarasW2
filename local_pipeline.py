"""
100% local, $0 end-to-end pipeline for the British Airways Customer Feedback
Intelligence Platform. Runs without AWS credentials using data/reviews.csv.

Outputs:
  - data/training_data.csv           (review_text, target — same schema as prepare_training_data.py)
  - lambda/csat_inference/model.pkl  (best TF-IDF + regressor model, reused by Lambda or dashboard)
  - data/results.csv                 (enriched dataset read by dashboard/streamlit_app.py)

Usage:
    python local_pipeline.py
"""
import os
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
from gensim import corpora
from gensim.models import LdaModel
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
INPUT_CSV = ROOT / "data" / "reviews.csv"
TRAINING_CSV = ROOT / "data" / "training_data.csv"
RESULTS_CSV = ROOT / "data" / "results.csv"
MODEL_OUT = ROOT / "lambda" / "csat_inference" / "model.pkl"

DOMAIN_STOP_WORDS = set(ENGLISH_STOP_WORDS) | {
    "flight", "flights", "airline", "airlines", "airways", "british", "ba",
    "would", "also", "us", "get", "got", "one", "told", "said", "time",
    "just", "even", "back", "like", "really", "could", "day", "days",
    "hours", "hour", "plane", "flew", "flying", "fly", "travel", "trip",
}

POSITIVE_WORDS = {
    "good", "great", "excellent", "amazing", "awesome", "wonderful", "fantastic",
    "pleasant", "friendly", "helpful", "comfortable", "clean", "smooth", "prompt",
    "attentive", "lovely", "enjoyed", "enjoyable", "best", "nice", "perfect",
    "impressed", "impressive", "professional", "politeness", "polite", "delicious",
    "tasty", "spacious", "efficient", "easy", "quick", "smoothly", "happy",
    "satisfied", "recommend", "recommended", "brilliant", "outstanding", "superb",
    "seamless", "kind", "caring", "courteous", "relaxing", "value", "worth",
}

NEGATIVE_WORDS = {
    "bad", "worst", "terrible", "horrible", "awful", "poor", "rude", "unhelpful",
    "delayed", "delay", "delays", "late", "cancelled", "cancel", "canceled",
    "missed", "lost", "damaged", "broken", "dirty", "small", "cramped", "uncomfortable",
    "old", "outdated", "atrocious", "disappointed", "disappointing", "disgusting",
    "nightmare", "disaster", "pathetic", "unacceptable", "unprofessional", "appalling",
    "useless", "slow", "queue", "queues", "wait", "waiting", "waited", "refund",
    "compensation", "complaint", "problem", "problems", "issue", "issues", "never",
    "nothing", "stress", "stressful", "expensive", "overpriced", "cold", "soggy",
    "stale", "missing", "error", "failed", "stuck", "chaos", "chaotic", "frustrating",
    "frustrated", "angry", "upset", "apology", "incompetent", "ignored", "denied",
}

NEGATIONS = {"not", "no", "never", "hardly", "barely", "neither", "nor", "without"}

SENTIMENT_TO_PROXY = {"POSITIVE": 5, "MIXED": 3, "NEUTRAL": 3, "NEGATIVE": 1}

RECOMMENDATION_RULES = [
    (
        {"delay", "delayed", "delays", "late", "cancelled", "cancel", "canceled", "missed", "schedule", "connection", "wait", "waiting"},
        "Delays & disruptions: Improve proactive SMS/app delay alerts, automate rebooking options before gate arrival, and provide timely meal/refreshment vouchers for waits over 2 hours.",
    ),
    (
        {"bag", "bags", "luggage", "baggage", "lost", "damaged", "carousel", "suitcase"},
        "Baggage handling: Audit transfer-hub bag scanning at LHR to catch misconnects early, speed up damaged-bag claim resolution, and enable live bag-tracking notifications in the BA app.",
    ),
    (
        {"seat", "seats", "legroom", "cabin", "club", "business", "economy", "entertainment", "screen", "wifi", "charging", "dirty", "broken", "old"},
        "Cabin & seat comfort: Prioritize maintenance sweeps for broken power outlets and IFE screens, refresh aging long-haul cabins, and offer targeted seat-upgrade vouchers for affected passengers.",
    ),
    (
        {"food", "meal", "meals", "drink", "drinks", "catering", "water", "menu", "coffee", "snack", "snacks", "breakfast", "dinner"},
        "In-flight catering: Review long-haul meal quality and portion standards with caterers, restore reliable pre-meal drink service, and communicate menu options ahead of departure.",
    ),
    (
        {"service", "customer", "phone", "call", "refund", "voucher", "website", "online", "booking", "miles", "avios", "agent", "hold", "email"},
        "Customer service & booking: Reduce phone wait times, unify online check-in and booking systems to prevent sync errors, and empower agents to resolve refund/Avios disputes on first contact.",
    ),
    (
        {"crew", "staff", "pilot", "pilots", "attendant", "attendants", "rude", "attitude", "unfriendly", "boarding", "gate", "checkin", "check"},
        "Crew & ground operations: Deliver service-recovery coaching for gate and cabin teams, standardize transparent boarding announcements during delays, and recognize high-performing crew.",
    ),
]

DEFAULT_RECOMMENDATION = (
    "General service recovery: Reach out promptly with a personalized apology, "
    "review the passenger's journey touchpoints with operations, and offer an Avios goodwill gesture where appropriate."
)


def try_vader_analyzer():
    """Use VADER if available locally without triggering network downloads."""
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        return SentimentIntensityAnalyzer()
    except Exception:
        pass
    try:
        from nltk.sentiment.vader import SentimentIntensityAnalyzer
        return SentimentIntensityAnalyzer()
    except Exception:
        return None


def lexicon_sentiment(text: str) -> tuple[str, float]:
    tokens = re.findall(r"[a-z]+", text.lower())
    pos = 0
    neg = 0
    for i, tok in enumerate(tokens):
        negated = i > 0 and tokens[i - 1] in NEGATIONS
        if i > 1 and tokens[i - 2] in NEGATIONS:
            negated = True
        if tok in POSITIVE_WORDS:
            if negated:
                neg += 1
            else:
                pos += 1
        elif tok in NEGATIVE_WORDS:
            if negated:
                pos += 1
            else:
                neg += 1
    total = pos + neg
    if total == 0:
        return "NEUTRAL", 0.0
    compound = round((pos - neg) / np.sqrt(total * total + 15.0), 4)
    if compound >= 0.15:
        return "POSITIVE", compound
    if compound <= -0.15:
        return "NEGATIVE", compound
    if pos > 0 and neg > 0:
        return "MIXED", compound
    return "NEUTRAL", compound


def analyze_sentiment(texts: list[str]) -> tuple[list[str], list[float], str]:
    vader = try_vader_analyzer()
    sentiments, compounds = [], []
    if vader is not None:
        method = "VADER"
        for t in texts:
            s = vader.polarity_scores(t)
            c = s["compound"]
            compounds.append(round(c, 4))
            if c >= 0.05:
                sentiments.append("POSITIVE")
            elif c <= -0.05:
                sentiments.append("NEGATIVE")
            elif s["pos"] > 0 and s["neg"] > 0:
                sentiments.append("MIXED")
            else:
                sentiments.append("NEUTRAL")
    else:
        method = "Local lexicon fallback (install vaderSentiment for VADER)"
        for t in texts:
            label, c = lexicon_sentiment(t)
            sentiments.append(label)
            compounds.append(c)
    return sentiments, compounds, method


def tokenize(text: str) -> list[str]:
    return [
        tok for tok in re.findall(r"[a-z]+", str(text).lower())
        if len(tok) > 2 and tok not in DOMAIN_STOP_WORDS
    ]


def build_recommendation(topic_words: set[str], review_text: str) -> str:
    review_tokens = set(re.findall(r"[a-z]+", str(review_text).lower()))
    best_rec = DEFAULT_RECOMMENDATION
    best_score = 0
    for keywords, rec in RECOMMENDATION_RULES:
        score = 2 * len(topic_words & keywords) + len(review_tokens & keywords)
        if score > best_score:
            best_score = score
            best_rec = rec
    return best_rec


def train_best_csat_model(model_inputs: pd.Series, targets: pd.Series):
    X_train, X_test, y_train, y_test = train_test_split(
        model_inputs, targets, test_size=0.2, random_state=42
    )
    candidates = {
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(n_estimators=120, max_depth=12, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=150, max_depth=3, random_state=42),
    }

    best_name, best_rmse, best_pipeline = None, float("inf"), None
    print("\nModel comparison (80/20 split, local AutoML-style selection):")
    for name, reg in candidates.items():
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=3000, ngram_range=(1, 2), stop_words="english")),
            ("regressor", reg),
        ])
        pipe.fit(X_train, y_train)
        preds = np.clip(pipe.predict(X_test), 1.0, 5.0)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = float(mean_absolute_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))
        print(f"  {name:<18} RMSE={rmse:.3f}  MAE={mae:.3f}  R2={r2:.3f}")
        if rmse < best_rmse:
            best_rmse = rmse
            best_name = name
            best_pipeline = pipe

    print(f"Selected best model: {best_name} (RMSE={best_rmse:.3f})")
    best_pipeline.fit(model_inputs, targets)
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_OUT, "wb") as f:
        pickle.dump(best_pipeline, f)
    print(f"Saved model to {MODEL_OUT}")
    return best_pipeline


def run_lda_topics(df: pd.DataFrame, num_topics: int = 6) -> tuple[pd.Series, dict[str, set[str]]]:
    neg_mask = df["sentiment"].isin(["NEGATIVE", "MIXED"])
    target_indices = df.index[neg_mask].tolist()
    if len(target_indices) < 20:
        target_indices = df.index.tolist()

    tokenized_docs = [tokenize(df.at[i, "review_text"]) for i in target_indices]
    dictionary = corpora.Dictionary(tokenized_docs)
    dictionary.filter_extremes(no_below=3, no_above=0.6)
    corpus = [dictionary.doc2bow(doc) for doc in tokenized_docs]

    lda = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=num_topics,
        random_state=42,
        passes=8,
        alpha="auto",
    )

    topic_labels: dict[int, str] = {}
    topic_words_map: dict[str, set[str]] = {}
    print(f"\nDiscovered LDA topics on {len(target_indices)} negative/mixed reviews:")
    for tid in range(num_topics):
        words = [w for w, _ in lda.show_topic(tid, topn=8)]
        label = " / ".join(words[:3])
        topic_labels[tid] = label
        topic_words_map[label] = set(words)
        print(f"  Topic {tid}: {', '.join(words)}  -> '{label}'")

    assigned = pd.Series("General / Positive feedback", index=df.index, dtype="object")
    for idx, bow in zip(target_indices, corpus):
        if not bow:
            continue
        dist = lda.get_document_topics(bow)
        if dist:
            dom = max(dist, key=lambda x: x[1])[0]
            assigned.at[idx] = topic_labels[dom]
    return assigned, topic_words_map


def main():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Dataset not found: {INPUT_CSV}")

    raw = pd.read_csv(INPUT_CSV)
    print(f"Loaded {len(raw)} reviews from {INPUT_CSV}")

    title_col = "title" if "title" in raw.columns else None
    text_col = next(
        (c for c in ["reviews", "review_text", "review", "text", "comment", "feedback", "Reviews"] if c in raw.columns),
        raw.columns[0],
    )
    titles = raw[title_col].fillna("").astype(str).str.strip() if title_col else pd.Series([""] * len(raw))
    bodies = raw[text_col].fillna("No comment provided.").astype(str).str.strip()
    full_text = (titles + ". " + bodies).str.strip(". ")

    sentiments, compounds, method = analyze_sentiment(full_text.tolist())
    print(f"Sentiment engine: {method}")

    df = pd.DataFrame({
        "review_id": [f"local-{i}" for i in range(len(raw))],
        "review_title": titles,
        "review_text": full_text,
        "sentiment": sentiments,
        "sentiment_score": compounds,
        "route": raw["route"].fillna("unknown") if "route" in raw.columns else "unknown",
        "cabin_class": raw["cabin_class"].fillna("unknown") if "cabin_class" in raw.columns else "unknown",
    })
    df["model_input"] = "[" + df["sentiment"] + "] " + df["review_text"]

    if "rating" in raw.columns:
        df["target"] = pd.to_numeric(raw["rating"], errors="coerce").fillna(3.0)
        print("Using real rating column as target.")
    else:
        df["target"] = df["sentiment"].map(SENTIMENT_TO_PROXY).fillna(3.0)
        print("No rating column found — using sentiment-derived CSAT proxy (POSITIVE=5, MIXED/NEUTRAL=3, NEGATIVE=1).")

    # Save training_data.csv (same schema as ml/prepare_training_data.py)
    df[["model_input", "target"]].rename(columns={"model_input": "review_text"}).to_csv(TRAINING_CSV, index=False)
    print(f"Wrote {TRAINING_CSV}")

    # Train & compare CSAT models, save best to lambda/csat_inference/model.pkl
    model = train_best_csat_model(df["model_input"], df["target"])
    df["csat_score"] = np.round(np.clip(model.predict(df["model_input"]), 1.0, 5.0), 2)

    # LDA topic modeling on negative/mixed reviews
    df["topic"], topic_words_map = run_lda_topics(df, num_topics=6)

    # Generate actionable recommendations for negative/mixed reviews
    recs = []
    for _, row in df.iterrows():
        if row["sentiment"] in ("NEGATIVE", "MIXED"):
            twords = topic_words_map.get(row["topic"], set())
            recs.append(build_recommendation(twords, row["review_text"]))
        else:
            recs.append("")
    df["recommendation"] = recs

    out_cols = [
        "review_id", "review_title", "review_text", "sentiment",
        "sentiment_score", "topic", "csat_score", "recommendation",
        "route", "cabin_class",
    ]
    df[out_cols].to_csv(RESULTS_CSV, index=False)
    print(f"\nWrote {len(df)} enriched rows to {RESULTS_CSV}")
    print("\nSentiment breakdown:")
    print(df["sentiment"].value_counts().to_string())


if __name__ == "__main__":
    main()

"""
Reads the raw reviews CSV, runs Comprehend sentiment locally (same calls
the orchestrator Lambda makes, run here once for training data prep so
you don't wait on Lambda logs to build your training set), and builds a
labeled dataset for CSAT prediction.

If your CSV has a `rating` column (e.g. 1-5 stars), that's used directly
as the label. If not, a proxy label is derived from Comprehend sentiment
(Positive=5, Mixed=3, Negative=1) — good enough for a working demo model,
but a real rating column will make CSAT predictions far more meaningful,
so use one if your dataset has it.

Usage:
    python ml/prepare_training_data.py --input data/reviews.csv \
        --output data/training_data.csv --bucket <your-bucket> --sample 600
"""
import argparse

import boto3
import pandas as pd

SENTIMENT_TO_PROXY_LABEL = {"POSITIVE": 5, "MIXED": 3, "NEUTRAL": 3, "NEGATIVE": 1}


def guess_text_column(df: pd.DataFrame) -> str:
    for c in ["reviews", "review_text", "review", "text", "comment", "feedback", "Reviews"]:
        if c in df.columns:
            return c
    return df.columns[0]


def run_comprehend_batch(texts: list, region: str) -> list:
    comprehend = boto3.client("comprehend", region_name=region)
    results = []
    for i in range(0, len(texts), 25):
        batch = [t[:4500] if t.strip() else "No comment provided." for t in texts[i:i + 25]]
        resp = comprehend.batch_detect_sentiment(TextList=batch, LanguageCode="en")
        for r in resp["ResultList"]:
            results.append(r["Sentiment"])
        print(f"Comprehend: processed {min(i + 25, len(texts))}/{len(texts)}")
    return results


def main(input_csv: str, output_csv: str, bucket: str, sample: int, region: str):
    df = pd.read_csv(input_csv)
    text_col = guess_text_column(df)
    print(f"Using text column: {text_col}")

    df = df.sample(n=min(sample, len(df)), random_state=42).reset_index(drop=True)
    df[text_col] = df[text_col].fillna("No comment provided.")
    if "title" in df.columns:
        df[text_col] = df["title"].fillna("").str.strip() + ". " + df[text_col]

    sentiments = run_comprehend_batch(df[text_col].tolist(), region)
    df["sentiment"] = sentiments
    df["model_input"] = "[" + df["sentiment"] + "] " + df[text_col]

    if "rating" in df.columns:
        df["csat_label"] = pd.to_numeric(df["rating"], errors="coerce").fillna(3)
        print("Using real rating column as label.")
    else:
        df["csat_label"] = df["sentiment"].map(SENTIMENT_TO_PROXY_LABEL).fillna(3)
        print("No rating column found — using sentiment-derived proxy label. "
              "For a stronger model, add a real 1-5 rating column if available.")

    out = df[["model_input", "csat_label"]].rename(
        columns={"model_input": "review_text", "csat_label": "target"}
    )
    out.to_csv(output_csv, index=False)
    print(f"Wrote {len(out)} labeled rows to {output_csv}")

    s3 = boto3.client("s3", region_name=region)
    s3.upload_file(output_csv, bucket, "processed/training_data.csv")
    print(f"Uploaded to s3://{bucket}/processed/training_data.csv "
          f"(Autopilot reads training data from S3)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/reviews.csv")
    parser.add_argument("--output", default="data/training_data.csv")
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--sample", type=int, default=1300,
                         help="Cap on rows sent to Comprehend — controls cost "
                              "(default 1300 = full dataset, still only ~$3-5 total)")
    parser.add_argument("--region", default="us-east-1")
    args = parser.parse_args()
    main(args.input, args.output, args.bucket, args.sample, args.region)

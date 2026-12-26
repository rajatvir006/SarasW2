"""
Orchestrator Lambda.

Trigger: S3 ObjectCreated event on raw/*.csv
What it does:
  1. Reads the uploaded CSV from S3
  2. Batches reviews to Comprehend (sentiment, entities, key phrases)
     — BatchDetectSentiment etc. support up to 25 docs per call, so we
     chunk to control both latency and cost
  3. Writes structured results to DynamoDB
  4. Invokes the CSAT inference Lambda and Bedrock recommend Lambda async
     for each review (fire-and-forget, so this Lambda returns fast)

Environment variables expected:
  RESULTS_TABLE        DynamoDB table name
  CSAT_LAMBDA_NAME      name of the CSAT inference Lambda
  RECOMMEND_LAMBDA_NAME name of the Bedrock recommend Lambda
  SAMPLE_SIZE           max reviews to process per upload (cost control), default 600
"""
import csv
import io
import json
import os
import uuid

import boto3

s3 = boto3.client("s3")
comprehend = boto3.client("comprehend")
dynamodb = boto3.resource("dynamodb")
lambda_client = boto3.client("lambda")

RESULTS_TABLE = os.environ.get("RESULTS_TABLE", "ba-feedback-results")
CSAT_LAMBDA_NAME = os.environ.get("CSAT_LAMBDA_NAME", "ba-csat-inference")
RECOMMEND_LAMBDA_NAME = os.environ.get("RECOMMEND_LAMBDA_NAME", "ba-bedrock-recommend")
SAMPLE_SIZE = int(os.environ.get("SAMPLE_SIZE", "1300"))  # this dataset is small enough to run in full
BATCH_SIZE = 25  # Comprehend batch API limit


def chunked(iterable, size):
    for i in range(0, len(iterable), size):
        yield iterable[i:i + size]


def handler(event, context):
    table = dynamodb.Table(RESULTS_TABLE)
    record = event["Records"][0]
    bucket = record["s3"]["bucket"]["name"]
    key = record["s3"]["object"]["key"]

    obj = s3.get_object(Bucket=bucket, Key=key)
    text = obj["Body"].read().decode("utf-8")
    reader = csv.DictReader(io.StringIO(text))
    rows = list(reader)[:SAMPLE_SIZE]  # cost control: cap the sample

    text_col = _guess_text_column(rows[0]) if rows else "review_text"
    processed = 0

    for batch in chunked(rows, BATCH_SIZE):
        titles = [(r.get("title") or "").strip() for r in batch]
        bodies = [(r.get(text_col) or "").strip() for r in batch]
        # Titles in this dataset are often the most quotable line of the review —
        # prepending them gives Comprehend a bit more signal for sentiment/entities.
        texts = [
            (f"{t}. {b}" if t else b)[:4500]  # stay under Comprehend's 5000-byte doc limit with margin
            for t, b in zip(titles, bodies)
        ]
        texts = [t if t.strip() else "No comment provided." for t in texts]

        sentiment_resp = comprehend.batch_detect_sentiment(
            TextList=texts, LanguageCode="en"
        )
        entities_resp = comprehend.batch_detect_entities(
            TextList=texts, LanguageCode="en"
        )
        phrases_resp = comprehend.batch_detect_key_phrases(
            TextList=texts, LanguageCode="en"
        )

        for idx, row in enumerate(batch):
            review_id = str(uuid.uuid4())
            sentiment_result = _find_result(sentiment_resp["ResultList"], idx)
            entities_result = _find_result(entities_resp["ResultList"], idx)
            phrases_result = _find_result(phrases_resp["ResultList"], idx)

            item = {
                "review_id": review_id,
                "review_title": titles[idx] or "",
                "review_text": texts[idx],
                "sentiment": sentiment_result.get("Sentiment", "UNKNOWN") if sentiment_result else "UNKNOWN",
                "sentiment_scores": _decimal_safe(sentiment_result.get("SentimentScore", {})) if sentiment_result else {},
                "entities": [e["Text"] for e in (entities_result.get("Entities", []) if entities_result else [])][:10],
                "key_phrases": [p["Text"] for p in (phrases_result.get("KeyPhrases", []) if phrases_result else [])][:10],
                # This dataset doesn't include route/cabin_class/date columns, so these
                # default to "unknown" — dashboard and Lex fall back gracefully.
                "route": row.get("route", "unknown"),
                "cabin_class": row.get("cabin_class", "unknown"),
                "review_date": row.get("date", "unknown"),
            }
            table.put_item(Item=item)
            processed += 1

            # Fire-and-forget async invokes — orchestrator doesn't wait on these
            lambda_client.invoke(
                FunctionName=CSAT_LAMBDA_NAME,
                InvocationType="Event",
                Payload=json.dumps({"review_id": review_id}),
            )
            if item["sentiment"] in ("NEGATIVE", "MIXED"):
                lambda_client.invoke(
                    FunctionName=RECOMMEND_LAMBDA_NAME,
                    InvocationType="Event",
                    Payload=json.dumps({"review_id": review_id}),
                )

    return {"statusCode": 200, "processed": processed}


def _guess_text_column(sample_row: dict) -> str:
    candidates = ["reviews", "review_text", "review", "text", "comment", "feedback", "Reviews"]
    for c in candidates:
        if c in sample_row:
            return c
    return list(sample_row.keys())[0]


def _find_result(result_list, index):
    for r in result_list:
        if r["Index"] == index:
            return r
    return {}


def _decimal_safe(d: dict) -> dict:
    return {k: float(v) for k, v in d.items()}

"""
CSAT Inference Lambda — zero ongoing cost.

Instead of calling a SageMaker real-time endpoint (which bills hourly),
this Lambda loads a small model file (model.pkl, produced by
ml/train_csat_model.py after the Autopilot job + Batch Transform run)
that's packaged directly into the Lambda deployment zip. Inference is a
few milliseconds and completely free beyond normal Lambda pricing
(covered by free tier at this project's volume).

model.pkl is a scikit-learn pipeline (TF-IDF + gradient boosting, or
whatever won the Autopilot comparison — see ml/train_csat_model.py for
how the winning approach is distilled into this artifact) predicting a
CSAT score 1-5 from review text + sentiment features.

Trigger: async invoke from the orchestrator Lambda, payload {"review_id": "..."}
"""
import json
import os
import pickle

import boto3

dynamodb = boto3.resource("dynamodb")
RESULTS_TABLE = os.environ.get("RESULTS_TABLE", "ba-feedback-results")

_model = None


def _load_model():
    global _model
    if _model is None:
        model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
        with open(model_path, "rb") as f:
            _model = pickle.load(f)
    return _model


def handler(event, context):
    review_id = event["review_id"]
    table = dynamodb.Table(RESULTS_TABLE)

    item = table.get_item(Key={"review_id": review_id}).get("Item")
    if not item:
        return {"statusCode": 404, "body": "review not found"}

    model = _load_model()
    features = _build_features(item)
    csat_score = float(model.predict([features])[0])
    csat_score = max(1.0, min(5.0, csat_score))  # clamp to valid CSAT range

    table.update_item(
        Key={"review_id": review_id},
        UpdateExpression="SET csat_score = :s",
        ExpressionAttributeValues={":s": str(round(csat_score, 2))},
    )

    return {"statusCode": 200, "csat_score": csat_score}


def _build_features(item: dict) -> str:
    """
    The trained model takes raw text (TF-IDF handles vectorization
    internally) plus sentiment prepended as a cheap signal boost.
    """
    sentiment = item.get("sentiment", "UNKNOWN")
    text = item.get("review_text", "")
    return f"[{sentiment}] {text}"

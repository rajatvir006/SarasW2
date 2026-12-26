"""
Bedrock Recommendation Lambda.

Trigger: async invoke from orchestrator, only for NEGATIVE/MIXED reviews
(cost control — no point generating recommendations for happy customers).

Uses Claude Haiku via Bedrock (cheapest capable model) with a short,
constrained prompt and low max_tokens to keep per-call cost tiny.
"""
import json
import os

import boto3

bedrock = boto3.client("bedrock-runtime")
dynamodb = boto3.resource("dynamodb")
RESULTS_TABLE = os.environ.get("RESULTS_TABLE", "ba-feedback-results")
MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", "anthropic.claude-3-haiku-20240307-v1:0")

PROMPT_TEMPLATE = """You are a service-recovery analyst for an airline. Given this
customer review, write ONE specific, actionable recommendation (max 2 sentences)
for the operations team. Be concrete — name the service dimension involved
(e.g. baggage, catering, seat comfort, crew, delays, check-in). Do not repeat
the review back to the customer; this is an internal ops note.

Review sentiment: {sentiment}
Key phrases: {key_phrases}
Review: {review_text}

Internal recommendation:"""


def handler(event, context):
    review_id = event["review_id"]
    table = dynamodb.Table(RESULTS_TABLE)

    item = table.get_item(Key={"review_id": review_id}).get("Item")
    if not item:
        return {"statusCode": 404, "body": "review not found"}

    prompt = PROMPT_TEMPLATE.format(
        sentiment=item.get("sentiment", "UNKNOWN"),
        key_phrases=", ".join(item.get("key_phrases", [])[:5]),
        review_text=item.get("review_text", "")[:1500],
    )

    response = bedrock.invoke_model(
        modelId=MODEL_ID,
        body=json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 120,
            "messages": [{"role": "user", "content": prompt}],
        }),
    )
    body = json.loads(response["body"].read())
    recommendation = body["content"][0]["text"].strip()

    table.update_item(
        Key={"review_id": review_id},
        UpdateExpression="SET recommendation = :r",
        ExpressionAttributeValues={":r": recommendation},
    )

    return {"statusCode": 200, "recommendation": recommendation}

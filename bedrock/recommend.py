"""
Runs Bedrock recommendation generation as a one-time batch job over all
NEGATIVE/MIXED reviews already in DynamoDB. Do this once before your demo
so the dashboard has recommendations ready to show — no need to wait on
live Bedrock calls during the live demo itself.

Cost: Claude Haiku, ~100-150 input tokens + ~80 output tokens per review,
at typical BA review volumes (150-250 negative/mixed reviews in a 600
sample) this runs about $1-3 total.

Usage:
    python bedrock/recommend.py --table ba-feedback-results
"""
import argparse
import json
import time

import boto3

PROMPT_TEMPLATE = """You are a service-recovery analyst for an airline. Given this
customer review, write ONE specific, actionable recommendation (max 2 sentences)
for the operations team. Be concrete — name the service dimension involved
(e.g. baggage, catering, seat comfort, crew, delays, check-in). Do not repeat
the review back to the customer; this is an internal ops note.

Review sentiment: {sentiment}
Key phrases: {key_phrases}
Review: {review_text}

Internal recommendation:"""


def scan_negative_mixed(table_name: str, region: str) -> list:
    dynamodb = boto3.resource("dynamodb", region_name=region)
    table = dynamodb.Table(table_name)
    items = []
    resp = table.scan()
    items.extend(resp["Items"])
    while "LastEvaluatedKey" in resp:
        resp = table.scan(ExclusiveStartKey=resp["LastEvaluatedKey"])
        items.extend(resp["Items"])
    return [i for i in items if i.get("sentiment") in ("NEGATIVE", "MIXED")
            and not i.get("recommendation")]


def main(table_name: str, model_id: str, region: str):
    bedrock = boto3.client("bedrock-runtime", region_name=region)
    dynamodb = boto3.resource("dynamodb", region_name=region)
    table = dynamodb.Table(table_name)

    targets = scan_negative_mixed(table_name, region)
    print(f"Generating recommendations for {len(targets)} negative/mixed reviews "
          f"(est. cost: ${len(targets) * 0.012:.2f})")

    for i, item in enumerate(targets):
        prompt = PROMPT_TEMPLATE.format(
            sentiment=item.get("sentiment", "UNKNOWN"),
            key_phrases=", ".join(item.get("key_phrases", [])[:5]),
            review_text=item.get("review_text", "")[:1500],
        )
        response = bedrock.invoke_model(
            modelId=model_id,
            body=json.dumps({
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 120,
                "messages": [{"role": "user", "content": prompt}],
            }),
        )
        body = json.loads(response["body"].read())
        recommendation = body["content"][0]["text"].strip()

        table.update_item(
            Key={"review_id": item["review_id"]},
            UpdateExpression="SET recommendation = :r",
            ExpressionAttributeValues={":r": recommendation},
        )
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(targets)} done")
        time.sleep(0.2)  # gentle pacing, avoids throttling

    print("Done. Recommendations written to DynamoDB.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", default="ba-feedback-results")
    parser.add_argument("--model-id", default="anthropic.claude-3-haiku-20240307-v1:0")
    parser.add_argument("--region", default="us-east-1")
    args = parser.parse_args()
    main(args.table, args.model_id, args.region)

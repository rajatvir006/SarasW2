"""
Lex fulfillment Lambda — set this as the fulfillment code hook for the
bot in lex_bot_config.json. Answers each intent by aggregating results
already sitting in DynamoDB (no extra AWS AI calls at query time, so this
costs essentially nothing beyond the Lex request itself).
"""
import os
from collections import Counter

import boto3

dynamodb = boto3.resource("dynamodb")
RESULTS_TABLE = os.environ.get("RESULTS_TABLE", "ba-feedback-results")


def scan_all(table):
    items = []
    resp = table.scan()
    items.extend(resp["Items"])
    while "LastEvaluatedKey" in resp:
        resp = table.scan(ExclusiveStartKey=resp["LastEvaluatedKey"])
        items.extend(resp["Items"])
    return items


def handler(event, context):
    table = dynamodb.Table(RESULTS_TABLE)
    intent_name = event["sessionState"]["intent"]["name"]
    slots = event["sessionState"]["intent"].get("slots") or {}
    route = None
    if slots.get("Route") and slots["Route"].get("value"):
        route = slots["Route"]["value"]["interpretedValue"]

    items = scan_all(table)
    if route:
        items = [i for i in items if i.get("route", "").lower() == route.lower()]

    if intent_name == "GetSentimentTrend":
        counts = Counter(i.get("sentiment", "UNKNOWN") for i in items)
        total = sum(counts.values()) or 1
        message = (
            f"Out of {total} reviews{' for ' + route if route else ''}: "
            f"{counts.get('POSITIVE', 0)} positive, "
            f"{counts.get('NEGATIVE', 0)} negative, "
            f"{counts.get('NEUTRAL', 0)} neutral, "
            f"{counts.get('MIXED', 0)} mixed."
        )

    elif intent_name == "GetCSATScore":
        scores = [float(i["csat_score"]) for i in items if i.get("csat_score")]
        avg = sum(scores) / len(scores) if scores else 0
        message = (
            f"Average predicted CSAT score{' for ' + route if route else ''} "
            f"is {avg:.2f} out of 5, based on {len(scores)} scored reviews."
        )

    elif intent_name == "GetTopIssues":
        topics = Counter(i.get("topic", "unlabeled") for i in items if i.get("topic"))
        top = topics.most_common(3)
        message = "Top recurring themes: " + "; ".join(f"{t} ({c} reviews)" for t, c in top) \
            if top else "No topic data available yet."

    elif intent_name == "GetRecommendations":
        recs = [i["recommendation"] for i in items if i.get("recommendation")][:3]
        message = " | ".join(recs) if recs else "No recommendations generated yet."

    else:
        message = "I can tell you about sentiment trends, CSAT scores, top issues, or recommendations."

    return {
        "sessionState": {
            "dialogAction": {"type": "Close"},
            "intent": {"name": intent_name, "state": "Fulfilled"},
        },
        "messages": [{"contentType": "PlainText", "content": message}],
    }

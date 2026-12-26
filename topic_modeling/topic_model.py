"""
Topic modeling via LDA (gensim) — runs entirely locally, zero AWS cost.
Extracts thematic categories (e.g. seat comfort, delays, catering) from
the review text and writes the dominant topic label back to DynamoDB for
each review.

Usage:
    python topic_modeling/topic_model.py --table ba-feedback-results --num-topics 6
"""
import argparse

import boto3
import nltk
import pandas as pd
from gensim import corpora
from gensim.models import LdaModel
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

STOP_WORDS = set(stopwords.words("english")) | {
    "flight", "airline", "airways", "british", "would", "also", "us", "get", "one",
}


def preprocess(text: str) -> list:
    tokens = word_tokenize(text.lower())
    return [t for t in tokens if t.isalpha() and t not in STOP_WORDS and len(t) > 2]


def scan_all_reviews(table_name: str, region: str) -> list:
    dynamodb = boto3.resource("dynamodb", region_name=region)
    table = dynamodb.Table(table_name)
    items = []
    resp = table.scan()
    items.extend(resp["Items"])
    while "LastEvaluatedKey" in resp:
        resp = table.scan(ExclusiveStartKey=resp["LastEvaluatedKey"])
        items.extend(resp["Items"])
    return items


def main(table_name: str, num_topics: int, region: str):
    items = scan_all_reviews(table_name, region)
    print(f"Loaded {len(items)} reviews from DynamoDB")

    texts = [preprocess(item.get("review_text", "")) for item in items]
    texts = [t for t in texts if t]  # drop empty

    dictionary = corpora.Dictionary(texts)
    dictionary.filter_extremes(no_below=3, no_above=0.6)
    corpus = [dictionary.doc2bow(t) for t in texts]

    lda = LdaModel(
        corpus=corpus, id2word=dictionary, num_topics=num_topics,
        random_state=42, passes=10, alpha="auto",
    )

    print("\nDiscovered topics:")
    topic_labels = {}
    for topic_id in range(num_topics):
        words = [w for w, _ in lda.show_topic(topic_id, topn=6)]
        label = " / ".join(words[:3])
        topic_labels[topic_id] = label
        print(f"  Topic {topic_id}: {', '.join(words)}  -> label: '{label}'")

    dynamodb = boto3.resource("dynamodb", region_name=region)
    table = dynamodb.Table(table_name)
    updated = 0
    for item, bow in zip(items, corpus):
        if not bow:
            continue
        topic_dist = lda.get_document_topics(bow)
        if not topic_dist:
            continue
        dominant_topic = max(topic_dist, key=lambda x: x[1])[0]
        table.update_item(
            Key={"review_id": item["review_id"]},
            UpdateExpression="SET topic = :t",
            ExpressionAttributeValues={":t": topic_labels[dominant_topic]},
        )
        updated += 1

    print(f"\nUpdated {updated} reviews with dominant topic labels.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", default="ba-feedback-results")
    parser.add_argument("--num-topics", type=int, default=6)
    parser.add_argument("--region", default="us-east-1")
    args = parser.parse_args()
    main(args.table, args.num_topics, args.region)

"""
Creates the DynamoDB results table (on-demand billing = pay only for what
you use, free tier covers this project's entire scale).

Table schema:
  review_id (PK, string)
  sentiment, sentiment_confidence, entities, key_phrases  (from Comprehend)
  topics                                                  (from LDA)
  csat_score                                              (from SageMaker)
  recommendation                                          (from Bedrock)
  route, cabin_class, review_date                         (metadata, if present)

Usage:
    python scripts/setup_dynamodb.py --table ba-feedback-results --region us-east-1
"""
import argparse
import boto3


def main(table_name: str, region: str):
    ddb = boto3.client("dynamodb", region_name=region)

    existing = ddb.list_tables()["TableNames"]
    if table_name in existing:
        print(f"Table {table_name} already exists — skipping creation.")
        return

    ddb.create_table(
        TableName=table_name,
        KeySchema=[{"AttributeName": "review_id", "KeyType": "HASH"}],
        AttributeDefinitions=[
            {"AttributeName": "review_id", "AttributeType": "S"},
        ],
        BillingMode="PAY_PER_REQUEST",  # on-demand — no idle cost, no capacity planning
    )
    waiter = ddb.get_waiter("table_exists")
    waiter.wait(TableName=table_name)
    print(f"Created table: {table_name} (on-demand billing mode)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", default="ba-feedback-results")
    parser.add_argument("--region", default="us-east-1")
    args = parser.parse_args()
    main(args.table, args.region)

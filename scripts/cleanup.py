"""
Run this after EVERY session, especially after a demo. Checks for and
removes anything that could still be billing you hourly.

This won't delete your data (S3, DynamoDB) — only compute/hosting
resources that cost money while idle.

Usage:
    python scripts/cleanup.py --region us-east-1
"""
import argparse

import boto3


def cleanup_sagemaker(region: str):
    sm = boto3.client("sagemaker", region_name=region)

    endpoints = sm.list_endpoints()["Endpoints"]
    if not endpoints:
        print("No SageMaker endpoints found. Good.")
    for ep in endpoints:
        print(f"FOUND ENDPOINT (this bills hourly!): {ep['EndpointName']} — deleting...")
        sm.delete_endpoint(EndpointName=ep["EndpointName"])
        sm.delete_endpoint_config(EndpointConfigName=ep["EndpointName"])

    models = sm.list_models()["Models"]
    for m in models:
        if m["ModelName"].startswith("ba-csat-model"):
            print(f"Deleting leftover model object: {m['ModelName']}")
            sm.delete_model(ModelName=m["ModelName"])

    running_jobs = sm.list_auto_ml_jobs(
        StatusEquals="InProgress"
    ).get("AutoMLJobSummaries", [])
    for job in running_jobs:
        if job["AutoMLJobName"].startswith("ba-csat-autopilot"):
            print(f"Stopping in-progress Autopilot job: {job['AutoMLJobName']}")
            sm.stop_auto_ml_job(AutoMLJobName=job["AutoMLJobName"])

    running_transforms = sm.list_transform_jobs(StatusEquals="InProgress").get(
        "TransformJobSummaries", []
    )
    for t in running_transforms:
        if t["TransformJobName"].startswith("ba-csat-transform"):
            print(f"Stopping in-progress transform job: {t['TransformJobName']}")
            sm.stop_transform_job(TransformJobName=t["TransformJobName"])


def main(region: str):
    print("=== Checking for anything that could still be billing you ===\n")
    cleanup_sagemaker(region)
    print("\nNote: Lambda, DynamoDB (on-demand), S3, API Gateway, and Lex "
          "don't bill while idle — nothing to clean up there.")
    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", default="us-east-1")
    args = parser.parse_args()
    main(args.region)

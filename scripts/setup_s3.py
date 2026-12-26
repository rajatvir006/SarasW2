"""
Creates the S3 data lake bucket with raw/, processed/, models/, logs/ prefixes.

Usage:
    python scripts/setup_s3.py --bucket ba-feedback-platform-<yourname> --region us-east-1
"""
import argparse
import boto3
from botocore.exceptions import ClientError


def main(bucket: str, region: str):
    s3 = boto3.client("s3", region_name=region)

    try:
        if region == "us-east-1":
            s3.create_bucket(Bucket=bucket)
        else:
            s3.create_bucket(
                Bucket=bucket,
                CreateBucketConfiguration={"LocationConstraint": region},
            )
        print(f"Created bucket: {bucket}")
    except ClientError as e:
        if e.response["Error"]["Code"] in ("BucketAlreadyOwnedByYou",):
            print(f"Bucket {bucket} already exists (owned by you) — continuing.")
        else:
            raise

    # Block public access — this bucket holds customer feedback data
    s3.put_public_access_block(
        Bucket=bucket,
        PublicAccessBlockConfiguration={
            "BlockPublicAcls": True,
            "IgnorePublicAcls": True,
            "BlockPublicPolicy": True,
            "RestrictPublicBuckets": True,
        },
    )

    for prefix in ["raw/", "processed/", "models/", "logs/", "recommendations/"]:
        s3.put_object(Bucket=bucket, Key=prefix)
        print(f"Created prefix: {prefix}")

    # Enable versioning — cheap insurance against accidental overwrites
    s3.put_bucket_versioning(
        Bucket=bucket, VersioningConfiguration={"Status": "Enabled"}
    )

    print(f"\nDone. Upload your CSV with:\n"
          f"  aws s3 cp data/reviews.csv s3://{bucket}/raw/reviews.csv")
    print(f"\nSave this bucket name — every other script needs it: {bucket}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--region", default="us-east-1")
    args = parser.parse_args()
    main(args.bucket, args.region)

"""
Two things happen here, and it's worth understanding why both exist:

1. REAL SageMaker Autopilot job, capped at 30 min / 10 candidates
   (~$3-6). This is the actual AWS AutoML service from your architecture
   diagram — it trains, evaluates candidates, and you get real console
   screenshots/metrics for your submission. We score the dataset with
   Batch Transform (auto-terminates), never a persistent endpoint.

2. A local scikit-learn model (TF-IDF + Gradient Boosting), trained on
   the same data, distilled into lambda/csat_inference/model.pkl.
   This exists because packaging Autopilot's actual winning container
   into a Lambda function isn't practical without hosting it (which
   means... a billed endpoint, the thing we're avoiding). The local
   model serves the live demo instantly and for free; the Autopilot job
   is your proof that the real AWS AutoML pipeline ran and produced a
   comparable/better model on the full dataset via Batch Transform.

Usage:
    python ml/train_csat_model.py --bucket <your-bucket> --role-arn <sagemaker-role-arn>
"""
import argparse
import pickle
import time

import boto3
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

MAX_RUNTIME_SECONDS = 1800  # 30 minutes hard cap
MAX_CANDIDATES = 10


def run_autopilot_job(bucket: str, role_arn: str, region: str) -> str:
    sm = boto3.client("sagemaker", region_name=region)
    job_name = f"ba-csat-autopilot-{int(time.time())}"

    sm.create_auto_ml_job(
        AutoMLJobName=job_name,
        InputDataConfig=[{
            "DataSource": {
                "S3DataSource": {
                    "S3DataType": "S3Prefix",
                    "S3Uri": f"s3://{bucket}/processed/training_data.csv",
                }
            },
            "TargetAttributeName": "target",
        }],
        OutputDataConfig={"S3OutputPath": f"s3://{bucket}/models/"},
        ProblemType="Regression",
        AutoMLJobObjective={"MetricName": "MSE"},
        AutoMLJobConfig={
            "CompletionCriteria": {
                "MaxCandidates": MAX_CANDIDATES,
                "MaxAutoMLJobRuntimeInSeconds": MAX_RUNTIME_SECONDS,
            }
        },
        RoleArn=role_arn,
    )
    print(f"Started Autopilot job: {job_name} (capped at {MAX_CANDIDATES} candidates, "
          f"{MAX_RUNTIME_SECONDS}s runtime — expect ~$3-6)")

    while True:
        desc = sm.describe_auto_ml_job(AutoMLJobName=job_name)
        status = desc["AutoMLJobStatus"]
        print(f"  status: {status} ({desc.get('AutoMLJobSecondaryStatus', '')})")
        if status in ("Completed", "Failed", "Stopped"):
            break
        time.sleep(60)

    if status != "Completed":
        print(f"WARNING: Autopilot job ended with status {status}, "
              f"proceeding with local model only.")
        return None

    best = desc["BestCandidate"]
    print(f"Best candidate: {best['CandidateName']}, "
          f"objective value: {best['FinalAutoMLJobObjectiveMetric']['Value']}")
    return job_name


def run_batch_transform(bucket: str, role_arn: str, region: str, job_name: str):
    """Scores the full dataset with the best candidate, no persistent endpoint."""
    sm = boto3.client("sagemaker", region_name=region)
    desc = sm.describe_auto_ml_job(AutoMLJobName=job_name)
    best_candidate = desc["BestCandidate"]

    model_name = f"ba-csat-model-{int(time.time())}"
    sm.create_model(
        ModelName=model_name,
        Containers=best_candidate["InferenceContainers"],
        ExecutionRoleArn=role_arn,
    )

    transform_job_name = f"ba-csat-transform-{int(time.time())}"
    sm.create_transform_job(
        TransformJobName=transform_job_name,
        ModelName=model_name,
        TransformInput={
            "DataSource": {
                "S3DataSource": {
                    "S3DataType": "S3Prefix",
                    "S3Uri": f"s3://{bucket}/processed/training_data.csv",
                }
            },
            "ContentType": "text/csv",
            "SplitType": "Line",
        },
        TransformOutput={"S3OutputPath": f"s3://{bucket}/processed/csat_predictions/"},
        TransformResources={"InstanceType": "ml.m5.large", "InstanceCount": 1},
    )
    print(f"Batch Transform job started: {transform_job_name} "
          f"(auto-terminates when done, no ongoing cost)")

    while True:
        d = sm.describe_transform_job(TransformJobName=transform_job_name)
        status = d["TransformJobStatus"]
        print(f"  transform status: {status}")
        if status in ("Completed", "Failed", "Stopped"):
            break
        time.sleep(30)

    # Clean up the model object immediately — it's free but tidy is good practice
    sm.delete_model(ModelName=model_name)
    print(f"Batch transform {status}. Results in "
          f"s3://{bucket}/processed/csat_predictions/. Model object cleaned up.")


def train_local_distilled_model(training_csv: str, model_out_path: str):
    df = pd.read_csv(training_csv)
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=3000, ngram_range=(1, 2), stop_words="english")),
        ("regressor", GradientBoostingRegressor(n_estimators=150, max_depth=3, random_state=42)),
    ])
    pipeline.fit(df["review_text"], df["target"])

    with open(model_out_path, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"Local distilled model trained and saved to {model_out_path} "
          f"(used by the zero-cost live-demo Lambda)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--role-arn", required=True, help="ARN of ba-sagemaker-autopilot-role")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--training-csv", default="data/training_data.csv")
    parser.add_argument("--skip-autopilot", action="store_true",
                         help="Skip the real AWS job and only train the local model "
                              "(use this to iterate quickly/free before your final real run)")
    args = parser.parse_args()

    if not args.skip_autopilot:
        job = run_autopilot_job(args.bucket, args.role_arn, args.region)
        if job:
            run_batch_transform(args.bucket, args.role_arn, args.region, job)
    else:
        print("Skipping Autopilot (--skip-autopilot) — local model only.")

    train_local_distilled_model(args.training_csv, "lambda/csat_inference/model.pkl")

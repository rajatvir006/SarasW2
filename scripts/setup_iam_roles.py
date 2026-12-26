"""
Creates least-privilege IAM roles for each Lambda + the SageMaker Autopilot
job, and attaches the policies from infra/iam_policies/ (with BUCKET_NAME
substituted for your real bucket name).

Usage:
    python scripts/setup_iam_roles.py --bucket ba-feedback-platform-<yourname>
"""
import argparse
import json
import time
import boto3

LAMBDA_TRUST_POLICY = {
    "Version": "2012-10-17",
    "Statement": [{
        "Effect": "Allow",
        "Principal": {"Service": "lambda.amazonaws.com"},
        "Action": "sts:AssumeRole",
    }],
}

SAGEMAKER_TRUST_POLICY = {
    "Version": "2012-10-17",
    "Statement": [{
        "Effect": "Allow",
        "Principal": {"Service": "sagemaker.amazonaws.com"},
        "Action": "sts:AssumeRole",
    }],
}

ROLES = [
    ("ba-lambda-orchestrator-role", LAMBDA_TRUST_POLICY,
     "infra/iam_policies/lambda_orchestrator_policy.json"),
    ("ba-lambda-csat-inference-role", LAMBDA_TRUST_POLICY,
     "infra/iam_policies/lambda_csat_inference_policy.json"),
    ("ba-lambda-bedrock-role", LAMBDA_TRUST_POLICY,
     "infra/iam_policies/lambda_bedrock_policy.json"),
    ("ba-sagemaker-autopilot-role", SAGEMAKER_TRUST_POLICY,
     "infra/iam_policies/sagemaker_autopilot_policy.json"),
]


def main(bucket: str):
    iam = boto3.client("iam")

    for role_name, trust_policy, policy_file in ROLES:
        try:
            iam.create_role(
                RoleName=role_name,
                AssumeRolePolicyDocument=json.dumps(trust_policy),
                Description="Least-privilege role for BA feedback platform",
            )
            print(f"Created role: {role_name}")
            time.sleep(5)  # IAM propagation delay
        except iam.exceptions.EntityAlreadyExistsException:
            print(f"Role {role_name} already exists — continuing.")

        with open(policy_file) as f:
            policy_doc = f.read().replace("BUCKET_NAME", bucket)

        iam.put_role_policy(
            RoleName=role_name,
            PolicyName=f"{role_name}-inline-policy",
            PolicyDocument=policy_doc,
        )
        # AWS-managed basic execution role for CloudWatch Logs, belt-and-suspenders
        try:
            iam.attach_role_policy(
                RoleName=role_name,
                PolicyArn="arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole",
            )
        except Exception:
            pass  # not fatal if it's the SageMaker role, which doesn't need this

        print(f"Attached policy to {role_name}")

    print("\nDone. Role ARNs (save these for deploy_lambda.sh):")
    for role_name, _, _ in ROLES:
        role = iam.get_role(RoleName=role_name)
        print(f"  {role_name}: {role['Role']['Arn']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bucket", required=True)
    args = parser.parse_args()
    main(args.bucket)

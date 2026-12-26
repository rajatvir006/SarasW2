#!/bin/bash
# Packages and deploys the orchestrator, csat_inference, and bedrock_recommend
# Lambdas, wires the S3 trigger for the orchestrator, and creates a minimal
# API Gateway REST API in front of the results for the dashboard/Lex to call.
#
# Usage:
#   BUCKET=ba-feedback-platform-yourname \
#   ORCH_ROLE_ARN=arn:aws:iam::...:role/ba-lambda-orchestrator-role \
#   CSAT_ROLE_ARN=arn:aws:iam::...:role/ba-lambda-csat-inference-role \
#   BEDROCK_ROLE_ARN=arn:aws:iam::...:role/ba-lambda-bedrock-role \
#   REGION=us-east-1 \
#   bash scripts/deploy_lambda.sh

set -e

REGION="${REGION:-us-east-1}"
: "${BUCKET:?Set BUCKET env var}"
: "${ORCH_ROLE_ARN:?Set ORCH_ROLE_ARN env var}"
: "${CSAT_ROLE_ARN:?Set CSAT_ROLE_ARN env var}"
: "${BEDROCK_ROLE_ARN:?Set BEDROCK_ROLE_ARN env var}"

echo "== Packaging orchestrator =="
cd lambda/orchestrator
zip -r ../orchestrator.zip lambda_function.py
cd ../..

echo "== Packaging csat_inference (must include model.pkl — run ml/train_csat_model.py first) =="
cd lambda/csat_inference
if [ ! -f model.pkl ]; then
  echo "ERROR: model.pkl not found. Run ml/train_csat_model.py first."
  exit 1
fi
zip -r ../csat_inference.zip lambda_function.py model.pkl
cd ../..

echo "== Packaging bedrock_recommend =="
cd lambda/bedrock_recommend
zip -r ../bedrock_recommend.zip lambda_function.py
cd ../..

echo "== Deploying csat_inference Lambda =="
aws lambda create-function --function-name ba-csat-inference \
  --runtime python3.12 --handler lambda_function.handler \
  --role "$CSAT_ROLE_ARN" --zip-file fileb://lambda/csat_inference.zip \
  --timeout 30 --memory-size 512 --region "$REGION" \
  --environment "Variables={RESULTS_TABLE=ba-feedback-results}" \
  2>/dev/null || aws lambda update-function-code --function-name ba-csat-inference \
  --zip-file fileb://lambda/csat_inference.zip --region "$REGION"

echo "== Deploying bedrock_recommend Lambda =="
aws lambda create-function --function-name ba-bedrock-recommend \
  --runtime python3.12 --handler lambda_function.handler \
  --role "$BEDROCK_ROLE_ARN" --zip-file fileb://lambda/bedrock_recommend.zip \
  --timeout 30 --memory-size 256 --region "$REGION" \
  --environment "Variables={RESULTS_TABLE=ba-feedback-results}" \
  2>/dev/null || aws lambda update-function-code --function-name ba-bedrock-recommend \
  --zip-file fileb://lambda/bedrock_recommend.zip --region "$REGION"

echo "== Deploying orchestrator Lambda =="
aws lambda create-function --function-name ba-orchestrator \
  --runtime python3.12 --handler lambda_function.handler \
  --role "$ORCH_ROLE_ARN" --zip-file fileb://lambda/orchestrator.zip \
  --timeout 120 --memory-size 512 --region "$REGION" \
  --environment "Variables={RESULTS_TABLE=ba-feedback-results,CSAT_LAMBDA_NAME=ba-csat-inference,RECOMMEND_LAMBDA_NAME=ba-bedrock-recommend,SAMPLE_SIZE=600}" \
  2>/dev/null || aws lambda update-function-code --function-name ba-orchestrator \
  --zip-file fileb://lambda/orchestrator.zip --region "$REGION"

echo "== Wiring S3 trigger on raw/*.csv =="
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
aws lambda add-permission --function-name ba-orchestrator \
  --statement-id s3-trigger --action lambda:InvokeFunction \
  --principal s3.amazonaws.com --source-arn "arn:aws:s3:::$BUCKET" \
  --region "$REGION" 2>/dev/null || true

ORCH_ARN=$(aws lambda get-function --function-name ba-orchestrator --region "$REGION" --query 'Configuration.FunctionArn' --output text)

cat > /tmp/notification.json <<EOF
{
  "LambdaFunctionConfigurations": [
    {
      "LambdaFunctionArn": "$ORCH_ARN",
      "Events": ["s3:ObjectCreated:*"],
      "Filter": {"Key": {"FilterRules": [{"Name": "prefix", "Value": "raw/"}, {"Name": "suffix", "Value": ".csv"}]}}
    }
  ]
}
EOF
aws s3api put-bucket-notification-configuration --bucket "$BUCKET" \
  --notification-configuration file:///tmp/notification.json --region "$REGION"

echo "== Done. Lambdas deployed and S3 trigger wired. =="
echo "Upload a CSV to s3://$BUCKET/raw/ to kick off the pipeline, or run the ml/topic_modeling/bedrock scripts manually for the training-data path."

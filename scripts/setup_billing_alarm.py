"""
Run this FIRST, before touching anything else.

Creates CloudWatch billing alarms at $10 / $30 / $60 / $80 that email you
the moment estimated AWS charges cross each threshold. This is your safety
net against a forgotten SageMaker endpoint or runaway Bedrock loop.

Requires: billing alerts enabled once, manually, in the console:
  Billing console -> Billing preferences -> check "Receive Billing Alerts"
  (This can only be done in the console, not via API - takes 10 seconds.)

Usage:
    python scripts/setup_billing_alarm.py --email you@example.com
"""
import argparse
import boto3

THRESHOLDS = [10, 30, 60, 80]
REGION_FOR_BILLING_METRICS = "us-east-1"  # billing metrics only exist here


def main(email: str):
    sns = boto3.client("sns", region_name=REGION_FOR_BILLING_METRICS)
    cw = boto3.client("cloudwatch", region_name=REGION_FOR_BILLING_METRICS)

    topic = sns.create_topic(Name="ba-platform-billing-alerts")
    topic_arn = topic["TopicArn"]

    subs = sns.list_subscriptions_by_topic(TopicArn=topic_arn)["Subscriptions"]
    if not any(s["Endpoint"] == email for s in subs):
        sns.subscribe(TopicArn=topic_arn, Protocol="email", Endpoint=email)
        print(f"Confirmation email sent to {email} — you MUST click the link "
              f"in that email or alarms won't fire.")

    for threshold in THRESHOLDS:
        alarm_name = f"ba-platform-billing-{threshold}usd"
        cw.put_metric_alarm(
            AlarmName=alarm_name,
            ComparisonOperator="GreaterThanOrEqualToThreshold",
            EvaluationPeriods=1,
            MetricName="EstimatedCharges",
            Namespace="AWS/Billing",
            Period=21600,  # 6 hours
            Statistic="Maximum",
            Threshold=float(threshold),
            ActionsEnabled=True,
            AlarmActions=[topic_arn],
            AlarmDescription=f"Alert when estimated AWS charges reach ${threshold}",
            Dimensions=[{"Name": "Currency", "Value": "USD"}],
        )
        print(f"Created alarm: {alarm_name}")

    print("\nDone. Check your email and confirm the SNS subscription now.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--email", required=True, help="Email to receive billing alerts")
    args = parser.parse_args()
    main(args.email)

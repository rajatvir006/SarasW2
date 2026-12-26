# British Airways — Customer Feedback Intelligence Platform

**AI-Driven Predictive Customer Satisfaction and Personalized Experience Recommendations**  
Built for the **SARAS AI Program** by **Rajatvir Pandhi** (`2410998570`).

An end-to-end NLP, machine learning, topic modeling, and analytics platform for analyzing British Airways passenger reviews (`1,300` reviews in `data/reviews.csv`). The repository includes both:

1. **A runnable Python pipeline & interactive Streamlit dashboard** (`local_pipeline.py` + `dashboard/streamlit_app.py`).
2. **A cost-safe AWS serverless cloud architecture** (S3, Lambda, Comprehend, SageMaker Autopilot + Batch Transform, Bedrock Claude 3 Haiku, DynamoDB, IAM, CloudWatch billing alarms, and Amazon Lex).

---

## Quick Start (Run Locally)

```bash
pip install -r requirements.txt
python local_pipeline.py
python -m streamlit run dashboard/streamlit_app.py
```

Open **http://localhost:8501** in your browser.

---

## Key Features & Results

On the **1,300 British Airways customer reviews** (`data/reviews.csv`, runtime ~21s):

- **Sentiment Analysis:** `744` Negative (`57.2%`), `406` Positive (`31.2%`), `114` Mixed (`8.8%`), `36` Neutral (`2.8%`).
- **CSAT Prediction Model (80/20 split, TF-IDF 3,000 features):**

  | Model | RMSE | MAE | R² | Selected |
  | :--- | :---: | :---: | :---: | :---: |
  | `Ridge` | 0.800 | 0.574 | 0.806 | — |
  | `GradientBoostingRegressor` | 0.466 | 0.075 | 0.934 | — |
  | **`RandomForestRegressor`** | **0.363** | **0.060** | **0.960** | **Yes** |

  *Average predicted CSAT across dataset: **2.48 / 5.00** (saved to `lambda/csat_inference/model.pkl`).*

  > **Dataset note:** `data/reviews.csv` contains only `title` and `reviews` columns (no star rating, route, or cabin class). CSAT labels are therefore sentiment-derived proxies (`POSITIVE → 5`, `MIXED/NEUTRAL → 3`, `NEGATIVE → 1`).

- **LDA Topic Modeling (`gensim`, 858 negative/mixed reviews):**
  - `refund / cancelled / customer` — 193 reviews
  - `service / customer / london` — 185 reviews
  - `seat / seats / service` — 184 reviews
  - `check / airport / london` — 146 reviews
  - `class / business / seat` — 118 reviews
  - `seat / service / class` — 32 reviews
- **Actionable Service-Recovery Recommendations:** Generated for all **858** negative and mixed reviews.
- **Interactive Dashboard (`dashboard/streamlit_app.py`):** KPI cards, sentiment pie chart, recurring complaint topics bar chart, predicted CSAT histogram, **Live CSAT Predictor**, expandable recommendation cards, and review browser.

---

## Dashboard Screenshots

| KPIs & Sentiment Distribution | Topics & CSAT Distribution |
| :---: | :---: |
| ![KPIs and Sentiment](screenshots/01_kpi_and_sentiment.png) | ![Topics and CSAT](screenshots/02_topics_and_csat.png) |

| Live CSAT Predictor | Service Recovery Recommendations & Table |
| :---: | :---: |
| ![Live CSAT Predictor](screenshots/03_live_csat_predictor.png) | ![Recommendations and Table](screenshots/04_recommendations_and_table.png) |

---

## AWS Serverless Cloud Architecture

This repository also includes scripts for a cost-safe AWS deployment (avoiding persistent hourly SageMaker endpoints by using **SageMaker Autopilot + Batch Transform** and packaging `model.pkl` inside AWS Lambda):

1. `python scripts/setup_billing_alarm.py --email you@example.com` — CloudWatch billing alarms ($10 / $30 / $60 / $80)
2. `python scripts/setup_s3.py --bucket <bucket> --region us-east-1` — S3 data lake bucket
3. `python scripts/setup_dynamodb.py --table ba-feedback-results --region us-east-1` — on-demand DynamoDB table
4. `python scripts/setup_iam_roles.py --bucket <bucket>` — least-privilege IAM roles
5. `python ml/prepare_training_data.py --input data/reviews.csv --output data/training_data.csv --bucket <bucket>` — AWS Comprehend feature prep
6. `python ml/train_csat_model.py --bucket <bucket> --role-arn <sagemaker-role-arn>` — capped SageMaker Autopilot + Batch Transform + local `model.pkl`
7. `bash scripts/deploy_lambda.sh` — deploys `orchestrator`, `csat_inference`, and `bedrock_recommend` Lambdas + S3 trigger *(note: does not create API Gateway)*
8. `python topic_modeling/topic_model.py --table ba-feedback-results` — LDA topics written to DynamoDB
9. `python bedrock/recommend.py --table ba-feedback-results` — Claude 3 Haiku recommendations via Amazon Bedrock
10. Import `lex/lex_bot_config.json` in AWS Lex (optional)
11. `python scripts/cleanup.py` — verifies and deletes billable resources when finished

---

## Repository Structure

```text
local_pipeline.py          End-to-end Python NLP, ML selection, LDA, and recommendations
dashboard/                 Streamlit + Plotly dashboard (DynamoDB or data/results.csv)
data/                      Raw dataset (reviews.csv) and generated CSVs
screenshots/               Dashboard screenshots
ml/                        AWS Comprehend feature prep + SageMaker Autopilot scripts
topic_modeling/            gensim LDA topic extraction (DynamoDB)
bedrock/                   Batch Amazon Bedrock recommendation script
lambda/                    Serverless functions (orchestrator, csat_inference, bedrock_recommend)
infra/iam_policies/        Least-privilege IAM JSON policies
scripts/                   One-time AWS setup, deployment, and cleanup scripts
lex/                       Amazon Lex bot config & fulfillment Lambda
requirements.txt           Python dependencies
```

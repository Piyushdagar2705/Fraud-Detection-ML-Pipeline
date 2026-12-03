# Fraud Detection ML Pipeline

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![AWS](https://img.shields.io/badge/AWS-232F3E?logo=amazonaws&logoColor=white)
![Status](https://img.shields.io/badge/status-in%20progress-orange)

An end-to-end machine learning pipeline for detecting fraudulent credit card transactions. It covers feature engineering, stratified data splitting, gradient boosting, model comparison with fraud-appropriate metrics, SHAP explanations, experiment tracking with MLflow, and a FastAPI prediction service packaged with Docker and deployed on AWS.

> **Status:** in progress. Core training, evaluation and serving are working; see the [Roadmap](#roadmap) for what is still being built.

---

## Table of Contents

- [Overview](#overview)
- [What I Built on Top of the Base Project](#what-i-built-on-top-of-the-base-project)
- [Tech Stack](#tech-stack)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Model Comparison](#model-comparison)
- [Explainability with SHAP](#explainability-with-shap)
- [Experiment Tracking with MLflow](#experiment-tracking-with-mlflow)
- [Prediction API](#prediction-api)
- [Docker](#docker)
- [Deployment on AWS](#deployment-on-aws)
- [Drift Monitoring](#drift-monitoring)
- [Testing](#testing)
- [Roadmap](#roadmap)
- [Acknowledgements](#acknowledgements)
- [Author](#author)

---

## Overview

Credit card fraud is a heavily imbalanced classification problem: fraudulent transactions make up well under 1% of all records. That changes how a model has to be built and judged.

This project tackles that in four steps:

1. **Feature engineering and stratified splitting** so the fraud rate is preserved across train and test sets.
2. **Gradient boosting models** (including XGBoost) trained against a Scikit-learn baseline.
3. **Honest evaluation** on a held-out test set using precision, recall and F1 rather than accuracy.
4. **Serving** the best model through a FastAPI endpoint, containerised with Docker and deployed on AWS.

### Why not accuracy?

With roughly 0.17% fraud, a model that labels every transaction as legitimate scores about 99.8% accuracy while catching zero fraud. Accuracy hides exactly the failure that matters, so every model here is compared on:

| Metric | Why it matters for fraud |
|---|---|
| **Precision** | Of the transactions flagged as fraud, how many really were. Low precision means annoyed customers and wasted review effort. |
| **Recall** | Of all real fraud, how much was caught. Low recall means money lost. |
| **F1 score** | Single number balancing precision and recall. |

---

## What I Built on Top of the Base Project

This repository extends the open-source [`h01t/tabular-ml`](https://github.com/h01t/tabular-ml) project, which provides the credit card fraud detection foundation: feature engineering, gradient boosting, FastAPI serving, MLflow tracking, drift monitoring and stratified splits.

**Inherited from the base project**

- Feature engineering pipeline
- Gradient boosting training code
- Stratified train/test splitting
- FastAPI inference service
- MLflow experiment tracking
- Drift monitoring

**My contributions**

- **Model comparison on a held-out test set** using precision, recall and F1 instead of accuracy.
- **SHAP explanations** so individual fraud predictions and overall feature importance can be inspected.
- **Docker packaging and AWS deployment** of the FastAPI prediction endpoint serving the best model.
- Reorganised documentation, run instructions and results reporting.

---

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| Modelling | Scikit-learn, XGBoost |
| Explainability | SHAP |
| Experiment tracking | MLflow |
| Serving | FastAPI, Uvicorn |
| Packaging | Docker |
| Cloud | AWS |

---

## Architecture

```mermaid
flowchart LR
    A[Kaggle credit card dataset] --> B[Data loading and stratified split]
    B --> C[Feature engineering]
    C --> D[Train models]
    D --> E[Evaluate on held-out test set<br/>precision / recall / F1]
    E --> F[Select best model]
    D --> G[MLflow tracking]
    E --> G
    F --> H[SHAP explanations]
    F --> I[FastAPI prediction endpoint]
    I --> J[Docker image]
    J --> K[AWS deployment]
```

---

## Dataset

The project uses the public **Credit Card Fraud Detection** dataset from Kaggle:
<https://www.kaggle.com/mlg-ulb/creditcardfraud>

- 284,807 transactions made by European cardholders over two days
- 492 fraudulent transactions (about 0.172% of the data)
- Features `V1` to `V28` are anonymised PCA components; `Time` and `Amount` are the only untransformed features; `Class` is the label (1 = fraud)

The dataset is not committed to this repository. Download `creditcard.csv` from Kaggle and place it in the data directory described below.

---

## Project Structure

<!-- VERIFY: adjust folder and file names below to match your actual repository tree. -->

```text
.
├── src/
│   └── tabular_ml/
│       ├── api/            # FastAPI application and request/response schemas
│       ├── data/           # Data loading and stratified splitting
│       ├── features/       # Feature engineering pipeline
│       ├── models/         # Training, tuning and evaluation
│       └── monitoring/     # Drift monitoring
├── scripts/                # Helper scripts (e.g. monitoring demo)
├── tests/                  # Unit and integration tests
├── artifacts/              # Trained models, plots and result summaries (generated)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.10 or newer
- Docker (optional, for containerised runs)
- The Kaggle `creditcard.csv` file

### 1. Clone the repository

```bash
git clone https://github.com/Piyushdagar2705/Fraud-Detection-ML-Pipeline.git
cd Fraud-Detection-ML-Pipeline
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **macOS note:** XGBoost may need OpenMP. If you see a `libomp` error, run `brew install libomp`.

### 3. Add the dataset

Place `creditcard.csv` in the data directory expected by the loader (for example `data/raw/creditcard.csv`).

<!-- VERIFY: confirm the exact data path your code reads from. -->

### 4. Train the models

```bash
python -m tabular_ml.models.train_all
```

Trained models, plots and result summaries are written to `artifacts/`.

<!-- VERIFY: confirm this is still the training entry point in your repo. -->

### 5. Start the prediction API

```bash
uvicorn tabular_ml.api.app:app --reload --port 8000
```

Interactive docs are available at <http://localhost:8000/docs>.

---

## Model Comparison

All models are trained on the same stratified training split and evaluated once on the same held-out test set. Experiments are logged to MLflow so every run is reproducible and comparable.

<!-- VERIFY: replace every "–" below with the real numbers from your test-set run. Do not leave blanks in the published version. -->

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Baseline (Scikit-learn) | – | – | – |
| Gradient Boosting | – | – | – |
| XGBoost | – | – | – |

**Selected model:** `<model name>`, chosen on F1 and recall because missed fraud is costlier than an extra manual review.

How the comparison is set up:

- **Stratified split** keeps the fraud ratio the same in train and test data.
- **Held-out test set** is never used for training or tuning, so reported metrics reflect unseen data.
- **Threshold-aware metrics** (precision, recall, F1) are reported instead of accuracy.

---

## Explainability with SHAP

Fraud decisions need to be explainable to analysts and auditors. SHAP assigns each feature a contribution to every prediction, which gives two views:

- **Global:** which features drive the model overall (summary plot).
- **Local:** why one specific transaction was flagged (per-prediction explanation).

```bash
# Generate SHAP plots for the selected model
python -m tabular_ml.explain.shap_report
```

<!-- VERIFY: replace the command above with your actual SHAP script/module path, and add the saved plots below. -->

SHAP outputs are saved under `artifacts/`. Add the generated plots here:

```markdown
![SHAP summary plot](artifacts/shap_summary.png)
```

---

## Experiment Tracking with MLflow

Parameters, metrics and model artifacts for each run are tracked in MLflow.

```bash
mlflow ui
```

Then open <http://localhost:5000> to compare runs, inspect precision/recall/F1 across models, and find the run behind the selected model.

---

## Prediction API

The best model is served through FastAPI.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service health check |
| `POST` | `/predict` | Score a single transaction |
| `POST` | `/predict/batch` | Score multiple transactions |

**Health check**

```bash
curl http://localhost:8000/health
```

**Single prediction**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
        "Time": 0,
        "V1": -1.36,
        "V2": -0.07,
        "...": "all remaining V3-V28 features",
        "Amount": 149.62
      }'
```

> The payload above is abbreviated. Open `/docs` for the exact request schema, then send all required fields.

<!-- VERIFY: confirm the request schema and response format, then paste a real example response here. -->

---

## Docker

Build and run the prediction service in a container:

```bash
docker build -t fraud-detection-api .
docker run -p 8000:8000 fraud-detection-api
```

Check it is up:

```bash
curl http://localhost:8000/health
```

Or start everything defined in Compose (API and MLflow):

```bash
docker compose up --build
```

---

## Deployment on AWS

The Docker image for the FastAPI service is deployed on AWS so the model is reachable over HTTP.

<!-- VERIFY: this describes an EC2-based flow. If you deployed with ECS, App Runner, or Elastic Beanstalk, rewrite this section to match. -->

**Deployment outline (EC2 + Docker)**

1. Build the image locally and push it to a registry (Amazon ECR or Docker Hub).
2. Launch an EC2 instance and install Docker.
3. Pull the image on the instance and run it:
   ```bash
   docker run -d -p 8000:8000 --restart unless-stopped <registry>/fraud-detection-api:latest
   ```
4. In the instance's security group, allow inbound traffic on the API port (8000) only from the sources that need it.
5. Verify the deployment:
   ```bash
   curl http://<ec2-public-ip>:8000/health
   ```

**Security notes**

- Do not expose the MLflow UI publicly.
- Keep AWS credentials and any secrets out of the repository and out of the Docker image; use environment variables or IAM roles.
- Restrict access to the prediction endpoint and consider adding authentication before real use.

---

## Drift Monitoring

Fraud patterns change over time, so a model that performs well today can degrade silently. The base project includes drift monitoring that compares incoming data against the training distribution.

```bash
python scripts/monitoring_demo.py
```

<!-- VERIFY: keep only if this script exists and works in your repo. -->

---

## Testing

```bash
pytest
```

<!-- VERIFY: remove this section if you have no tests, or note which parts are covered. -->

---

## Roadmap

- [x] Feature engineering and stratified train/test split
- [x] Gradient boosting models
- [x] Model comparison on a held-out test set (precision, recall, F1)
- [x] Experiment tracking with MLflow
- [x] SHAP explanations
- [x] FastAPI prediction endpoint packaged with Docker
- [x] AWS deployment
- [ ] Decision-threshold tuning based on fraud cost vs. review cost
- [ ] Automated retraining when drift is detected
- [ ] CI pipeline for tests and image builds
- [ ] Integrate the prediction endpoint with the AegisTX fraud engine

---

## Acknowledgements

This project builds on the open-source [`h01t/tabular-ml`](https://github.com/h01t/tabular-ml) repository by its original author. Credit for the base pipeline (feature engineering, gradient boosting, FastAPI serving, MLflow tracking, drift monitoring and stratified splits) belongs to them. Please refer to that repository for its license terms, and keep any required license notices in this one.

The dataset is the [Credit Card Fraud Detection dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud) from the Machine Learning Group at Université Libre de Bruxelles, hosted on Kaggle.

This is a portfolio and learning project and is not a production banking system.

---

## Author

**Piyush Dagar**

- GitHub: [@Piyushdagar2705](https://github.com/Piyushdagar2705)
- LinkedIn: `<your LinkedIn URL>`
- Email: `<your email>`

If you find this project useful, a star on the repository is appreciated.

# End-to-End MLOps Pipeline on Vertex AI

This repository demonstrates a production-grade MLOps workflow for a Churn Prediction model using Google Cloud Vertex AI. It implements the full lifecycle: Data Ingestion → Training → Evaluation → Deployment → Monitoring.

## 🏗 Architecture

**Data Flow:**
1.  **Ingest:** Data is sourced from GCS (CSV) or BigQuery.
2.  **Pipeline (KFP):** Orchestrated by Vertex Pipelines.
    * **Train:** Custom Docker container (Scikit-Learn).
    * **Evaluate:** Custom component checks AUC > Threshold.
    * **Condition:** If passed, proceed to deploy.
3.  **Registry:** Model is versioned in Vertex AI Model Registry.
4.  **Serving:** Deployed to Vertex AI Endpoint (Online Prediction).
5.  **Monitoring:** Drifts in `CreditScore` or `Age` trigger email alerts.

**Tech Stack:**
* **Infrastructure:** Terraform / PowerShell Setup
* **Orchestration:** Kubeflow Pipelines (KFP v2)
* **Compute:** Vertex AI Training (Custom Jobs)
* **CI/CD:** GitHub Actions + Cloud Build
* **Language:** Python 3.10 + `uv` for dependency management

## 🚀 Quick Start

### 1. Prerequisites
* Google Cloud Project with Billing enabled.
* Python 3.10+ & `uv` installed.
* `gcloud` CLI installed and authenticated.

### 2. Infrastructure Setup
Run the bootstrap script to create GCS buckets, Artifact Registry, and Service Accounts.

```powershell
.\infrastructure\setup_resources.ps1 -ProjectId "your-project-id" -BucketName "your-unique-bucket"

```

### 3. Build & Deploy

**Option A: Automated (CI/CD)**
Push to the `main` branch. GitHub Actions will:

1. Build the Docker image.
2. Compile the Pipeline.
3. Trigger the run on Vertex AI.

**Option B: Manual Trigger**

```bash
# 1. Compile
uv run python -m vertex_churn_pipeline.pipelines.compile

# 2. Submit
uv run python run_pipeline.py

```

## 📘 Operational Guide

### How to add a new feature?

1. Update `src/vertex_churn_pipeline/training/model.py` to include the new column in `preprocessor`.
2. Add the column to the monitoring config in `src/vertex_churn_pipeline/utils/monitoring.py`.

### How to handle a Drift Alert?

If you receive an email regarding **Prediction Drift**:

1. Check the "Model Monitoring" tab in Vertex AI.
2. Compare the distribution of the flagged feature (e.g., `Age`) between Training and Serving.
3. **Action:** If the drift is real (market change), trigger a **Retraining** run with recent data.

### How to promote a Challenger model?

The pipeline automatically deploys successful models. To route traffic:

1. Go to **Vertex AI -> Endpoints**.
2. Select the endpoint.
3. Click **Split Traffic**.
4. Assign 10% to the new model (Canary) and monitor logs.
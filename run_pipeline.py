from google.cloud import aiplatform
from vertex_churn_pipeline.utils.config import config

def run_manual():
    aiplatform.init(
        project=config.PROJECT_ID,
        location=config.REGION,
        staging_bucket=config.PIPELINE_ROOT
    )

    job = aiplatform.PipelineJob(
        display_name="churn-pipeline-manual",
        template_path="churn_pipeline.json", # Created by compile.py
        parameter_values={
            "dataset_uri": f"gs://{config.BUCKET_NAME}/data/churn.csv",
            "model_eval_thresholds": '{"roc_auc": 0.6, "accuracy": 0.7}'
        },
        enable_caching=True
    )

    job.submit(service_account=config.SERVICE_ACCOUNT)
    print(f"Pipeline submitted. View here: {job._dashboard_uri()}")

if __name__ == "__main__":
    run_manual()
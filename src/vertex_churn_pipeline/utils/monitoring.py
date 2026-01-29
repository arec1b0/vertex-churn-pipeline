import logging
from google.cloud import aiplatform
from google.cloud.aiplatform import model_monitoring

from vertex_churn_pipeline.utils.config import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def enable_monitoring(
    endpoint_name: str,
    training_dataset_uri: str,
    target_column: str = "Exited",
    email: str = "your-email@example.com"
):
    """
    Enables Vertex AI Model Monitoring for an existing endpoint.
    Checks for Training-Serving skew and Prediction Drift.
    """
    logger.info(f"Enabling monitoring for endpoint: {endpoint_name}")
    
    # Initialize Vertex AI SDK
    aiplatform.init(project=config.PROJECT_ID, location=config.REGION)
    
    # Get the Endpoint
    endpoints = aiplatform.Endpoint.list(filter=f'display_name="{endpoint_name}"')
    if not endpoints:
        raise ValueError(f"Endpoint {endpoint_name} not found.")
    endpoint = endpoints[0]
    
    # 1. Skew Detection Config (Compare vs Training Data)
    # We define the threshold for drift (e.g., Jensen-Shannon divergence > 0.05)
    skew_config = model_monitoring.SkewDetectionConfig(
        data_source=training_dataset_uri,
        target_field=target_column,
        skew_thresholds={"CreditScore": 0.05, "Age": 0.05, "Geography": 0.05}
    )

    # 2. Drift Detection Config (Compare vs Recent History)
    drift_config = model_monitoring.DriftDetectionConfig(
        drift_thresholds={"CreditScore": 0.05, "Age": 0.05}
    )

    # 3. Objective Config
    objective_config = model_monitoring.ObjectiveConfig(
        skew_detection_config=skew_config,
        drift_detection_config=drift_config,
        explanation_config=None 
    )

    # 4. Create the Monitoring Job
    # This runs a continuous job that samples requests
    monitoring_job = aiplatform.ModelDeploymentMonitoringJob.create(
        display_name=f"{endpoint_name}-monitoring",
        logging_sampling_strategy=model_monitoring.RandomSampleConfig(sample_rate=0.5), # Sample 50% of traffic
        schedule_config=model_monitoring.ScheduleConfig(monitor_interval=24), # Run every 24 hours
        alert_config=model_monitoring.EmailAlertConfig(user_emails=[email]),
        objective_configs=objective_config,
        project=config.PROJECT_ID,
        location=config.REGION,
        endpoint=endpoint
    )
    
    logger.info(f"Monitoring Job Created: {monitoring_job.resource_name}")

if __name__ == "__main__":
    # Example usage
    # You would typically run this after the pipeline succeeds
    enable_monitoring(
        endpoint_name="churn-prediction-pipeline-endpoint", # Matches pipeline output
        training_dataset_uri=f"gs://{config.BUCKET_NAME}/data/churn.csv"
    )
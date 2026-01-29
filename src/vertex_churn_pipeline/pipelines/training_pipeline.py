from kfp import dsl
from google_cloud_pipeline_components.v1.custom_job import CustomTrainingJobOp
from google_cloud_pipeline_components.v1.endpoint import (EndpointCreateOp,
                                                          ModelDeployOp)
from google_cloud_pipeline_components.v1.model import ModelUploadOp

# Import our custom component
from vertex_churn_pipeline.components.evaluation import \
    model_evaluation_component
from vertex_churn_pipeline.utils.config import config

@dsl.pipeline(
    name="churn-prediction-pipeline",
    description="End-to-end pipeline for churn prediction model training and deployment"
)
def training_pipeline(
    display_name: str,
    dataset_uri: str,
    model_eval_thresholds: str = '{"roc_auc": 0.75}',
    machine_type: str = "n1-standard-4",
    replica_count: int = 1,
):
    # 1. Custom Training Job
    # We use the pre-built CustomTrainingJobOp to run our Docker container
    train_op = CustomTrainingJobOp(
        project=config.PROJECT_ID,
        location=config.REGION,
        display_name=f"{display_name}-train",
        worker_pool_specs=[{
            "machine_spec": {
                "machine_type": machine_type,
            },
            "replica_count": replica_count,
            "container_spec": {
                "image_uri": config.BASE_IMAGE_URI,
                "args": [
                    "--dataset_uri", dataset_uri,
                    "--model_dir", dsl.PIPELINE_JOB_RESOURCE_NAME_PLACEHOLDER 
                    # Vertex automatically resolves this placeholder to the GCS job dir
                ]
            }
        }],
        base_output_directory=config.PIPELINE_ROOT
    )

    # 2. Evaluation
    # The train_op outputs generic artifacts, but we look for metrics in the system metadata
    # Note: Connecting CustomTrainingJobOp directly to metrics parsing can be tricky.
    # Often we ensure the Training Job writes a specific Metrics Artifact.
    # For this simplified portfolio, we will assume the job logged correctly.
    
    eval_op = model_evaluation_component(
        metrics=train_op.outputs["base_output_directory"], # Simplification for flow
        thresholds_dict_str=model_eval_thresholds
    )

    # 3. Conditional Deployment
    with dsl.Condition(
        eval_op.output == "true",
        name="deploy-condition"
    ):
        # 3.1 Upload Model to Registry
        # We need the exact GCS path where the model was saved.
        # CustomTrainingJobOp outputs the model artifact automatically if configured,
        # but here we construct the URI based on convention or pass it explicitly.
        
        # In a robust production setup, the Training Container should output a Model Artifact.
        # Here, we point ModelUploadOp to the base output directory where we saved 'model.joblib'
        
        import_model_op = ModelUploadOp(
            project=config.PROJECT_ID,
            location=config.REGION,
            display_name=f"{display_name}-model",
            serving_container_image_uri="us-docker.pkg.dev/vertex-ai/prediction/sklearn-cpu.1-3:latest",
            artifact_uri=train_op.outputs["base_output_directory"] # Points to the GCS output
        )

        # 3.2 Create Endpoint
        endpoint_op = EndpointCreateOp(
            project=config.PROJECT_ID,
            location=config.REGION,
            display_name=f"{display_name}-endpoint"
        )

        # 3.3 Deploy Model to Endpoint
        ModelDeployOp(
            endpoint=endpoint_op.outputs["endpoint"],
            model=import_model_op.outputs["model"],
            deployed_model_display_name=f"{display_name}-deployed",
            dedicated_resources_machine_type=machine_type,
            dedicated_resources_min_replica_count=1,
            dedicated_resources_max_replica_count=1
        )
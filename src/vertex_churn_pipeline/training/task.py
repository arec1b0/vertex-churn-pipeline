import argparse
import logging
import os
import sys
import joblib
import pandas as pd
from google.cloud import aiplatform
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from vertex_churn_pipeline.training.model import create_churn_pipeline

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def get_args():
    parser = argparse.ArgumentParser()
    
    # Hyperparameters
    parser.add_argument('--n_estimators', default=100, type=int)
    parser.add_argument('--max_depth', default=10, type=int)
    parser.add_argument('--min_samples_split', default=2, type=int)
    
    # Data Paths
    parser.add_argument('--dataset_uri', required=True, type=str, help="GCS URI to CSV")
    parser.add_argument('--model_dir', required=True, type=str, help="GCS URI to save model")
    
    return parser.parse_args()

def main():
    args = get_args()
    
    logger.info(f"Starting training with args: {args}")
    
    # 1. Load Data
    logger.info(f"Loading data from {args.dataset_uri}")
    try:
        df = pd.read_csv(args.dataset_uri)
    except Exception as e:
        logger.error(f"Failed to read data: {e}")
        sys.exit(1)
        
    # Assume target column is 'Exited' (standard for Churn datasets)
    target = 'Exited'
    if target not in df.columns:
        logger.error(f"Target column '{target}' not found in dataset")
        sys.exit(1)
        
    X = df.drop(columns=[target])
    y = df[target]
    
    # 2. Split Data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 3. Create & Train Pipeline
    hparams = {
        'n_estimators': args.n_estimators,
        'max_depth': args.max_depth,
        'min_samples_split': args.min_samples_split
    }
    
    pipeline = create_churn_pipeline(hparams)
    
    logger.info("Training pipeline...")
    pipeline.fit(X_train, y_train)
    
    # 4. Evaluate
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }
    
    logger.info(f"Metrics: {metrics}")
    
    # 5. Log to Vertex AI Experiments (if running in Vertex context)
    # Note: In a pipeline, metrics are often extracted via output artifacts, 
    # but logging here is good for CustomJobs.
    try:
        aiplatform.log_metrics(metrics)
    except Exception:
        logger.warning("Could not log metrics to Vertex AI (running locally?)")

    # 6. Save Model to GCS
    # Vertex expects 'model.joblib', 'model.pkl', or 'saved_model.pb'
    model_filename = "model.joblib"
    local_path = model_filename
    
    joblib.dump(pipeline, local_path)
    
    # Upload to GCS
    # args.model_dir is passed by Vertex as a GCS path like gs://bucket/job-id/
    gcs_model_path = os.path.join(args.model_dir, model_filename)
    logger.info(f"Uploading model to {gcs_model_path}")
    
    # Using pandas/fsspec implicitly or gsutil logic is messy. 
    # Let's use simpler file copy if mounted, OR use GCS client.
    # For Vertex Custom Training, the easiest way is checking if model_dir starts with gs://
    
    if args.model_dir.startswith("gs://"):
        from google.cloud import storage
        storage_client = storage.Client()
        
        # Parse bucket and blob
        parts = args.model_dir.replace("gs://", "").split("/")
        bucket_name = parts[0]
        blob_prefix = "/".join(parts[1:])
        
        bucket = storage_client.bucket(bucket_name)
        blob_path = f"{blob_prefix}/{model_filename}" if blob_prefix else model_filename
        blob = bucket.blob(blob_path)
        blob.upload_from_filename(local_path)
    else:
        # Local test
        import shutil
        os.makedirs(args.model_dir, exist_ok=True)
        shutil.copy(local_path, os.path.join(args.model_dir, model_filename))

if __name__ == "__main__":
    main()
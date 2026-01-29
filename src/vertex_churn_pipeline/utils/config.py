import os
from dataclasses import dataclass

@dataclass
class Config:
    PROJECT_ID: str = os.getenv("GCP_PROJECT_ID", "your-project-id-here")
    REGION: str = os.getenv("GCP_REGION", "us-central1")
    BUCKET_NAME: str = os.getenv("GCS_BUCKET_NAME", "your-bucket-name")
    
    # Artifact Registry
    REPO_NAME: str = "vertex-churn-repo"
    IMAGE_NAME: str = "churn-training"
    IMAGE_TAG: str = "latest"
    
    @property
    def SERVICE_ACCOUNT(self) -> str:
        return f"vertex-pipeline-sa@{self.PROJECT_ID}.iam.gserviceaccount.com"
        
    @property
    def PIPELINE_ROOT(self) -> str:
        return f"gs://{self.BUCKET_NAME}/pipeline_root"
        
    @property
    def BASE_IMAGE_URI(self) -> str:
        return f"{self.REGION}-docker.pkg.dev/{self.PROJECT_ID}/{self.REPO_NAME}/{self.IMAGE_NAME}:{self.IMAGE_TAG}"

# Global instance
config = Config()
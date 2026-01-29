<#
.SYNOPSIS
    Bootstraps GCP resources for the Vertex AI Pipeline.
.DESCRIPTION
    1. Enables required APIs (Vertex AI, Storage, Artifact Registry, Cloud Build).
    2. Creates a GCS Bucket for pipeline artifacts.
    3. Creates an Artifact Registry Docker repository.
    4. Creates a Service Account for the pipeline runner.
    5. Binds IAM roles to the Service Account.
.PARAMETER ProjectId
    The Google Cloud Project ID.
.PARAMETER Region
    The region for resources (default: us-central1).
.PARAMETER BucketName
    The name of the GCS bucket (must be globally unique).
#>
param(
    [Parameter(Mandatory=$true)]
    [string]$ProjectId,

    [string]$Region = "us-central1",

    [Parameter(Mandatory=$true)]
    [string]$BucketName
)

$ErrorActionPreference = "Stop"

function Write-Green {
    param($Message)
    Write-Host $Message -ForegroundColor Green
}

function Write-Yellow {
    param($Message)
    Write-Host $Message -ForegroundColor Yellow
}

# 1. Configuration & API Enabling
Write-Yellow "Configuring project $ProjectId..."
gcloud config set project $ProjectId

Write-Yellow "Enabling required APIs..."
$apis = @(
    "aiplatform.googleapis.com",
    "artifactregistry.googleapis.com",
    "cloudbuild.googleapis.com",
    "storage-component.googleapis.com",
    "compute.googleapis.com",
    "containerregistry.googleapis.com"
)

foreach ($api in $apis) {
    Write-Host "Enabling $api..."
    gcloud services enable $api
}

# 2. GCS Bucket
Write-Yellow "Checking GCS Bucket: gs://$BucketName"
$bucketExists = gsutil ls -b gs://$BucketName 2>$null
if (-not $bucketExists) {
    Write-Host "Creating bucket..."
    gsutil mb -l $Region gs://$BucketName
} else {
    Write-Green "Bucket already exists."
}

# 3. Artifact Registry
$RepoName = "vertex-churn-repo"
Write-Yellow "Checking Artifact Registry: $RepoName"
$repoExists = gcloud artifacts repositories describe $RepoName --location=$Region 2>$null
if (-not $repoExists) {
    Write-Host "Creating Docker repository..."
    gcloud artifacts repositories create $RepoName `
        --repository-format=docker `
        --location=$Region `
        --description="Docker repository for Churn Prediction Pipeline"
} else {
    Write-Green "Repository already exists."
}

# 4. Service Account
$SaName = "vertex-pipeline-sa"
$SaEmail = "$SaName@$ProjectId.iam.gserviceaccount.com"
Write-Yellow "Checking Service Account: $SaEmail"
$saExists = gcloud iam service-accounts describe $SaEmail 2>$null

if (-not $saExists) {
    Write-Host "Creating Service Account..."
    gcloud iam service-accounts create $SaName `
        --display-name="Vertex Pipeline Service Account"
} else {
    Write-Green "Service Account already exists."
}

# 5. IAM Bindings
Write-Yellow "Granting IAM roles to $SaEmail..."
$roles = @(
    "roles/aiplatform.user",
    "roles/storage.objectAdmin",
    "roles/artifactregistry.writer",
    "roles/logging.logWriter"
)

foreach ($role in $roles) {
    Write-Host "Adding binding for $role..."
    gcloud projects add-iam-policy-binding $ProjectId `
        --member="serviceAccount:$SaEmail" `
        --role=$role > $null
}

Write-Green "Infrastructure setup complete!"
Write-Host "------------------------------------------------"
Write-Host "Project: $ProjectId"
Write-Host "Region: $Region"
Write-Host "Bucket: gs://$BucketName"
Write-Host "Registry: $Region-docker.pkg.dev/$ProjectId/$RepoName"
Write-Host "Service Account: $SaEmail"
Write-Host "------------------------------------------------"
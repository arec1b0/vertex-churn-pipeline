# Use an official Python runtime as a parent image
FROM python:3.10-slim

# Set the working directory
WORKDIR /app

# Copy the requirements definition
COPY pyproject.toml .

# Install dependencies
# We use standard pip here for the container to avoid installing uv inside the image
# This assumes the pyproject.toml is compatible with pip (standard PEP 621)
RUN pip install --no-cache-dir .

# Copy the rest of the application code
COPY src/ src/

# Verify structure (debugging step for logs)
RUN ls -R src/

# Set the entrypoint to the training task
# We use the module syntax (-m) to ensure imports work correctly
ENTRYPOINT ["python", "-m", "vertex_churn_pipeline.training.task"]
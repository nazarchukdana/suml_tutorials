# Python base image (same version as Person 1's environment)
FROM python:3.12-slim

# Working folder inside the image
WORKDIR /app

# Install the pinned packages
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the app code and the trained model
COPY app/ ./app/
COPY model.joblib .
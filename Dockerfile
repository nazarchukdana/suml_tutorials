# Python base image (same version as the CI workflow)
FROM python:3.11-slim

# Working folder inside the image
WORKDIR /app

# Install the pinned packages
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the app code (the trained model and its metadata live in app/)
COPY app/ ./app/

# Streamlit port
EXPOSE 8501

# Start the app when the container runs
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
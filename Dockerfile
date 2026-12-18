FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright

WORKDIR /app

# Install dependencies
COPY requirements.txt .

# Install CPU-only PyTorch
RUN pip install --no-cache-dir \
    torch==2.15.0+cpu \
    --index-url https://download.pytorch.org/whl/cpu

# Install remaining dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Install Chromium and its system dependencies
RUN playwright install --with-deps chromium

# Copy application code
COPY job_scout/ ./job_scout/
COPY datastores/ ./datastores/

# Persistent storage
RUN mkdir -p /data

ENTRYPOINT ["python", "-m", "job_scout"]

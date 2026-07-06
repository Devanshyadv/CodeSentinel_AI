FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Create data directories
RUN mkdir -p /data/faiss_index /data/repos

# Expose ports
EXPOSE 8000 8501

CMD ["uvicorn", "codesentinel.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

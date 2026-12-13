FROM python:3.11-slim

WORKDIR /app

# Install Python dependencies first for better layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend code, SQLite database, and local Qdrant database folder
COPY main.py .
COPY jobs.db .
COPY qdrant_db ./qdrant_db

# Cloud Run expects the container to listen on $PORT (default 8080)
EXPOSE 8080

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]

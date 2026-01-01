FROM python:3.9-slim

WORKDIR /app

# Install build dependencies and curl
RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements/base.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Download FastText model (lid.176.bin)
RUN curl -L -o lid.176.bin https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin

# Copy application files
COPY app/ ./app/

# Expose port
EXPOSE 8000

# Run with uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

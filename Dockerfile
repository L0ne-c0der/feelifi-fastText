FROM python:3.9-slim

WORKDIR /app

# Install build dependencies and curl
RUN apt-get update && apt-get install -y \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements/base.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Ensure the app directory exists before downloading the model
RUN mkdir -p app && curl -L -o app/lid.176.bin \
    https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin

COPY app/ ./app/

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]

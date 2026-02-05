FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Piper
RUN curl -L https://github.com/rhasspy/piper/releases/download/v1.2.0/piper_amd64.tar.gz | tar xz -C /opt

# Create models directory
RUN mkdir -p /models

# Download voice model (lessac medium - good quality, reasonable speed)
RUN curl -L -o /models/en_US-lessac-medium.onnx \
    https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx && \
    curl -L -o /models/en_US-lessac-medium.onnx.json \
    https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json

# Python dependencies
RUN pip install --no-cache-dir fastapi uvicorn pydantic

COPY app.py .

ENV PIPER_BIN=/opt/piper/piper
ENV PIPER_MODEL=/models/en_US-lessac-medium.onnx

EXPOSE 8001

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001"]

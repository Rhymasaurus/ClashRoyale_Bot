FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# System deps for adb + OpenCV
RUN apt-get update && apt-get install -y \
    adb \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Python deps
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Bot code
COPY src/ ./src

# Default ADB target for local LDPlayer test env
ENV ADB_TARGET=host.docker.internal:5555

CMD ["python", "-m", "src.main"]

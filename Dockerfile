FROM python:3.11-slim

WORKDIR /app

# Install system dependencies required for OpenCV, VTK, build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    ffmpeg \
    git \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 5050

WORKDIR /app/live_session
CMD ["python", "server.py", "--host", "0.0.0.0", "--port", "5050", "--no-browser"]

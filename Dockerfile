# Use an official Python runtime as a parent image
FROM python:3.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE 1
ENV PYTHONUNBUFFERED 1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libsndfile1 \
    git \
    && rm -rf /var/lib/apt/lists/*

# Set work directory
WORKDIR /app

# Install Python dependencies
COPY pyproject.toml .
COPY README.md .
COPY src/ ./src/

# Install the package and dependencies
RUN pip install --upgrade pip
RUN pip install -e .

# Create directories for models, input, and output
RUN mkdir -p models input output

# Set TORCH_HOME to use the local models directory
ENV TORCH_HOME=/app/models

# Command to run the application
ENTRYPOINT ["atypicway"]
CMD ["--help"]

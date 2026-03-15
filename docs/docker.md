# Docker Usage Guide

This project can be run using Docker to ensure a consistent environment with all necessary system dependencies (like FFmpeg).

## Build the Image

```bash
docker build -t atypicway .
```

## Run with Docker Compose

The easiest way to run extraction is via Docker Compose, which automatically mounts local directories for models, input, and output.

1.  Place your audio file in the `input/` folder.
2.  Run the command:

```bash
docker-compose run atypicway extract /app/input/your_file.wav -o /app/output/your_result
```

## Manual Run (without Compose)

```bash
docker run --rm \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/input:/app/input \
  -v $(pwd)/output:/app/output \
  atypicway extract /app/input/your_file.wav -o /app/output/your_result
```

## Advantages
- **Consistency:** No need to worry about local FFmpeg or Python version issues.
- **Portability:** The models are downloaded into the `models/` folder within the project directory via volume mounting.
- **Isolation:** Keeps your main system clean.

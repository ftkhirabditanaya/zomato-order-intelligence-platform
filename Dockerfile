FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install pinned dependencies first for layer caching.
# Use PyTorch CPU wheel index to avoid large CUDA wheels on Linux (per spec).
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --upgrade pip && \
    python -m pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Copy only runtime code/assets required by the API.
COPY app ./app
COPY src ./src
COPY guardrails ./guardrails
COPY models ./models
COPY data ./data
COPY prompts ./prompts

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY main.py .
COPY static ./static
# ONE worker on purpose: jobs live in memory and the models accept one request at a time
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "3000"]

# base image
FROM python:3.11-slim

# workdir
WORKDIR /app

# copy
COPY requirements.txt .

# run
RUN pip install --no-cache-dir -r requirements.txt


COPY app/ /app/app
COPY artifacts/ /app/artifacts
ENV PYTHONPATH=/app
ENV ARTIFACTS_DIR=/app/artifacts
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
ENV PYTHONPATH=/app


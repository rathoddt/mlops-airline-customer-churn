FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml params.yaml ./
COPY src ./src
RUN pip install --no-cache-dir .
# Batch scoring: mount data/models, e.g.
#   docker run --rm -v $PWD/data:/app/data -v $PWD/models:/app/models churn-batch \
#     python -m churn.predict /app/data/raw/test.csv /app/data/submissions.csv
CMD ["python", "-m", "churn.predict"]

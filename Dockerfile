# CS 6120 Final Project - Debate Arena
# Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)
#
# One image for the web app: the React frontend is built in the first
# stage and copied into the Python image, which serves both the API and
# the static files. The LLM runs in a separate Ollama container (see
# docker-compose.yml).

# ---- stage 1: build the frontend ----
FROM node:22-slim AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ---- stage 2: Python app ----
FROM python:3.13-slim
WORKDIR /srv

# Install dependencies first so this layer is cached when only code changes.
COPY requirements.txt requirements-app.txt ./
RUN pip install --no-cache-dir -r requirements-app.txt

COPY app/ app/
COPY detector/ detector/
COPY config/ config/
COPY scripts/ scripts/
COPY --from=frontend /frontend/dist frontend/dist

# Data (segments, vector database) and model caches are mounted as volumes.
ENV DATA_DIR=/srv/data \
    HF_HOME=/srv/cache/huggingface \
    PYTHONUNBUFFERED=1

EXPOSE 8000
CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8000"]

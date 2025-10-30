ARG PYTHON_VERSION=3.11-slim
FROM python:${PYTHON_VERSION}

WORKDIR /app

COPY ./app/requirements.txt .

RUN pip install -r requirements.txt
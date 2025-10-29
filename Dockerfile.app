# Riceve la variabile PYTHON_VERSION dal docker-compose
ARG PYTHON_VERSION=${PYTHON_VERSION}
FROM python:${PYTHON_VERSION}

WORKDIR /app

# Copia il file dei requisiti dalla tua cartella locale 'app'
# Assicurati che 'requirements.txt' sia in './app/requirements.txt'
COPY ./app/requirements.txt .

# Installa le dipendenze *durante la build*
RUN pip install -r requirements.txt
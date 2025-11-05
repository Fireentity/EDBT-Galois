#!/bin/sh

if [ ! -f .env ]; then
  cp .env.LOCAL .env
fi

git submodule update --init --recursive

docker compose down --remove-orphans
docker compose up app
#docker compose down


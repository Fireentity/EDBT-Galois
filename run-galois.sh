#!/bin/sh

if [ ! -f .env ]; then
  cp .env.LOCAL .env
fi

git submodule update --init --recursive

docker compose -f docker-compose.yml down --remove-orphans
docker compose -f docker-compose.yml up
docker compose -f docker-compose.yml down
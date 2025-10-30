#!/bin/sh

if [ ! -f .env ]; then
  cp .env.LOCAL .env
fi

git submodule update --init --recursive

docker compose -f docker-compose.build-ground-truth.yml down --remove-orphans
docker compose -f docker-compose.build-ground-truth.yml up
docker compose -f docker-compose.build-ground-truth.yml down

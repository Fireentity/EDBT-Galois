#!/bin/sh

if [ ! -f .env ]; then
  cp .env.LOCAL .env
fi

docker compose -f docker-compose.build-ground-truth.yml down --remove-orphans
docker compose -f docker-compose.build-ground-truth.yml up
docker compose -f docker-compose.build-ground-truth.yml down

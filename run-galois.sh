#!/bin/sh

if [ ! -f .env ]; then
  cp .env.LOCAL .env
fi

docker compose -f docker-compose.yml down --remove-orphans
docker compose -f docker-compose.yml up
docker compose -f docker-compose.yml down
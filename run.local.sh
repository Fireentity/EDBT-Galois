#!/bin/sh
cp .env.LOCAL .env
docker-compose down --remove-orphans
docker-compose up
docker-compose down
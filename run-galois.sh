#!/bin/sh
cp .env.LOCAL .env
git submodule update --init --recursive
docker compose down --remove-orphans
docker compose up
docker compose down
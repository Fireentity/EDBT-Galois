CREATE SCHEMA IF NOT EXISTS target;
CREATE TABLE target.airlines("name" VARCHAR, iata VARCHAR, icao VARCHAR, call_sign VARCHAR, country VARCHAR, active BOOLEAN);
CREATE TABLE target.airports("name" VARCHAR, city VARCHAR, country VARCHAR, x DOUBLE, y DOUBLE, elevation_in_ft BIGINT, iata VARCHAR, icao VARCHAR);
CREATE TABLE target.routes(destination_airport VARCHAR, departure_airport VARCHAR, airline_iata VARCHAR, has_codeshare BOOLEAN);

COPY target.airlines FROM 'airlines.csv';
COPY target.airports FROM 'airports.csv';
COPY target.routes FROM 'routes.csv';

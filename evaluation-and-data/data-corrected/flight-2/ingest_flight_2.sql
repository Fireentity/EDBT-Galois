CREATE SCHEMA IF NOT EXISTS target;
CREATE TABLE target.usa_airline_companies(airline VARCHAR, call_sign VARCHAR);
CREATE TABLE target.usa_airports(city VARCHAR, airport_code VARCHAR, airport_name VARCHAR);
CREATE TABLE target.usa_flights(airline VARCHAR, departure_airport VARCHAR, destination_airport VARCHAR);

COPY target.usa_airline_companies FROM 'usa_airline_companies.csv';
COPY target.usa_airports FROM 'usa_airports.csv';
COPY target.usa_flights FROM 'usa_flights.csv';

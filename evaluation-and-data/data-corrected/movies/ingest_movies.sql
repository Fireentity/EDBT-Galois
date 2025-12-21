CREATE SCHEMA IF NOT EXISTS target;
CREATE TABLE target.directors(director VARCHAR, birth_year BIGINT, death_year BIGINT);
CREATE TABLE target.movies(primary_title VARCHAR, original_title VARCHAR, start_year BIGINT, end_year BIGINT, runtime_minutes BIGINT, director VARCHAR);
CREATE TABLE target.movie_genres(primary_title VARCHAR, genre VARCHAR);

COPY target.directors FROM 'directors.csv'
  (FORMAT CSV, HEADER TRUE, DELIMITER ',', QUOTE '"', ESCAPE '"', NULL 'null');
COPY target.movies FROM 'movies.csv'
  (FORMAT CSV, HEADER TRUE, DELIMITER ',', QUOTE '"', ESCAPE '"', NULL 'null');
COPY target.movie_genres FROM 'movie_genres.csv'
  (FORMAT CSV, HEADER TRUE, DELIMITER ',', QUOTE '"', ESCAPE '"', NULL 'null');

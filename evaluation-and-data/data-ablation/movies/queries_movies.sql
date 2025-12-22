--query1
SELECT m.original_title FROM target.movies m WHERE m.director='Richard Thorpe';

--query2
SELECT m.original_title FROM target.movies m WHERE m.director='Steven Spielberg';

--query3
SELECT m.original_title, m.start_year FROM target.movies m WHERE m.director='Richard Thorpe' AND m.start_year > 1950;

--query4
SELECT m.original_title, m.start_year FROM target.movies m WHERE m.director='Steven Spielberg' AND m.start_year > 2000;

--query5
SELECT m.original_title, m.start_year, mg.genre, d.birth_year FROM target.movies m JOIN target.directors d ON m.director = d.director LEFT JOIN target.movie_genres mg ON m.primary_title = mg.primary_title WHERE m.director='Steven Spielberg' AND m.start_year > 2000;

--query6
SELECT m.original_title, m.start_year, mg.genre, d.birth_year, d.death_year, m.runtime_minutes FROM target.movies m JOIN target.directors d ON m.director = d.director LEFT JOIN target.movie_genres mg ON m.primary_title = mg.primary_title WHERE m.director = 'Steven Spielberg' AND m.start_year > 1990 AND m.start_year < 2000;

--query7
SELECT m.start_year, count(*) as numMovies FROM target.movies m WHERE m.director = 'Steven Spielberg' AND m.start_year is not null group by m.start_year;

--query8
SELECT m.start_year, count(*) as count FROM target.movies m WHERE m.director = 'Tim Burton' group by m.start_year order by count desc limit 1;

--query9
SELECT m.director, (m.start_year - d.birth_year) as director_age FROM target.movies m JOIN target.directors d ON m.director = d.director WHERE m.start_year is not null AND d.birth_year is not null order by director_age desc limit 1;

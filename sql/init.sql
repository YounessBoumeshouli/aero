-- Création de la base de données pour le projet
CREATE DATABASE aerostream_db;

-- On se connecte à cette base pour s'assurer que l'utilisateur a les droits
GRANT ALL PRIVILEGES ON DATABASE aerostream_db TO airflow;

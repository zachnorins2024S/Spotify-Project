FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV SPOTIFY_CSV=/app/spotify-tracks-dataset-detailed.csv
ENV PORT=8080
EXPOSE 8080

CMD gunicorn app:server --bind 0.0.0.0:${PORT} --workers 2 --timeout 120

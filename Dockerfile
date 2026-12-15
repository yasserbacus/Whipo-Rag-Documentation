# Pinned by digest so every build uses the same base image; update it deliberately.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN useradd --create-home --uid 10001 app
COPY . .
USER app

# Port of the browser front end (app.py).
EXPOSE 8501

# API keys come from `docker run --env-file`, never from the image.
ENTRYPOINT ["python", "main.py"]
CMD ["chat"]

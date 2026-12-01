FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY config ./config
COPY policies ./policies
COPY specs ./specs

RUN pip install --no-cache-dir .

ENTRYPOINT ["sipa"]
CMD ["improve", "--generations", "3", "--out", "/results"]

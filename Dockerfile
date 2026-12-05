FROM python:3.12.16-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

RUN groupadd --gid 10001 voiceaudit \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin voiceaudit

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-deps -r requirements.txt

COPY pyproject.toml Makefile README.md ./
COPY src/ ./src/
COPY policies/ ./policies/
COPY tests/ ./tests/

RUN mkdir -p /app/out && chown -R voiceaudit:voiceaudit /app

USER voiceaudit

CMD ["python", "-m", "voice_audit", "run", "--policy", "policies/default_policy.yaml", "--calls", "10000", "--out", "out/report.html"]

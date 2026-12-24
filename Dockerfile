# SPDX-License-Identifier: Apache-2.0
# The curator's service: HTTP API and web interface. It holds raw feedback in memory, so run it inside your own
# network and bind it to localhost or put it behind your own sign-in.
#   docker build -t private-feedback-intelligence .
#   docker run --rm -p 127.0.0.1:8000:8000 -v pfi-ledgers:/data -e PFI_SECRET private-feedback-intelligence
# PFI_SECRET is the key for user pseudonyms: pass it from a secret store, never bake it into the image.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HOME=/tmp
RUN mkdir -p /data && chown 65534:65534 /data
WORKDIR /app
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src src
RUN pip install '.[api,ml]'
USER 65534
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:' + __import__('os').environ.get('PORT', '8000') + '/health', timeout=4)"
# Cloud Run and similar platforms set PORT; default to 8000 elsewhere. Budget ledgers are the only files written.
CMD ["sh", "-c", "exec pfi serve --host 0.0.0.0 --port ${PORT:-8000} --data-dir /data --budget ${PFI_BUDGET:-3}"]

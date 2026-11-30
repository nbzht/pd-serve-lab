FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY pdserve ./pdserve
RUN pip install --no-cache-dir '.[serve]'
USER 10001:10001
ENTRYPOINT ["pdserve", "serve"]
CMD ["--config", "/etc/pdserve/gateway.json"]

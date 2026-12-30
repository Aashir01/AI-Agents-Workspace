# One image for every service in the workspace; docker-compose picks the command.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

RUN useradd --create-home --uid 10001 agent
COPY pyproject.toml README.md ./
COPY agentkit ./agentkit
COPY agent_evals ./agent_evals
COPY projects ./projects
COPY deploy ./deploy
RUN pip install ".[otel,postgres]" \
 && mkdir -p /data/mcp /data/reports /data/inbox && chown -R agent:agent /data

USER agent
ENV AGENTKIT_OPS_DB=/data/ops.sqlite3 MCP_DATA_DIR=/data/mcp
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request,os;urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\",\"8000\")}/healthz')"
CMD ["sh", "-c", "uvicorn support_agent.server:app --host 0.0.0.0 --port ${PORT:-8000}"]

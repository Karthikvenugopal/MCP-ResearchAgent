# ── Nexus Research Agent ───────────────────────────────────────────────────
# Single-stage image: Python 3.12-slim + Node.js 20 (for MCP servers).
# Build: docker build -t nexus .
# Run:  docker run -e GOOGLE_API_KEY=<key> -p 8080:8080 nexus
# ---------------------------------------------------------------------------

FROM python:3.12-slim

# --- System deps + Node.js 20 LTS ---
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        ca-certificates \
        gnupg \
    && curl -fsSL https://deb.nodesource.com/setup_20.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && npm install -g npm@latest \
    && rm -rf /var/lib/apt/lists/*

# Pre-install MCP servers globally so npx -y finds them without hitting npm
# at request time (no internet needed inside the container after build).
RUN npm install -g \
    @modelcontextprotocol/server-filesystem@latest \
    @modelcontextprotocol/server-fetch@latest

WORKDIR /app

# --- Python dependencies (layer-cached separately from source) ---
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# --- Application source ---
COPY . .

# --- Runtime directories ---
RUN mkdir -p /app/research_data /app/data

# --- Non-root user for least-privilege ---
RUN useradd -m -u 1000 nexus \
    && chown -R nexus:nexus /app /app/research_data /app/data
USER nexus

EXPOSE 8080

# Structured logging goes to stdout; uvicorn access log disabled (structlog handles it)
CMD ["uvicorn", "api.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8080", \
     "--workers", "1", \
     "--log-level", "warning", \
     "--no-access-log"]

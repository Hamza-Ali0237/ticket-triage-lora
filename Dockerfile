# CPU only. llama.cpp server and the API in one container, one public port.
FROM ghcr.io/ggml-org/llama.cpp:server-b12602
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY serving/requirements.txt .
RUN python3 -m venv /venv && /venv/bin/pip install --no-cache-dir -r requirements.txt
COPY ticket_triage/__init__.py ticket_triage/prompts.py ticket_triage/serve.py ticket_triage/
COPY ticket_triage/static ticket_triage/static
COPY prompts prompts
COPY results results
COPY --chmod=755 serving/start.sh .
# the model folder is mounted, the weights are never part of the image
ENV SERVED_PROMPT=/model/served_prompt.json LLAMA_URL=http://127.0.0.1:8080 LD_LIBRARY_PATH=/app
USER nobody
EXPOSE 8000
HEALTHCHECK CMD curl -fs http://127.0.0.1:8000/health || exit 1
ENTRYPOINT ["/srv/start.sh"]

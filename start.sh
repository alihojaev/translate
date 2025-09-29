#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1

if [[ "${RUNPOD_SERVERLESS:-}" != "" || "${RUNPOD_POD_ID:-}" != "" ]]; then
  python3 rp_handler.py | cat
else
  exec uvicorn app:app --host 0.0.0.0 --port 7862 --no-access-log
fi



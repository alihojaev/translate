## Translator Service (NLLB-200 3.3B)

Dockerized translation microservice based on `facebook/nllb-200-3.3B`.

### Build

```bash
docker build -t translator:latest .
```

### Run (local FastAPI)

```bash
docker run --rm --gpus all -p 7862:7862 translator:latest
```

### Request example

```bash
curl -s -X POST http://localhost:7862/translate \
  -H 'Content-Type: application/json' \
  -d '{
    "text": "'"$(printf %s 'Привет мир' | base64)"'",
    "src": "ru",
    "tgt": "en"
  }'
```

### RunPod Serverless

Entrypoint is `/workspace/start.sh` which starts `rp_handler.py`.



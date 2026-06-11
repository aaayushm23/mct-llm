# Local MCT Voice Session App

This project runs a local-only Metacognitive Therapy-informed voice session prototype. It uses a React frontend, FastAPI backend, local Ollama LLM, local Whisper transcription, Piper text-to-speech, and a local SQLite session store.

The app is intended for research/prototype use. It is not a diagnostic tool, not a substitute for a therapist, and any generated clinical report must be reviewed by a qualified professional.

## Quick Start With Docker

Prerequisites:

- Docker Desktop installed and running
- At least 8 GB RAM available; Apple Silicon Macs are supported
- Microphone permission enabled in the browser

Run:

```bash
cp .env.example .env
docker compose up --build
```

Open:

- Frontend: http://localhost:5173
- Backend health check: http://localhost:8000/health
- Ollama: http://localhost:11434

The first run downloads the configured Ollama model, default `llama3.2:3b`, and may take several minutes. All session processing stays local to the machine.

## Free Public Demo

For a no-cost public pilot, run the app locally and expose the frontend through a Cloudflare Quick Tunnel:

```bash
docker compose up --build
scripts/share-free-tunnel.sh
```

Share the printed `https://*.trycloudflare.com` URL with participants. Keep Docker and the tunnel terminal running while people test the app.

See [docs/free-public-demo.md](docs/free-public-demo.md) for the full setup, limitations, and privacy notes.

## Local Development

Start Ollama and pull a model:

```bash
ollama serve
ollama pull llama3.2:3b
```

Start the backend:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Start the frontend:

```bash
cd frontend
npm install
npm run dev
```

## Configuration

Copy `.env.example` to `.env` and change values as needed.

Useful options:

- `LLM_MODEL`: local Ollama model, default `llama3.2:3b`
- `MCT_FAST_TURN_MODE`: keeps conversation latency low
- `STT_MODEL`: Whisper model size
- `DATABASE_URL`: local SQLite database path

## Verification

Run the Python test suite:

```bash
venv/bin/python -m unittest discover tests
```

Check Docker configuration:

```bash
docker compose config
```

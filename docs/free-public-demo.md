# Free Public Demo Deployment

This app cannot be hosted as a reliable full therapy voice system on a typical free static host because it needs a live backend, local LLM runtime, speech-to-text, text-to-speech, SQLite session storage, audio upload handling, and long-running HTTP/WebSocket support.

The recommended no-cost public demo path is:

- Run the full app locally on a Mac or lab machine.
- Expose only the frontend container through a free HTTPS tunnel.
- Let the frontend Nginx container proxy backend requests internally.
- Keep Ollama, STT, TTS, and session storage on the local machine.

This gives participants one public HTTPS link while keeping the expensive compute local.

## What This Is Suitable For

- Small research demos
- Supervisor or professor review
- Short participant pilots
- Usability testing with a controlled number of users

## What This Is Not Suitable For

- Production clinical use
- Emergency or crisis support
- High-concurrency public traffic
- Guaranteed uptime
- Long-term storage of sensitive clinical data without ethics, security, and data-processing review

## Privacy Note

In local-only mode, the model, transcription, speech synthesis, and report generation run on the host machine. When using a public tunnel, participant traffic still passes through the tunnel provider before reaching the local machine. Do not describe this as purely offline or purely local to participants.

For research use, review consent wording, institutional ethics requirements, retention policies, and any required data processing agreements before collecting participant data.

## Requirements

- Docker Desktop installed and running
- At least 8 GB RAM available
- A stable internet connection
- The host machine plugged into power
- Browser microphone permissions enabled
- `cloudflared` installed for the free tunnel

## Start the Local App

From the repository root:

```bash
cp .env.example .env
docker compose up --build
```

Wait until the frontend, backend, Ollama, and model pull have completed. The first run can take several minutes.

Check locally:

```bash
curl http://localhost:5173/health
```

Then open:

```text
http://localhost:5173
```

## Share It Publicly For Free

In a second terminal:

```bash
scripts/share-free-tunnel.sh
```

Cloudflare will print a public URL similar to:

```text
https://example-random-name.trycloudflare.com
```

Share that HTTPS URL with participants. Keep both terminals open while participants are testing.

## Operational Limits

- The host computer must stay awake.
- The tunnel URL may change when restarted.
- Free quick tunnels are intended for testing and development.
- Multiple simultaneous voice sessions may overwhelm a laptop.
- Audio upload, transcription, LLM generation, and speech synthesis can be slow under load.
- SQLite is acceptable for a small local pilot but not for a multi-user production deployment.

## Recommended Pilot Setup

- Test with one participant at a time.
- Use headphones to reduce microphone echo.
- Keep an observer log of latency, cut-off responses, transcription errors, and topic drift.
- Ask participants to complete `docs/participant-questionnaire.md` immediately after the session.
- Export or review reports after each session, then remove sensitive data when no longer needed.

## If a Stable Public URL Is Needed

Use a named Cloudflare Tunnel with a real domain instead of a random quick tunnel URL. This may still be free from Cloudflare, but it requires owning or controlling a domain and configuring Cloudflare DNS.

For real deployment beyond a pilot, use paid hosting with enough CPU/RAM for STT, TTS, and a local LLM, or separate the model runtime onto controlled infrastructure.

# Version Brief: Local MCT Session Redesign

## Purpose

This version moves the prototype closer to a realistic Metacognitive Therapy-informed voice session. The main goal was to make the system listen to the user's actual concern, track the thinking process around that concern, and repair the conversation when the user says the formulation is wrong.

## What Changed

- The session engine now tracks the user's current focus, such as thesis pressure, relationship concerns, loneliness, or workouts and body-change concerns.
- The engine records whether a formulation is provisional, accepted, corrected, or rejected.
- If the user corrects the topic, stale material from an earlier topic is replaced instead of being reused.
- If the user rejects a formulation, the system steps back, acknowledges the correction, and remaps the process before introducing any technique.
- Workout and body-change concerns are now handled as checking, comparing, progress monitoring, or optimization loops instead of being forced into generic rumination language.
- The response quality layer rejects vague or repetitive wording such as repeated "it sounds like" responses.
- The clinical handoff report is generated locally from structured session state and transcript evidence.
- The Docker setup now starts Ollama, pulls the local model, waits for readiness, and then starts the backend and frontend.

## Why This Matters

Metacognitive Therapy focuses on the process of thinking and attention, not on debating the truth of the user's life content. This version therefore tries to identify the Cognitive Attentional Syndrome pattern: worry, rumination, threat monitoring, checking/reassurance, avoidance, and suppression. The app should now be less likely to sound like a scripted chatbot and more able to maintain a coherent therapeutic thread.

## Local-Only Design

The app is configured for local processing because of GDPR and privacy requirements. LLM responses use a local Ollama model, speech-to-text uses local Whisper, text-to-speech uses local Piper voices, and reports are generated from local session data.

## Current Limitations

This remains a research prototype, not a medical device or replacement for clinical judgment. The report should be treated as a clinician-support handoff only. A qualified professional should review any report before clinical use.


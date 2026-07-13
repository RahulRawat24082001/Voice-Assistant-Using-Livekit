---
title: Voice Agent
emoji: 🤖
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: mit
---

# 🤖 Voice Agent

A free, low-latency, push-to-talk voice assistant with a customizable system prompt.

## Stack (all free)
- **STT**: faster-whisper (local)
- **LLM**: Groq API (free tier — get a key at https://console.groq.com/keys)
- **TTS**: Kokoro-82M (local, fast, fixed voice set — not voice cloning)

## Why it feels fast
The LLM response streams in and is split sentence-by-sentence. Each finished
sentence is synthesized and played immediately, so the agent starts talking
before the full answer has even finished generating.

## What this is NOT
Full duplex (agent listening while speaking) like a real phone call needs a
persistent streaming server (LiveKit, Pipecat) — not achievable in a standard
Gradio app. This is push-to-talk: you speak, release, and the agent replies.

## Setup
1. Get a free Groq API key: https://console.groq.com/keys
2. Paste it into the Setup section in the UI
3. Type a system prompt (or use the default)
4. Click the mic, speak, and it'll auto-process when you stop recording

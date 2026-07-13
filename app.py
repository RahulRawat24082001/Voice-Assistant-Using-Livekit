"""
Real-Time-ish Voice Agent
--------------------------
Push-to-talk voice assistant with a custom system prompt, built for low
perceived latency using free tools only:

  - STT:  faster-whisper (local, free)
  - LLM:  Groq API (free tier, extremely fast token generation)
  - TTS:  Kokoro-82M (local, free, fast — NOT voice cloning, fixed voices)

Latency trick: the LLM response is streamed and split into sentences.
Each sentence is sent to TTS and played as soon as it's ready, instead of
waiting for the full response to finish generating.

You need a free Groq API key: https://console.groq.com/keys
"""

import os
import re
import tempfile
import time

import gradio as gr
import numpy as np
import soundfile as sf

# ---------------------------------------------------------------------------
# Lazy-loaded models
# ---------------------------------------------------------------------------
_whisper_model = None
_kokoro_pipeline = None


def get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel
        _whisper_model = WhisperModel("base", device="cpu", compute_type="int8")
    return _whisper_model


def get_kokoro_pipeline():
    global _kokoro_pipeline
    if _kokoro_pipeline is None:
        from kokoro import KPipeline
        _kokoro_pipeline = KPipeline(lang_code="a")  # 'a' = American English
    return _kokoro_pipeline


KOKORO_VOICES = {
    "Female (US) - Warm": "af_heart",
    "Female (US) - Bright": "af_bella",
    "Male (US) - Deep": "am_michael",
    "Male (US) - Calm": "am_adam",
    "Female (UK)": "bf_emma",
    "Male (UK)": "bm_george",
}


# ---------------------------------------------------------------------------
# STT
# ---------------------------------------------------------------------------
def transcribe(audio_path):
    if audio_path is None:
        return ""
    model = get_whisper_model()
    segments, _ = model.transcribe(audio_path, beam_size=5, vad_filter=True)
    return " ".join(seg.text.strip() for seg in segments).strip()


# ---------------------------------------------------------------------------
# LLM (Groq, streaming)
# ---------------------------------------------------------------------------
def stream_llm_response(system_prompt, history, user_text, groq_api_key, model_name):
    from groq import Groq

    client = Groq(api_key=groq_api_key.strip())

    messages = [{"role": "system", "content": system_prompt or "You are a helpful, concise voice assistant."}]
    for turn in history:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": user_text})

    stream = client.chat.completions.create(
        model=model_name,
        messages=messages,
        stream=True,
        temperature=0.7,
        max_tokens=400,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")


def split_ready_sentences(buffer):
    """Split buffer into (complete_sentences, remainder)."""
    parts = SENTENCE_END_RE.split(buffer)
    if len(parts) <= 1:
        return [], buffer
    complete, remainder = parts[:-1], parts[-1]
    return complete, remainder


# ---------------------------------------------------------------------------
# TTS (Kokoro, per-sentence)
# ---------------------------------------------------------------------------
def synthesize_sentence(text, voice_id):
    if not text.strip():
        return None
    pipeline = get_kokoro_pipeline()
    audio_chunks = []
    for _, _, audio in pipeline(text, voice=voice_id):
        audio_chunks.append(audio)
    if not audio_chunks:
        return None
    full_audio = np.concatenate(audio_chunks)
    out_path = os.path.join(tempfile.gettempdir(), f"kokoro_{int(time.time()*1000)}.wav")
    sf.write(out_path, full_audio, 24000)
    return out_path


# ---------------------------------------------------------------------------
# Full pipeline: audio in -> transcript -> streamed LLM -> sentence TTS out
# ---------------------------------------------------------------------------
def voice_agent_turn(audio_path, system_prompt, groq_api_key, model_name, voice_label, history, chat_display):
    history = history or []
    chat_display = chat_display or []

    if not groq_api_key or not groq_api_key.strip():
        chat_display.append({"role": "assistant", "content": "⚠️ Please enter your Groq API key (free at console.groq.com/keys)."})
        yield chat_display, history, None, ""
        return

    user_text = transcribe(audio_path)
    if not user_text:
        chat_display.append({"role": "assistant", "content": "⚠️ Didn't catch that — please try again."})
        yield chat_display, history, None, ""
        return

    chat_display.append({"role": "user", "content": user_text})
    chat_display.append({"role": "assistant", "content": ""})
    yield chat_display, history, None, ""

    voice_id = KOKORO_VOICES.get(voice_label, "af_heart")

    buffer = ""
    full_reply = ""
    first_audio_sent = False

    for delta in stream_llm_response(system_prompt, history, user_text, groq_api_key, model_name):
        buffer += delta
        full_reply += delta
        chat_display[-1]["content"] = full_reply
        ready, buffer = split_ready_sentences(buffer)

        for sentence in ready:
            audio_path_out = synthesize_sentence(sentence, voice_id)
            first_audio_sent = True
            yield chat_display, history, audio_path_out, ""

    # flush any remaining partial sentence
    if buffer.strip():
        audio_path_out = synthesize_sentence(buffer, voice_id)
        yield chat_display, history, audio_path_out, ""
    elif not first_audio_sent:
        yield chat_display, history, None, ""

    history.append({"role": "user", "content": user_text})
    history.append({"role": "assistant", "content": full_reply})
    yield chat_display, history, None, ""


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------
GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "gemma2-9b-it",
]

with gr.Blocks(title="Voice Agent") as demo:
    gr.Markdown(
        """
        # 🤖 Voice Agent
        A fast, free, push-to-talk voice assistant. Speak, and it replies in voice —
        sentence-by-sentence, so it starts talking before it's even finished thinking.
        """
    )

    with gr.Accordion("⚙️ Setup (required)", open=True):
        groq_key = gr.Textbox(
            label="Groq API Key (free)",
            type="password",
            placeholder="gsk_...",
            info="Get a free key at https://console.groq.com/keys",
        )
        model_choice = gr.Dropdown(GROQ_MODELS, value="llama-3.1-8b-instant", label="LLM Model (8b-instant = fastest)")
        voice_choice = gr.Dropdown(list(KOKORO_VOICES.keys()), value="Female (US) - Warm", label="Assistant Voice")

    system_prompt_box = gr.Textbox(
        label="System Prompt",
        placeholder="e.g. You are JARVIS, a witty and efficient AI assistant. Keep responses short and conversational, like real speech.",
        value="You are a helpful, friendly voice assistant. Keep replies short (1-3 sentences) and conversational, since they'll be spoken aloud.",
        lines=3,
    )

    chatbot = gr.Chatbot(label="Conversation", type="messages", height=400)

    with gr.Row():
        mic_input = gr.Audio(sources=["microphone"], type="filepath", label="Push to talk")
        agent_audio_output = gr.Audio(label="Agent voice", autoplay=True, streaming=False)

    clear_btn = gr.Button("Clear conversation")

    history_state = gr.State([])

    mic_input.stop_recording(
        fn=voice_agent_turn,
        inputs=[mic_input, system_prompt_box, groq_key, model_choice, voice_choice, history_state, chatbot],
        outputs=[chatbot, history_state, agent_audio_output, system_prompt_box],
        show_progress="minimal",
    )

    clear_btn.click(fn=lambda: ([], [], None), outputs=[chatbot, history_state, agent_audio_output])

    gr.Markdown(
        """
        ---
        **How the latency is minimized:**
        1. `faster-whisper` transcribes locally, no network round trip for STT.
        2. Groq serves the LLM on custom inference chips — much faster token
           generation than typical GPU-hosted APIs, and free to use.
        3. The reply is split into sentences as it streams in; each sentence is
           synthesized and played immediately, instead of waiting for the full
           response before speaking.
        4. Kokoro-82M is a small, fast TTS model built for near-real-time use
           (trade-off: fixed voice library, not your cloned voice).

        **Note:** This is push-to-talk, not full duplex — the agent can't hear you
        while it's speaking. True JARVIS-style always-listening/interruptible
        conversation needs a persistent streaming server (e.g. LiveKit or Pipecat),
        which isn't something a standard Gradio app can do.
        """
    )

if __name__ == "__main__":
    demo.launch()

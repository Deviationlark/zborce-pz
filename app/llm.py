"""Client for the VEZILKA LiteLLM proxy. One request in flight per model, with backoff."""
import asyncio
import json
import os
import re

import httpx

BASE = os.getenv("LITELLM_BASE_URL", "https://litellm.vezilka.ai/v1").rstrip("/")
KEY = os.getenv("LITELLM_API_KEY", "sk-1Q4TZ6c_typyqxpqCAB2zg")
CHAT = os.getenv("QWEN_MODEL", "qwen4-8")
ASR = "whisper"
MAX_TOKENS = 32768  # the model thinks first; a small limit gives an empty answer

_locks: dict[str, asyncio.Lock] = {}


class LLMError(Exception):
    """The message is shown to the user, so it is in plain English."""


async def _post(path: str, model: str, **kwargs) -> dict:
    if not KEY or not CHAT:
        raise LLMError("The server is missing LITELLM_API_KEY or QWEN_MODEL.")
    lock = _locks.setdefault(model, asyncio.Lock())
    async with lock:
        for attempt in range(5):
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(600, connect=20)) as client:
                    r = await client.post(f"{BASE}{path}", headers={"Authorization": f"Bearer {KEY}"}, **kwargs)
                if r.status_code < 300:
                    return r.json()
                if r.status_code not in (408, 409, 429) and r.status_code < 500:
                    print(f"model {model}: HTTP {r.status_code}: {r.text[:300]}", flush=True)
                    raise LLMError(f"The model rejected the request (error {r.status_code}).")
                print(f"model {model}: HTTP {r.status_code}, attempt {attempt + 1}", flush=True)
            except (httpx.TransportError, json.JSONDecodeError) as e:
                print(f"model {model}: {type(e).__name__}, attempt {attempt + 1}", flush=True)
            if attempt < 4:
                await asyncio.sleep(3 * 2**attempt)
    raise LLMError("The model is busy or unreachable. Try again.")


async def chat(messages: list[dict]) -> str:
    for limit in (MAX_TOKENS, MAX_TOKENS * 2):
        data = await _post("/chat/completions", CHAT, json={"model": CHAT, "messages": messages, "max_tokens": limit})
        content = data["choices"][0]["message"].get("content") or ""
        content = re.sub(r"(?s)^.*?</think>", "", content).strip()
        if content:
            return content
    raise LLMError("The model returned an empty answer. Try again.")


async def transcribe(wav: bytes) -> str:
    files = {"file": ("audio.wav", wav, "audio/wav")}
    try:
        # language=mk stops Whisper from guessing another language; temperature=0 keeps it literal
        data = await _post("/audio/transcriptions", ASR,
                           data={"model": ASR, "language": "mk", "temperature": "0"}, files=files)
    except LLMError:
        # some Whisper backends reject extra fields: retry with the bare request
        print("whisper: retrying without language/temperature", flush=True)
        data = await _post("/audio/transcriptions", ASR, data={"model": ASR}, files=files)
    return (data.get("text") or "").strip()

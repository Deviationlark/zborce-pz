"""Зборче backend: serves the page and proxies AI calls to the VEZILKA LiteLLM server.

The browser never sees the API key. Slow AI calls run as "jobs": the page starts one
(POST /api/chat ...) and polls GET /api/jobs/<id> until it is done.
"""
import asyncio
import hashlib
import os
import re
import subprocess
import time
import uuid
from pathlib import Path
from typing import Literal

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

load_dotenv()  # local development only; on RepoRun the values come from the Environment tab

BASE = os.getenv("LITELLM_BASE_URL", "https://litellm.vezilka.ai/v1").rstrip("/")
KEY = os.getenv("LITELLM_API_KEY", "")
CHAT_MODEL = os.getenv("QWEN_MODEL", "")
ASR_MODEL = os.getenv("ASR_MODEL", "whisper")
ASR_LANG = os.getenv("ASR_LANG", "mk")  # tells Whisper the learner speaks Macedonian; empty = auto-detect
TTS_MODEL = os.getenv("TTS_MODEL", "omnivoice")  # text-to-speech model on the gateway; empty = feature off
TTS_VOICE = os.getenv("TTS_VOICE", "")  # OmniVoice uses an empty voice
AUDIO_DIR = Path(os.getenv("DATA_DIR", "data")) / "tts"  # generated clips are cached here

app = FastAPI()
jobs: dict[str, dict] = {}
tasks: set = set()
# every shared model accepts ONE request at a time, so each kind gets its own queue
locks = {"chat": asyncio.Lock(), "asr": asyncio.Lock(), "tts": asyncio.Lock()}


def configured() -> bool:
    return bool(KEY and CHAT_MODEL)


def need_ai():
    if not configured():
        raise HTTPException(503, "AI features are not configured on the server.")


async def post(lock: str, path: str, raw: bool = False, **kw):
    """POST to LiteLLM, one at a time per model, retrying shared-server hiccups."""
    async with locks[lock]:
        last = "The AI server did not answer."
        for attempt in range(4):
            try:
                async with httpx.AsyncClient(timeout=300) as c:
                    r = await c.post(f"{BASE}/{path}", headers={"Authorization": f"Bearer {KEY}"}, **kw)
                if r.status_code in (429, 500, 502, 503, 504):
                    last = f"The AI server is busy (HTTP {r.status_code})."
                    await asyncio.sleep(2 * 2**attempt)
                    continue
                r.raise_for_status()
                return r.content if raw else r.json()
            except httpx.HTTPStatusError as e:
                raise RuntimeError(f"The AI server refused the request (HTTP {e.response.status_code}).")
            except httpx.HTTPError:
                last = "Could not reach the AI server."
                await asyncio.sleep(2 * 2**attempt)
        raise RuntimeError(last)


async def ask(system: str, messages: list[dict]) -> str:
    d = await post("chat", "chat/completions", json={
        "model": CHAT_MODEL,
        "messages": [{"role": "system", "content": system}, *messages],
        "max_tokens": 32768,  # if the model thinks anyway, a small limit gives an empty answer
        "chat_template_kwargs": {"enable_thinking": False},  # skip Qwen4's reasoning step: answers come sooner
    })
    text = (d["choices"][0]["message"].get("content") or "").strip()
    if not text:
        raise RuntimeError("The model returned an empty answer. Please try again.")
    return text


def new_job(coro) -> dict:
    jid = uuid.uuid4().hex
    jobs[jid] = {"status": "pending", "created": time.time()}

    async def run():
        try:
            jobs[jid].update(status="done", result=await coro)
        except Exception as e:  # shown to the learner by the page
            jobs[jid].update(status="error", error=str(e) or "Something went wrong.")

    t = asyncio.create_task(run())
    tasks.add(t)
    t.add_done_callback(tasks.discard)
    if len(jobs) > 300:  # keep memory small
        for k in sorted(jobs, key=lambda k: jobs[k]["created"])[:100]:
            jobs.pop(k, None)
    return {"job": jid}


# ---------- endpoints the page calls ----------
@app.get("/api/health")
def health():
    return {"configured": configured(), "tts": configured() and bool(TTS_MODEL)}


@app.get("/api/jobs/{jid}")
def job_status(jid: str):
    j = jobs.get(jid)
    if not j:
        raise HTTPException(404, "Unknown job.")
    return {k: v for k, v in j.items() if k != "created"}


SCENES = {
    "cafe": "ordering at a café in Skopje",
    "market": "buying fruit and vegetables at a market",
    "meet": "two people meeting for the first time",
    "road": "a tourist asking a local for directions",
}


class Msg(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=500)


class ChatIn(BaseModel):
    scenario: str = "cafe"
    messages: list[Msg] = Field(max_length=10)


@app.post("/api/chat")
async def chat(body: ChatIn):
    need_ai()
    system = (
        f"You play a friendly local in North Macedonia. Scene: {SCENES.get(body.scenario, SCENES['cafe'])}. "
        "The user is a beginner learning Macedonian (A1). Reply in Macedonian Cyrillic with one or two very "
        "simple sentences, then a new line with the English translation in brackets. If the user's last "
        "message has mistakes (Latin letters are fine), add a final line starting with 'Correction:' written "
        "in English. No markdown. Under 60 words."
    )
    return new_job(ask(system, [m.model_dump() for m in body.messages]))


class ExplainIn(BaseModel):
    macedonian: str = Field(max_length=300)
    english: str = Field(max_length=300)
    expected: str = Field(max_length=300)
    given: str = Field(default="", max_length=300)


@app.post("/api/explain")
async def explain(body: ExplainIn):
    need_ai()
    system = (
        "You are a patient Macedonian teacher for English speakers. In two or three short English sentences, "
        "explain why the learner's answer is wrong and how to remember the right one. No markdown."
    )
    q = (f"Phrase: {body.macedonian} = {body.english}\nCorrect answer: {body.expected}\n"
         f"Learner answered: {body.given or '(nothing)'}")
    return new_job(ask(system, [{"role": "user", "content": q}]))


def to_wav(data: bytes) -> bytes:
    """Browsers record webm/mp4; Whisper servers are happiest with 16 kHz mono wav."""
    try:
        p = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", "16000", "-f", "wav", "pipe:1"],
            input=data, capture_output=True, timeout=30)
        if p.returncode == 0 and p.stdout:
            return p.stdout
    except Exception:
        pass
    return data


async def transcribe(data: bytes) -> str:
    wav = await asyncio.to_thread(to_wav, data)
    d = await post("asr", "audio/transcriptions",
                   data={"model": ASR_MODEL, **({"language": ASR_LANG} if ASR_LANG else {})}, files={"file": ("speech.wav", wav, "audio/wav")})
    return (d.get("text") or "").strip()


@app.post("/api/speech")
async def speech(file: UploadFile = File(...)):
    need_ai()
    data = await file.read()
    if not data or len(data) > 5_000_000:
        raise HTTPException(400, "The recording is empty or too long.")
    return new_job(transcribe(data))


class TtsIn(BaseModel):
    text: str = Field(min_length=1, max_length=200)


@app.post("/api/tts")
async def tts(body: TtsIn):
    need_ai()
    if not TTS_MODEL:
        raise HTTPException(503, "Text to speech is not configured on the server.")
    text = body.text.strip()
    h = hashlib.sha256(f"{TTS_MODEL}|{TTS_VOICE}|{text}".encode()).hexdigest()[:32]
    f = AUDIO_DIR / f"{h}.wav"
    url = f"api/audio/{h}"
    if f.exists():  # the same phrase is only ever generated once
        return {"result": url}

    async def make() -> str:
        audio = await post("tts", "audio/speech", raw=True, json={
            "model": TTS_MODEL, "voice": TTS_VOICE, "input": text, "response_format": "wav"})
        if not audio:
            raise RuntimeError("The AI server returned no audio.")
        try:
            AUDIO_DIR.mkdir(parents=True, exist_ok=True)
            f.write_bytes(audio)
        except OSError:
            raise RuntimeError("Could not store the audio on the server.")
        return url

    return new_job(make())


@app.get("/api/audio/{h}")
def audio(h: str):
    f = AUDIO_DIR / f"{h}.wav"
    if not re.fullmatch(r"[0-9a-f]{32}", h) or not f.exists():
        raise HTTPException(404, "Unknown audio.")
    return FileResponse(f, media_type="audio/wav", headers={"Cache-Control": "public, max-age=31536000, immutable"})


# must come last: serves the page itself at /
app.mount("/", StaticFiles(directory="static", html=True), name="static")

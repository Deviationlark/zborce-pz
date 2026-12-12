import asyncio
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import auth, llm, progress

PAGE = (Path(__file__).parent / "static" / "page.html").read_text("utf-8")
HTML = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1"><style>body{margin:0}</style></head>'
        f"<body>{PAGE}</body></html>")

TUTOR = ("You help an English speaker learn standard Macedonian. Use correct standard Macedonian in Cyrillic, "
         "never Serbian or Bulgarian forms. Explain in simple English. Plain text, no Markdown.")
SCENES = {"cafe": "You are a waiter in a café in Skopje.", "market": "You are a seller at a market in Skopje.",
          "meet": "You are a friendly local meeting the learner for the first time.",
          "road": "You are a passer-by in Ohrid and the learner needs directions."}

app = FastAPI(title="Зборче")
app.include_router(auth.router)
app.include_router(progress.router)
jobs: dict[str, dict] = {}
tasks: set[asyncio.Task] = set()


def start_job(work) -> dict:
    for old in [i for i, j in jobs.items() if j["status"] != "running" and time.time() - j["at"] > 3600]:
        del jobs[old]
    if sum(j["status"] == "running" for j in jobs.values()) >= 10:
        raise HTTPException(429, "Too many requests are waiting. Try again in a minute.")
    job_id = uuid.uuid4().hex
    jobs[job_id] = {"status": "running", "at": time.time()}

    async def run():
        try:
            jobs[job_id].update(status="done", result=await work())
        except llm.LLMError as e:
            jobs[job_id].update(status="error", error=str(e))
        except Exception as e:
            print(f"job failed: {type(e).__name__}: {e}", flush=True)
            jobs[job_id].update(status="error", error=f"Something went wrong ({type(e).__name__}: {str(e)[:120]}). Try again.")

    task = asyncio.create_task(run())
    tasks.add(task)
    task.add_done_callback(tasks.discard)
    return {"job": job_id}


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML


@app.get("/api/health")
def health():
    return {"ok": True, "configured": bool(llm.KEY and llm.CHAT)}


@app.get("/api/jobs/{job_id}")
def job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "The server restarted. Try again.")
    return jobs[job_id]


class Mistake(BaseModel):
    macedonian: str = Field(max_length=200)
    english: str = Field(max_length=200)
    expected: str = Field(max_length=200)
    given: str = Field(max_length=300)


@app.post("/api/explain")
async def explain(m: Mistake, user=Depends(auth.current_user)):
    prompt = (f"Exercise: „{m.macedonian}“ = “{m.english}”.\nExpected: {m.expected}\nLearner answered: {m.given}\n"
              "In at most three short sentences, explain the mistake and how to remember the right form.")
    return start_job(lambda: llm.chat([{"role": "system", "content": TUTOR}, {"role": "user", "content": prompt}]))


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class Chat(BaseModel):
    scenario: Literal["cafe", "market", "meet", "road"]
    messages: list[Message] = Field(min_length=1, max_length=12)


@app.post("/api/chat")
async def chat(body: Chat, user=Depends(auth.current_user)):
    system = (f"{TUTOR}\n\nRole play for a beginner. {SCENES[body.scenario]} Reply in this form: one or two short "
              "Macedonian sentences, then the Latin transliteration in brackets, then the English translation. "
              "If the learner made a mistake, add a last line starting with 'Tip:' that corrects it in English.")
    return start_job(lambda: llm.chat([{"role": "system", "content": system}, *[m.model_dump() for m in body.messages]]))


def to_wav(data: bytes) -> bytes:
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":  # the browser already sent a WAV, no ffmpeg needed
        return data
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp, "in.audio"), Path(tmp, "out.wav")
        src.write_bytes(data)
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file", "-i", str(src),
                        "-t", "20", "-ar", "16000", "-ac", "1", str(dst)], check=True, timeout=60,
                       capture_output=True)
        return dst.read_bytes()


@app.post("/api/speech")
async def speech(file: UploadFile = File(...), user=Depends(auth.current_user)):
    data = await file.read(2_000_001)
    if len(data) > 2_000_000:
        raise HTTPException(413, "The recording is too long.")

    async def work():
        try:
            wav = await asyncio.to_thread(to_wav, data)
        except FileNotFoundError:
            print("ffmpeg is not installed", flush=True)
            raise llm.LLMError("The server has no ffmpeg, so it cannot read recordings.")
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            print(f"ffmpeg failed: {e}\n{(getattr(e, 'stderr', b'') or b'').decode(errors='replace')[-500:]}", flush=True)
            raise llm.LLMError("I could not read that recording. Try again.")
        return await llm.transcribe(wav)

    return start_job(work)

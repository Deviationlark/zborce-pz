"""Зборче backend: serves the page and proxies AI calls to the VEZILKA LiteLLM server.

The browser never sees the API key. Slow AI calls run as "jobs": the page starts one
(POST /api/chat ...) and polls GET /api/jobs/<id> until it is done.
"""
import asyncio
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import subprocess
import time
import uuid
from pathlib import Path
from typing import Literal

import httpx
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

load_dotenv()  # local development only; on RepoRun the values come from the Environment tab

BASE = os.getenv("LITELLM_BASE_URL", "https://litellm.vezilka.ai/v1").rstrip("/")
KEY = os.getenv("LITELLM_API_KEY", "")
CHAT_MODEL = os.getenv("QWEN_MODEL", "")
ASR_MODEL = os.getenv("ASR_MODEL", "whisper")

app = FastAPI()
jobs: dict[str, dict] = {}
tasks: set = set()
# every shared model accepts ONE request at a time, so each kind gets its own queue
locks = {"chat": asyncio.Lock(), "asr": asyncio.Lock()}


def configured() -> bool:
    return bool(KEY and CHAT_MODEL)


def need_ai():
    if not configured():
        raise HTTPException(503, "AI features are not configured on the server.")


async def post(lock: str, path: str, **kw) -> dict:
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
                return r.json()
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
        "max_tokens": 32768,  # the model thinks first; a small limit gives an empty answer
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


# ---------- accounts: SQLite file in data/ (docker-compose keeps that folder on a volume) ----------
DATA = Path(os.getenv("DATA_DIR") or Path(__file__).parent / "data")
DATA.mkdir(parents=True, exist_ok=True)
SESSION_SECONDS = 90 * 24 * 3600


def q(sql: str, args: tuple = (), one: bool = False):
    """Run one SQL statement on its own short connection; plenty for an app this small."""
    c = sqlite3.connect(DATA / "zborche.db")
    c.row_factory = sqlite3.Row
    try:
        cur = c.execute(sql, args)
        res = cur.fetchone() if one else cur.fetchall()
        c.commit()
        return res
    finally:
        c.close()


q("CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, username TEXT NOT NULL UNIQUE COLLATE NOCASE, "
  "pw TEXT NOT NULL, created REAL NOT NULL)")
q("CREATE TABLE IF NOT EXISTS sessions (token TEXT PRIMARY KEY, user_id INTEGER NOT NULL, expires REAL NOT NULL)")


def hash_pw(password: str, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    h = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return salt.hex() + ":" + h.hex()


def check_pw(password: str, stored: str) -> bool:
    return hmac.compare_digest(hash_pw(password, bytes.fromhex(stored.split(":")[0])), stored)


DUMMY = hash_pw("x")  # a wrong username then takes as long as a wrong password


def sha(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()  # only the hash of a token is stored


def bearer(authorization: str) -> str:
    return authorization.removeprefix("Bearer ").strip()


def new_session(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    q("DELETE FROM sessions WHERE expires < ?", (time.time(),))
    q("INSERT INTO sessions VALUES (?, ?, ?)", (sha(token), user_id, time.time() + SESSION_SECONDS))
    return token


def current_user(authorization: str = Header(default="")):
    token = bearer(authorization)
    row = q("SELECT u.id, u.username FROM sessions s JOIN users u ON u.id = s.user_id "
            "WHERE s.token = ? AND s.expires > ?", (sha(token), time.time()), one=True) if token else None
    if not row:
        raise HTTPException(401, "Please log in.")
    return row


class AuthIn(BaseModel):
    username: str = Field(max_length=30)
    password: str = Field(max_length=128)


# plain "def" on purpose: FastAPI runs these in a thread, so the slow password hashing does not block the AI jobs
@app.post("/api/register")
def register(body: AuthIn):
    name = body.username.strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]{3,30}", name):
        raise HTTPException(400, "Username: 3 to 30 letters, digits, dots, dashes or underscores.")
    if len(body.password) < 6:
        raise HTTPException(400, "Password must be at least 6 characters.")
    try:
        q("INSERT INTO users (username, pw, created) VALUES (?, ?, ?)", (name, hash_pw(body.password), time.time()))
    except sqlite3.IntegrityError:
        raise HTTPException(409, "That username is already taken.")
    user = q("SELECT id, username FROM users WHERE username = ?", (name,), one=True)
    return {"token": new_session(user["id"]), "username": user["username"]}


@app.post("/api/login")
def login(body: AuthIn):
    user = q("SELECT id, username, pw FROM users WHERE username = ?", (body.username.strip(),), one=True)
    ok = check_pw(body.password, user["pw"] if user else DUMMY)
    if not (user and ok):
        raise HTTPException(401, "Wrong username or password.")
    return {"token": new_session(user["id"]), "username": user["username"]}


@app.get("/api/me")
def whoami(user=Depends(current_user)):
    return {"username": user["username"]}


@app.post("/api/logout")
def logout(authorization: str = Header(default="")):
    q("DELETE FROM sessions WHERE token = ?", (sha(bearer(authorization)),))
    return {"ok": True}


# ---------- endpoints the page calls ----------
@app.get("/api/health")
def health():
    return {"configured": configured()}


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
async def chat(body: ChatIn, user=Depends(current_user)):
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
async def explain(body: ExplainIn, user=Depends(current_user)):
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
                   data={"model": ASR_MODEL}, files={"file": ("speech.wav", wav, "audio/wav")})
    return (d.get("text") or "").strip()


@app.post("/api/speech")
async def speech(file: UploadFile = File(...), user=Depends(current_user)):
    need_ai()
    data = await file.read()
    if not data or len(data) > 5_000_000:
        raise HTTPException(400, "The recording is empty or too long.")
    return new_job(transcribe(data))


# must come last: serves the page itself at /
app.mount("/", StaticFiles(directory="static", html=True), name="static")

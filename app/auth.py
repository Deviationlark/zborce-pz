"""Accounts: register, log in, log out. Users live in a SQLite file in data/ (kept on a volume by docker-compose)."""
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import time
from pathlib import Path

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

DATA = Path(os.getenv("DATA_DIR") or Path(__file__).parent.parent / "data")
DATA.mkdir(parents=True, exist_ok=True)
SESSION_SECONDS = 90 * 24 * 3600

router = APIRouter(prefix="/api")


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
    """Dependency for every endpoint that only logged-in users may call."""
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
@router.post("/register")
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


@router.post("/login")
def login(body: AuthIn):
    user = q("SELECT id, username, pw FROM users WHERE username = ?", (body.username.strip(),), one=True)
    ok = check_pw(body.password, user["pw"] if user else DUMMY)
    if not (user and ok):
        raise HTTPException(401, "Wrong username or password.")
    return {"token": new_session(user["id"]), "username": user["username"]}


@router.get("/me")
def whoami(authorization: str = Header(default="")):
    return {"username": current_user(authorization)["username"]}


@router.post("/logout")
def logout(authorization: str = Header(default="")):
    q("DELETE FROM sessions WHERE token = ?", (sha(bearer(authorization)),))
    return {"ok": True}

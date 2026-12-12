"""Learner progress: one JSON copy per account, in the same SQLite file as the users."""
import json
import sqlite3
import time

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .auth import DATA, current_user, q

router = APIRouter(prefix="/api")
MAX_BYTES = 100_000

q("CREATE TABLE IF NOT EXISTS progress (user_id INTEGER PRIMARY KEY, data TEXT NOT NULL, updated REAL NOT NULL)")


class ProgressIn(BaseModel):
    data: dict
    base: float = 0  # the "updated" value of the copy this device last saw or saved


@router.get("/progress")
def get_progress(user=Depends(current_user)):
    row = q("SELECT data, updated FROM progress WHERE user_id = ?", (user["id"],), one=True)
    return {"data": json.loads(row["data"]), "updated": row["updated"]} if row else {"data": None, "updated": 0}


# plain "def": runs in a thread. The check and the write happen in one transaction, so two devices cannot overwrite each other.
@router.put("/progress")
def put_progress(body: ProgressIn, user=Depends(current_user)):
    text = json.dumps(body.data, separators=(",", ":"))
    if len(text) > MAX_BYTES:
        raise HTTPException(413, "Progress is too large.")
    c = sqlite3.connect(DATA / "zborche.db", timeout=10, isolation_level=None)
    c.row_factory = sqlite3.Row
    try:
        c.execute("BEGIN IMMEDIATE")
        row = c.execute("SELECT data, updated FROM progress WHERE user_id = ?", (user["id"],)).fetchone()
        if row and row["updated"] > body.base:  # another device saved in between: the client decides what to keep
            c.execute("ROLLBACK")
            return JSONResponse({"data": json.loads(row["data"]), "updated": row["updated"]}, status_code=409)
        now = max(time.time(), (row["updated"] if row else 0) + 0.001)
        c.execute("INSERT INTO progress (user_id, data, updated) VALUES (?, ?, ?) "
                  "ON CONFLICT(user_id) DO UPDATE SET data = excluded.data, updated = excluded.updated",
                  (user["id"], text, now))
        c.execute("COMMIT")
        return {"updated": now}
    except BaseException:
        if c.in_transaction:
            c.execute("ROLLBACK")
        raise
    finally:
        c.close()

@router.get("/leaderboard")
def leaderboard(user=Depends(current_user)):
    """Samo javni statistiki na site korisnici, podredeni po XP."""
    rows = q("SELECT u.id, u.username, p.data FROM progress p JOIN users u ON u.id = p.user_id")
    out = []
    for r in rows:
        try:
            d = json.loads(r["data"])
        except ValueError:
            continue
        out.append({
            "username": r["username"],
            "xp": int(d.get("xp") or 0),
            "streak": int(d.get("streak") or 0),
            "lessons": len(d.get("done") or {}),
            "stories": len(d.get("stories") or {}),
            "best": int(d.get("best") or 0),
            "me": r["id"] == user["id"],
        })
    out.sort(key=lambda x: (-x["xp"], x["username"].lower()))
    return {"learners": out[:50]}

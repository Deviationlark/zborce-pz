# Зборче
Macedonian for English speakers: 13 units, 39 short lessons, 4 conversation stories, memory and word sprint games, XP, levels, badges, hearts, streak, mistake practice, alphabet and phrasebook.
With the VEZILKA models it adds chat role play, mistake explanations (`qwen4-N`) and speaking exercises (`whisper`).

## Run
    pip install -r requirements.txt
    export LITELLM_API_KEY=...   # from Discord, never commit it
    export QWEN_MODEL=qwen4-N
    uvicorn app.main:app --port 8000

Windows PowerShell:

    $env:LITELLM_API_KEY="..."; $env:QWEN_MODEL="qwen4-8"
    .\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000

Open http://localhost:8000. Without a key the lessons work and the AI features are hidden. Speaking needs a browser with microphone access (https or localhost). The browser converts the recording to WAV itself; ffmpeg on the server is only a fallback.

In Chat you can press the microphone, speak Macedonian and the words appear in the message box as text; check them and press Send.

Speaking exercises record up to 8 seconds, `whisper` transcribes them in Macedonian, and every word of the phrase is marked green or red. Small recognition slips are forgiven.

## Accounts
Learners can register and log in (Log in tab). Chat, speaking and "Explain my mistake" need a login; lessons, stories and games do not. Users and sessions are stored in SQLite (`data/zborche.db`, kept on the `./.stack-data` volume), passwords as scrypt hashes. The browser keeps only the login token in localStorage (`zborche-auth`).

Progress of a logged-in learner is also saved to the account (`/api/progress`), so it follows them to other devices. Guest progress is uploaded on first login. If two copies exist, the one with more XP wins; later saves overwrite the older copy.

## Leaderboard
The Leaderboard tab shows a table of all learners (username, level, XP, streak, lessons, stories, best sprint score) ordered by XP. It needs a login and exposes only those numbers.

## RepoRun
Push to GitHub, add the stack's deploy key (read-only), set `LITELLM_API_KEY` and `QWEN_MODEL` under Environment, Validate, Deploy.

## Limits
Progress is stored in the learner's browser, and also in their account when logged in. Listening exercises appear only on devices with a Macedonian voice.
Have a native speaker review new content before adding it to `app/static/page.html`.

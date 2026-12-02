#!/usr/bin/env python3
"""
server.py - Web front end for the Barangay Services & Ordinance Assistant
==========================================================================

WHAT THIS FILE DOES
-------------------
This is a thin web server that puts a browser-based chat interface on top of
your existing RAG pipeline in `lgu_assistantv1.py`.  It does NOT change your
RAG code.  It imports `lgu_assistantv1` as a module and re-uses its functions
in exactly the same order that `main()` uses them:

    small talk  ->  "who do you mean?" check  ->  follow-up rewrite
        ->  retrieve_top_k  ->  off-topic guard  ->  generate_answer

Because `lgu_assistantv1` builds the whole knowledge base (PDF parsing,
chunking, embeddings) at import time, the import is done in a BACKGROUND
THREAD.  The web page therefore opens immediately and shows
"Loading knowledge base..." until the engine is ready.

FILE LAYOUT (put these next to lgu_assistantv1.py)
-------------------------------------------------
    INTSYS1-AI-Chat/
    |-- lgu_assistantv1.py          <- your RAG engine (unchanged)
    |-- barangay-rag-knowledge-base/
    |-- server.py                   <- this file
    |-- requirements.txt
    |-- run.bat / run.sh            <- one-click launchers
    `-- static/
        |-- index.html
        |-- style.css
        `-- app.js

HTTP API (used by static/app.js)
--------------------------------
    GET  /                 the chat page
    GET  /api/info         engine state, model name, Ollama status
    POST /api/chat         body: {"message": str, "history": [{"q": str, "a": str}]}
                           reply: NDJSON stream (one JSON object per line):
                             {"type":"status",   "text":"Searching knowledge base..."}
                             {"type":"understood","text":"<stand-alone question>"}
                             {"type":"answer",   "kind":..., "text":..., "sources":[...],
                              "best":0.71, "seconds":12.3, "standalone":"..."}
                             {"type":"error",    "text":"..."}
    GET  /kb/<path>        opens a source file from the knowledge base
                           (used by the "Sources" chips under each answer)

CONFIGURATION (environment variables, all optional)
---------------------------------------------------
    BARANGAY_HOST          default 127.0.0.1  (this PC only)
                           use 0.0.0.0 to let phones/other PCs on the LAN connect
    BARANGAY_PORT          default 8000
    BARANGAY_ENGINE        default lgu_assistantv1  (module name of the RAG engine)
    BARANGAY_OPEN_BROWSER  set to 1 to open the browser automatically
    LGU_LLM_MODEL, LGU_NUM_CTX, LGU_NUM_GPU, LGU_DEBUG
                           are read by lgu_assistantv1.py itself (see that file)

RUN
---
    python server.py          then open  http://127.0.0.1:8000
"""

from __future__ import annotations

import importlib
import json
import os
import socket
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from pathlib import Path
from urllib.parse import quote, urlparse

from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    request,
    send_from_directory,
    stream_with_context,
)

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

ENGINE_MODULE = os.environ.get("BARANGAY_ENGINE", "lgu_assistantv1")
HOST = os.environ.get("BARANGAY_HOST", "127.0.0.1")
PORT = int(os.environ.get("BARANGAY_PORT", "8000"))
OPEN_BROWSER = os.environ.get("BARANGAY_OPEN_BROWSER", "") == "1"

# Longest question accepted from the browser (characters)
MAX_MESSAGE_CHARS = 1000

# Must match the engine's own HISTORY_TURNS (it keeps the last 3 turns)
MAX_HISTORY_TURNS = 3

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")
app.config["JSON_AS_ASCII"] = False


# ============================================================
# ENGINE LOADER (runs lgu_assistantv1 in a background thread)
# ============================================================

class Engine:
    """Holds the imported RAG module and its loading state."""

    def __init__(self) -> None:
        self.module = None            # the imported lgu_assistantv1 module
        self.state = "loading"        # loading | ready | error
        self.error: str | None = None
        self.started_at = time.time()
        self.ready_at: float | None = None
        # Ollama + the embedding model handle one request at a time.
        # The lock makes simultaneous visitors wait in line instead of
        # crashing the model.
        self.lock = threading.Lock()

    def load(self) -> None:
        try:
            if str(BASE_DIR) not in sys.path:
                sys.path.insert(0, str(BASE_DIR))
            print(f"[server] Loading engine '{ENGINE_MODULE}' "
                  f"(first run downloads the embedding model, please wait)...")
            self.module = importlib.import_module(ENGINE_MODULE)
            self.state = "ready"
            self.ready_at = time.time()
            took = self.ready_at - self.started_at
            print(f"[server] Engine ready in {took:.1f}s.")
        except Exception as exc:  # noqa: BLE001 - we want to show ANY failure
            self.state = "error"
            self.error = f"{type(exc).__name__}: {exc}"
            print("[server] ENGINE FAILED TO LOAD:")
            traceback.print_exc()


engine = Engine()


# ============================================================
# OLLAMA STATUS (so the page can say "Ollama is offline")
# ============================================================

_ollama_cache: dict = {"at": 0.0, "value": None, "model": None}


def _ollama_base_url() -> str:
    raw = os.environ.get("OLLAMA_HOST", "").strip() or "127.0.0.1:11434"
    if "://" not in raw:
        raw = "http://" + raw
    parsed = urlparse(raw)
    host = parsed.hostname or "127.0.0.1"
    if host in {"0.0.0.0", "::"}:      # "listen on all" -> connect locally
        host = "127.0.0.1"
    return f"{parsed.scheme}://{host}:{parsed.port or 11434}"


def ollama_status(model: str | None) -> dict:
    """
    Asks Ollama which models are installed.  Cached for 3 seconds so the
    page can poll without hammering Ollama.
    """
    now = time.time()
    if _ollama_cache["value"] is not None and now - _ollama_cache["at"] < 3 \
            and _ollama_cache["model"] == model:
        return _ollama_cache["value"]

    try:
        with urllib.request.urlopen(_ollama_base_url() + "/api/tags", timeout=1.5) as r:
            names = [m.get("name", "") for m in json.load(r).get("models", [])]
        wanted = model or ""
        installed = bool(model) and (
            wanted in names or (":" not in wanted and f"{wanted}:latest" in names)
        )
        value = {"online": True, "modelInstalled": installed}
    except Exception:  # noqa: BLE001 - offline, refused, timeout...
        value = {"online": False, "modelInstalled": False}

    _ollama_cache.update(at=now, value=value, model=model)
    return value


def friendly_error(exc: Exception, model: str | None) -> tuple[str, str]:
    """Turns a crash inside the pipeline into a message a resident can act on."""
    status = ollama_status(model)
    if not status["online"]:
        return (
            "I can't reach Ollama, the program that runs the AI model. "
            "Start Ollama, then ask your question again.",
            "ollama_offline",
        )
    if not status["modelInstalled"]:
        return (
            f"The AI model \"{model}\" is not installed yet. "
            f"Run this in a terminal, then ask again:  ollama pull {model}",
            "model_missing",
        )
    return (f"Something went wrong while answering ({type(exc).__name__}: {exc}).", "error")


# ============================================================
# HELPERS
# ============================================================

def ndjson(**payload) -> str:
    """One streamed event = one JSON object on one line."""
    return json.dumps(payload, ensure_ascii=False) + "\n"


def clean_history(raw) -> list[tuple[str, str]]:
    """
    Validates the history sent by the browser and converts it to the
    list of (question, answer) tuples that lgu_assistantv1 expects.
    """
    pairs: list[tuple[str, str]] = []
    if not isinstance(raw, list):
        return pairs
    for item in raw[-MAX_HISTORY_TURNS:]:
        if isinstance(item, dict):
            q, a = item.get("q"), item.get("a")
            if isinstance(q, str) and isinstance(a, str):
                pairs.append((q[:MAX_MESSAGE_CHARS], a[:4000]))
    return pairs


def summarize_sources(docs) -> list[dict]:
    """One entry per source file (best match first), for the 'Sources' chips."""
    seen: set[str] = set()
    sources: list[dict] = []
    for doc in docs:
        meta = doc.metadata
        source = str(meta.get("source", ""))
        if not source or source in seen:
            continue
        seen.add(source)
        posix = source.replace("\\", "/")
        sources.append({
            "title": meta.get("title") or Path(posix).name,
            "file": Path(posix).name,
            "section": meta.get("section", ""),
            "score": round(float(meta.get("similarity_score", 0.0)), 3),
            "url": "/kb/" + quote(posix),
            "best": not sources,
        })
    return sources


# ============================================================
# THE PIPELINE  (mirrors main() in lgu_assistantv1.py)
# ============================================================

def run_pipeline(message: str, history: list[tuple[str, str]]):
    """
    Generator that yields NDJSON lines.  Every branch below corresponds to
    a branch of main() in lgu_assistantv1.py.
    """
    m = engine.module
    started = time.time()
    acquired = False

    try:
        # --- "new" / "reset" : forget earlier questions -----------------
        if message.lower() in m.RESET_COMMANDS:
            yield ndjson(type="answer", kind="reset", sources=[],
                         text="Okay, starting a new topic. What would you like to ask?")
            return

        # --- profanity: only insults -> polite reply; swearing + a real
        #     question -> answer the cleaned question --------------------
        if hasattr(m, "handle_profanity"):
            rude_reply, message = m.handle_profanity(message)
            if rude_reply:
                yield ndjson(type="answer", kind="profanity", text=rude_reply, sources=[])
                return

        # --- small talk: no retrieval, no LLM ---------------------------
        small_talk = m.handle_small_talk(message)
        if small_talk:
            yield ndjson(type="answer", kind="smalltalk", text=small_talk, sources=[])
            return

        # --- "she/he" with no earlier question: ask who -----------------
        if m.needs_clarification(message, history):
            yield ndjson(type="answer", kind="clarify", text=m.CLARIFY_MESSAGE, sources=[])
            return

        # --- wait for our turn (one model call at a time) ---------------
        acquired = engine.lock.acquire(blocking=False)
        if not acquired:
            yield ndjson(type="status",
                         text="Another question is being answered. You are next in line...")
            engine.lock.acquire()
            acquired = True

        # --- follow-up question -> complete question --------------------
        if history and m.looks_like_follow_up(message):
            yield ndjson(type="status", text="Understanding your follow-up question...")
        standalone = m.rewrite_follow_up(message, history)
        if standalone != message:
            yield ndjson(type="understood", text=standalone)

        # --- retrieve ---------------------------------------------------
        yield ndjson(type="status", text="Searching the knowledge base...")
        top_chunks = m.retrieve_top_k(standalone, k=m.TOP_K)

        if not top_chunks:
            yield ndjson(type="answer", kind="none", sources=[], standalone=standalone,
                         text="No relevant records found.")
            return

        sources = summarize_sources(top_chunks)
        best = float(top_chunks[0].metadata.get("similarity_score", 0.0))

        # --- off-topic guard -------------------------------------------
        if best < m.MIN_SIMILARITY:
            yield ndjson(
                type="answer", kind="offtopic", sources=[], best=round(best, 3),
                standalone=standalone,
                text=getattr(m, "OUT_OF_SCOPE_MESSAGE",
                             "I'm sorry, I can only help with barangay services and "
                             "ordinances. Is there something about those I can help you with?"),
            )
            return

        # --- generate ---------------------------------------------------
        yield ndjson(type="status", text="Writing the answer...")
        answer = m.generate_answer(standalone, top_chunks)

        yield ndjson(
            type="answer", kind="answer", text=answer, sources=sources,
            best=round(best, 3), standalone=standalone,
            seconds=round(time.time() - started, 1),
        )

    except GeneratorExit:      # the browser tab was closed mid-answer
        raise
    except Exception as exc:   # noqa: BLE001
        traceback.print_exc()
        text, code = friendly_error(exc, getattr(m, "LLM_MODEL", None))
        yield ndjson(type="error", code=code, text=text)
    finally:
        if acquired:
            engine.lock.release()


# ============================================================
# ROUTES
# ============================================================

@app.get("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html", max_age=0)


@app.get("/api/info")
def api_info():
    m = engine.module
    info: dict = {
        "state": engine.state,        # loading | ready | error
        "error": engine.error,
        "loadingSeconds": round(time.time() - engine.started_at, 1),
    }
    if m is not None and engine.state == "ready":
        model = getattr(m, "LLM_MODEL", None)
        info.update(
            model=model,
            embedding=getattr(m, "EMBEDDING_MODEL", None),
            files=len(getattr(m, "loaded_files", [])),
            chunks=len(getattr(m, "chunks", [])),
            ollama=ollama_status(model),
        )
    resp = jsonify(info)
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.post("/api/chat")
def api_chat():
    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", "")).strip()

    if not message:
        return jsonify(error="Please type a question."), 400
    if len(message) > MAX_MESSAGE_CHARS:
        return jsonify(error=f"Please keep questions under {MAX_MESSAGE_CHARS} characters."), 400
    if engine.state == "loading":
        return jsonify(error="The knowledge base is still loading. Try again in a moment."), 503
    if engine.state == "error":
        return jsonify(error=f"The assistant failed to start: {engine.error}"), 500

    history = clean_history(payload.get("history"))

    return Response(
        stream_with_context(run_pipeline(message, history)),
        mimetype="application/x-ndjson",
        headers={
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",     # keep proxies (nginx) from buffering the stream
        },
    )


@app.get("/kb/<path:filename>")
def kb_file(filename: str):
    """Serves a knowledge-base file so a source chip can open it."""
    m = engine.module
    if m is None:
        abort(503)
    kb_dir = Path(m.KB_DIR)
    # Files without an extension (e.g. 07_Health_Services) are plain text.
    mimetype = "text/plain" if Path(filename).suffix == "" else None
    # send_from_directory refuses paths that escape kb_dir (no ../ tricks)
    return send_from_directory(kb_dir, filename, mimetype=mimetype, max_age=0)


@app.after_request
def no_cache_api(response):
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


# ============================================================
# START
# ============================================================

def lan_address() -> str | None:
    """Best-effort LAN IP, shown when the server listens on all interfaces."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))     # no packet is actually sent
            return s.getsockname()[0]
    except OSError:
        return None


def main() -> None:
    threading.Thread(target=engine.load, name="engine-loader", daemon=True).start()

    url = f"http://{'127.0.0.1' if HOST in {'0.0.0.0', '::'} else HOST}:{PORT}"
    print("\n" + "=" * 60)
    print(" BARANGAY ASSISTANT - WEB FRONT END")
    print("=" * 60)
    print(f" Open in your browser : {url}")
    if HOST in {"0.0.0.0", "::"}:
        lan = lan_address()
        if lan:
            print(f" Other devices (LAN)  : http://{lan}:{PORT}")
    print(" Stop the server      : Ctrl+C")
    print("=" * 60 + "\n")

    if OPEN_BROWSER:
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()

    # threaded=True : the page can poll /api/info while an answer is generating
    # use_reloader=False : the reloader would load the embedding model twice
    app.run(host=HOST, port=PORT, threaded=True, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()

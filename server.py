"""Protégé local server: serves the study app and calls an LLM for the AI student.

Two providers:
  - Google Gemini: GOOGLE_API_KEY (or GEMINI_API_KEY)
  - Anthropic Claude: ANTHROPIC_API_KEY
Keys can go in a .env file next to this script (it is gitignored).

Run:
    .venv/bin/python server.py
Then open http://127.0.0.1:8000

Env vars (optional): PROTEGE_PROVIDER (gemini | claude; picked from the keys you set if omitted),
PROTEGE_MODEL (default gemini-3.5-flash or claude-opus-5-5), PROTEGE_PORT (8000), PROTEGE_HOST (127.0.0.1).
"""

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "protege.html"


def load_dotenv(path):
    """Minimal .env reader: KEY=value lines; real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_dotenv(ROOT / ".env")

GOOGLE_KEY = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
PROVIDER = os.environ.get("PROTEGE_PROVIDER") or ("gemini" if GOOGLE_KEY and not os.environ.get("ANTHROPIC_API_KEY") else "claude")
MODEL = os.environ.get("PROTEGE_MODEL") or ("gemini-3.5-flash" if PROVIDER == "gemini" else "claude-opus-5-5")
PROVIDER_LABEL = "Gemini" if PROVIDER == "gemini" else "Claude API"
HOST = os.environ.get("PROTEGE_HOST", "127.0.0.1")
PORT = int(os.environ.get("PROTEGE_PORT", "8000"))
MAX_PROMPT_CHARS = 200_000

# The page file is written without <html>/<head> (the claude.ai artifact host adds them),
# so wrap it in the same skeleton when serving it locally.
SKELETON_HEAD = (
    "<!doctype html><html><head><meta charset=utf-8>"
    '<meta name=viewport content="width=device-width,initial-scale=1,viewport-fit=cover">'
    "<style>:root{color-scheme:light;padding-top:env(safe-area-inset-top,0px);"
    "padding-bottom:env(safe-area-inset-bottom,0px)}body{margin:0;font:14px system-ui,sans-serif}"
    "img{max-width:100%}[hidden]{display:none!important}</style></head><body>"
)
SKELETON_TAIL = "</body></html>"

# ---------- structured-output schemas: one per kind of call the page makes ----------

STUDENT_SCHEMA = {
    "type": "object",
    "properties": {
        "reply": {"type": "string"},
        "learned": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"text": {"type": "string"}, "ok": {"type": "boolean"}},
                "required": ["text", "ok"],
                "additionalProperties": False,
            },
        },
        "understanding": {"type": "integer"},
        "mood": {"type": "string", "enum": ["curious", "confused", "getting_it", "got_it", "doubtful"]},
        "coach": {
            "type": "object",
            "properties": {
                "verdict": {"type": "string", "enum": ["accurate", "mostly", "inaccurate", "no_content"]},
                "note": {"type": "string"},
            },
            "required": ["verdict", "note"],
            "additionalProperties": False,
        },
    },
    "required": ["reply", "learned", "understanding", "mood", "coach"],
    "additionalProperties": False,
}

EXAM_SCHEMA = {
    "type": "object",
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "q": {"type": "string"},
                    "answer": {"type": "string"},
                    "grade": {"type": "string", "enum": ["full", "partial", "none"]},
                    "model": {"type": "string"},
                },
                "required": ["q", "answer", "grade", "model"],
                "additionalProperties": False,
            },
        },
        "taught_well": {"type": "array", "items": {"type": "string"}},
        "gaps": {"type": "array", "items": {"type": "string"}},
        "misconceptions": {"type": "array", "items": {"type": "string"}},
        "next_step": {"type": "string"},
    },
    "required": ["questions", "taught_well", "gaps", "misconceptions", "next_step"],
    "additionalProperties": False,
}

# Student turns are chat: keep them quick (low effort). The exam needs careful grading.
KINDS = {
    "student": {"schema": STUDENT_SCHEMA, "effort": "low"},
    "exam": {"schema": EXAM_SCHEMA, "effort": "medium"},
}


class AskError(Exception):
    def __init__(self, code, message, status=502):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


_client = None


def ask(kind, prompt):
    return ask_gemini(kind, prompt) if PROVIDER == "gemini" else ask_claude(kind, prompt)


# ---------- Google Gemini ----------

def ask_gemini(kind, prompt):
    global _client
    from google import genai
    from google.genai import errors, types

    if not GOOGLE_KEY:
        raise AskError("auth", "No Google API key found. Put GOOGLE_API_KEY in .env and restart server.py.", 401)
    if _client is None:
        _client = genai.Client(api_key=GOOGLE_KEY)
    try:
        resp = _client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_json_schema=KINDS[kind]["schema"],
            ),
        )
    except errors.ClientError as e:
        if e.code in (401, 403):
            raise AskError("auth", "Google rejected the API key. Check GOOGLE_API_KEY in .env.", 401)
        if e.code == 429:
            raise AskError("rate_limited", "Gemini rate limit or quota reached. Wait a moment and try again.", 429)
        if e.code == 404:
            raise AskError("bad_request", f"Gemini model '{MODEL}' isn't available. Set PROTEGE_MODEL to another model.", 400)
        raise AskError("bad_request", f"Gemini error {e.code}: {e.message}", 400)
    except errors.APIError as e:
        raise AskError("upstream_error", f"Gemini error {e.code}. Try again.", 502)
    except OSError:
        raise AskError("upstream_error", "Couldn't reach Gemini. Check your connection.", 502)
    try:
        return json.loads(resp.text)
    except (TypeError, ValueError):
        raise AskError("invalid_json", "Gemini's reply wasn't valid JSON (it may have been blocked or cut off).", 502)


# ---------- Anthropic Claude ----------

def ask_claude(kind, prompt):
    global _client
    import anthropic

    cfg = KINDS[kind]
    if _client is None:
        _client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY (or an `ant auth login` profile)
    try:
        resp = _client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            # If a safety classifier declines, retry server-side on Anthropic's recommended fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={
                "effort": cfg["effort"],
                "format": {"type": "json_schema", "schema": cfg["schema"]},
            },
            messages=[{"role": "user", "content": prompt}],
        )
    except anthropic.AuthenticationError:
        raise AskError("auth", "The API key is missing or invalid. Set ANTHROPIC_API_KEY and restart the server.", 401)
    except anthropic.PermissionDeniedError as e:
        raise AskError("auth", f"The API key can't use this model: {e.message}", 403)
    except anthropic.RateLimitError:
        raise AskError("rate_limited", "Rate limited by the Claude API. Wait a moment and try again.", 429)
    except anthropic.BadRequestError as e:
        raise AskError("bad_request", e.message, 400)
    except anthropic.APIStatusError as e:
        raise AskError("upstream_error", f"Claude API error {e.status_code}.", 502)
    except anthropic.APIConnectionError:
        raise AskError("upstream_error", "Couldn't reach the Claude API. Check your connection.", 502)
    except TypeError:  # raised by the SDK when no credentials can be resolved
        raise AskError("auth", "No Claude API key found. Set ANTHROPIC_API_KEY and restart server.py.", 401)

    if resp.stop_reason == "refusal":
        raise AskError("refused", "Claude declined to answer that.", 422)
    if resp.stop_reason == "max_tokens":
        raise AskError("invalid_json", "The answer was cut off.", 502)
    text = next((b.text for b in resp.content if b.type == "text"), None)
    try:
        return json.loads(text)
    except (TypeError, json.JSONDecodeError):
        raise AskError("invalid_json", "Claude's reply wasn't valid JSON.", 502)


class Handler(BaseHTTPRequestHandler):
    def _send(self, status, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            html = SKELETON_HEAD + PAGE.read_text(encoding="utf-8") + SKELETON_TAIL
            self._send(200, html.encode(), "text/html; charset=utf-8")
        elif self.path == "/api/health":
            self._send(200, {"ok": True, "provider": PROVIDER_LABEL, "model": MODEL})
        else:
            self._send(404, {"error": {"code": "not_found", "message": "Not found"}})

    def do_POST(self):
        if self.path != "/api/ask":
            return self._send(404, {"error": {"code": "not_found", "message": "Not found"}})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            kind, prompt = body.get("kind"), body.get("prompt")
            if kind not in KINDS or not isinstance(prompt, str) or not prompt.strip():
                raise AskError("bad_request", "Expected {kind: 'student'|'exam', prompt: string}.", 400)
            if len(prompt) > MAX_PROMPT_CHARS:
                raise AskError("prompt_too_large", "This lesson has grown too long.", 413)
            self._send(200, {"data": ask(kind, prompt)})
        except AskError as e:
            self._send(e.status, {"error": {"code": e.code, "message": e.message}})
        except json.JSONDecodeError:
            self._send(400, {"error": {"code": "bad_request", "message": "Body must be JSON."}})
        except (BrokenPipeError, ConnectionResetError):
            pass  # the page stopped waiting (Stop button)

    def log_message(self, fmt, *args):
        print(f"[protege] {self.address_string()} {fmt % args}")


if __name__ == "__main__":
    if PROVIDER == "gemini" and not GOOGLE_KEY:
        print("[protege] Warning: GOOGLE_API_KEY is not set. The AI student won't answer until you set it.")
    if PROVIDER == "claude" and not os.environ.get("ANTHROPIC_API_KEY") and not os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        print("[protege] Warning: ANTHROPIC_API_KEY is not set. The AI student won't answer until you set it.")
    print(f"[protege] Provider: {PROVIDER_LABEL} · model: {MODEL}")
    print(f"[protege] Open http://{HOST}:{PORT}")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()

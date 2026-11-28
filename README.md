# TeachYourself (Protégé)

Learn a topic by teaching it. You play the teacher and explain the topic to an AI student, which only knows what you tell it. A hidden coach marks your explanations right or wrong. At the end, the student takes an exam using only what you taught, and you get a score, the gaps you left, and the mistakes you taught.

Four students, from easy to hard:

| Student | Level | What they do |
|---|---|---|
| Pip | Curious kid | Needs simple words and analogies, asks "why?" |
| Milo | Classmate | Wants examples, brings common misconceptions |
| Rhea | Skeptic | Challenges claims, spots contradictions |
| Theo | Grad student | Probes edge cases, slips in subtle errors to test you |

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Create a `.env` file (it is gitignored) with one of these keys:

```
GOOGLE_API_KEY=...       # Gemini (default model: gemini-3.5-flash)
ANTHROPIC_API_KEY=...    # Claude (default model: claude-opus-5-5)
```

```bash
.venv/bin/python server.py
```

Open http://127.0.0.1:8000.

Optional settings: `PROTEGE_PROVIDER` (`gemini` or `claude`), `PROTEGE_MODEL`, `PROTEGE_PORT`, `PROTEGE_HOST`.

## Files

- `protege.html`: the whole app UI (plain HTML, CSS and JavaScript).
- `server.py`: serves the page and forwards the student and exam requests to Gemini or Claude, with a fixed JSON schema for each.

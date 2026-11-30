# Manga translator — web UI in Docker (GPU)

Drag and drop images or whole folders, click **Translate**, then download everything as a `.zip`. The zip keeps your folder structure.

## Start / stop

```bash
cd ~/manga-image-translator
docker compose -f docker-compose.web.yml up -d --build   # first build takes a while
```

Open <http://localhost:8000>. To stop it:

```bash
docker compose -f docker-compose.web.yml down
```

- Ollama must be running on the host (`ollama serve`).
- The first translation downloads the text detection, OCR and cleanup models into Docker volumes, so it's slow once.
- Logs: `docker logs -f manga-translator-web`.
- API docs: <http://localhost:8000/docs>. The old UI is still at <http://localhost:8000/classic>.

## Switch the translation model or API

The **Translator** menu in the UI defaults to `custom_openai`, which works with any OpenAI-compatible API. Set the API in `web.env` next to `docker-compose.web.yml`, then run `docker compose -f docker-compose.web.yml up -d`. (The local `.env` is only for the command-line tool, `translate.sh`.)

```ini
# another local Ollama model
CUSTOM_OPENAI_MODEL=qwen3.5:9b

# or a hosted API, e.g. DeepSeek
CUSTOM_OPENAI_API_BASE=https://api.deepseek.com/v1
CUSTOM_OPENAI_API_KEY=sk-...
CUSTOM_OPENAI_MODEL=deepseek-chat
```

`CUSTOM_OPENAI_REASONING_EFFORT=none` (the default) turns off "thinking" on reasoning models. Set it empty for APIs that reject that parameter.

## What changed compared to the upstream project

- `front/` builds as a static app that the FastAPI server serves at `/`. Its `/api/...` calls are routed to the server's own endpoints.
- Folder drag and drop and a folder picker, keeping relative paths.
- "Download all as .zip".
- Uploads are limited to 2 pages at a time.
- Japanese OCR uses `mocr`.
- English text is set horizontally by default.
- Finished results stay in memory for the session. The old code saved them to browser storage in a form that broke the gallery after a reload.
- `MT_WEB_NONCE=None`: the server never sends its nonce to its internal worker, so the worker rejected every request. The worker port isn't published.
- **Text fitted to speech bubbles** (`manga_translator/rendering/bubble_fit.py`). Horizontal text is placed inside the speech bubble around the original text, found by color fill on the cleaned page with the edge-based detector as a backup. Each line gets the largest font size whose whole words fit, is centered and isn't stretched, and is clipped to the page. Two lines in one bubble split the space. Lines with no bubble use a slightly widened text box. Vertical text uses the old layout.
  - `MT_BUBBLE_FIT=0` switches back to the old layout.
  - `MT_BUBBLE_FIT_DEBUG=1` outlines each chosen area: green means a bubble was found, red means the fallback was used.
- The space after a comma is kept in Latin text. It's still removed before Chinese/Japanese text.
- The hyphenation dictionary is cached. It used to be fetched over HTTP every time a line was measured.

#!/bin/bash
# Usage: ./translate.sh <folder-of-japanese-pages> [output-folder]
# Translates every image in the folder to English using local Ollama (qwen3.5:9b) + GPU.
set -e
cd "$(dirname "$0")"
IN="$(realpath "$1")"; OUT="$(realpath -m "${2:-$IN-translated}")"
curl -sf localhost:11434/api/version >/dev/null || { echo "Ollama is not running. Start it with: ollama serve"; exit 1; }
.venv/bin/python -m manga_translator local --use-gpu -i "$IN" -o "$OUT" --config-file my-config.json 2>&1 | grep -E "=>|ERROR|Traceback" || true
echo "Done -> $OUT"

#!/usr/bin/env bash
# Publish the committed repo (git HEAD) as the hackathon Space: every tracked file, plus the Gradio app
# (space/app.py -> app.py) and the Space card (space/header.yml + README.md). Needs `hf auth login`.
set -euo pipefail
cd "$(dirname "$0")/.."
SPACE=${SPACE:-Neurips-2026-MLIntern-Repro/repro-2602.04896-steering-externalities}
STAGE=$(mktemp -d)
git archive HEAD | tar -x -C "$STAGE"
cp space/app.py "$STAGE/app.py"; cp space/requirements.txt "$STAGE/requirements.txt"
cat space/header.yml README.md > "$STAGE/README.md"
hf repos create "$SPACE" --type space --sdk gradio --public --exist-ok
hf upload "$SPACE" "$STAGE" . --type space --commit-message "Sync from GitHub $(git rev-parse --short HEAD)"
echo "https://huggingface.co/spaces/$SPACE"

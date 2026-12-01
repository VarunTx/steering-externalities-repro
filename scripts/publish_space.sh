#!/usr/bin/env bash
# Publish the committed repo (git HEAD) as a Hugging Face Space: every tracked file, plus a front page.
#   MODE=gradio (default): the Gradio app (space/app.py + space/report.py). Free to host in the hackathon org.
#   MODE=static: one HTML page rendered by space/build_static.py from the same data. Free on personal accounts.
# Needs `hf auth login` with a token that may create repos in the target namespace.
#   scripts/publish_space.sh                                              # Gradio app in the hackathon org
#   MODE=static SPACE=VarunTx/repro-2602.04896-steering-externalities scripts/publish_space.sh
set -euo pipefail
cd "$(dirname "$0")/.."
MODE=${MODE:-gradio}
SPACE=${SPACE:-Neurips-2026-MLIntern-Repro/repro-2602.04896-steering-externalities}
PY=${PY:-.venv/bin/python}
STAGE=$(mktemp -d)
git archive HEAD | tar -x -C "$STAGE"
if [ "$MODE" = gradio ]; then
  cp space/app.py space/report.py "$STAGE/"; cp space/requirements.txt "$STAGE/requirements.txt"
  cat space/header.yml README.md > "$STAGE/README.md"
else
  $PY space/build_static.py "$STAGE/index.html"
  sed -e 's/^sdk: gradio$/sdk: static/' -e 's/^app_file: app.py$/app_file: index.html/' -e '/^sdk_version:/d' -e '/^python_version:/d' \
      space/header.yml > "$STAGE/README.md"
  cat README.md >> "$STAGE/README.md"
fi
hf repos create "$SPACE" --type space --sdk "$MODE" --public --exist-ok
hf upload "$SPACE" "$STAGE" . --type space --commit-message "Sync from GitHub $(git rev-parse --short HEAD) ($MODE)"
echo "https://huggingface.co/spaces/$SPACE"

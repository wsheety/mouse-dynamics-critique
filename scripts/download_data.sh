#!/usr/bin/env bash
# Download the raw Balabit Mouse Dynamics Challenge dataset into data/raw/.
# The notebook runs from cached features without this, but use it to regenerate
# the 39-feature tables from scratch.
set -euo pipefail

DEST="$(cd "$(dirname "$0")/.." && pwd)/data/raw"
mkdir -p "$DEST"

if [ -d "$DEST/Mouse-Dynamics-Challenge/training_files" ]; then
  echo "Dataset already present at $DEST/Mouse-Dynamics-Challenge"
  exit 0
fi

git clone --depth 1 https://github.com/balabit/Mouse-Dynamics-Challenge.git \
  "$DEST/Mouse-Dynamics-Challenge"

echo "Raw dataset downloaded to $DEST/Mouse-Dynamics-Challenge"

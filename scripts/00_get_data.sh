#!/usr/bin/env bash
# Downloads HoF-Bench at the exact commit used in Paper A.
set -euo pipefail
COMMIT=ddc5eb84cb2d7bc95c66e1da84352036423b901f
DEST=data/raw/HoF-Bench
if [ ! -d "$DEST" ]; then
  git clone https://github.com/weareaisle/HoF-Bench "$DEST"
fi
git -C "$DEST" fetch --quiet origin
git -C "$DEST" checkout --quiet "$COMMIT"
echo "HoF-Bench is at commit: $(git -C "$DEST" rev-parse HEAD)"

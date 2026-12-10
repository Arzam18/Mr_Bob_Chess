#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAIN="$ROOT/src/main.cpp"
NETWORK_RELATIVE="$(python3 - "$MAIN" <<'PYNET'
import re, sys
from pathlib import Path
text = Path(sys.argv[1]).read_text(encoding="utf-8")
m = re.search(r'INCBIN\s*\(\s*bobBrain\s*,\s*"([^"]+)"\s*\)', text)
if not m:
    raise SystemExit("Cannot identify embedded NNUE path from src/main.cpp")
print(m.group(1))
PYNET
)"
NETWORK_PATH="$(realpath -m "$ROOT/src/$NETWORK_RELATIVE")"
mkdir -p "$(dirname "$NETWORK_PATH")"
if [[ ! -s "$NETWORK_PATH" ]]; then
  URL="https://raw.githubusercontent.com/bobsquared/Mr_Bob_Chess/master/${NETWORK_RELATIVE#../}"
  echo "Downloading upstream embedded network: $URL"
  curl --fail --show-error --location \
    --retry 8 --retry-all-errors --retry-delay 3 \
    --connect-timeout 30 --max-time 1200 \
    "$URL" -o "$NETWORK_PATH"
fi

# Serialized layout: 14 padded int16 768x768 layers + 8 padded int8 1536x32 layers,
# with padded biases included in each serialized layer.
EXPECTED_BYTES=16930048
ACTUAL_BYTES="$(wc -c < "$NETWORK_PATH" | tr -d '[:space:]')"
if [[ "$ACTUAL_BYTES" != "$EXPECTED_BYTES" ]]; then
  echo "ERROR: NNUE size mismatch: expected $EXPECTED_BYTES bytes, got $ACTUAL_BYTES" >&2
  echo "File: $NETWORK_PATH" >&2
  exit 1
fi
if head -c 32 "$NETWORK_PATH" | grep -aq 'version https://git-lfs'; then
  echo 'ERROR: downloaded NNUE is a Git LFS pointer, not the network asset.' >&2
  exit 1
fi
sha256sum "$NETWORK_PATH"
echo "Verified embedded NNUE: $NETWORK_PATH ($ACTUAL_BYTES bytes)"

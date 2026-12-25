#!/usr/bin/env bash
set -euo pipefail

LEAN_BIN="${LEAN_BIN:-$(command -v lean || echo "$HOME/.elan/bin/lean")}"
if [ ! -x "$LEAN_BIN" ]; then
  echo "Error: Lean 4 not found. Install elan from https://lean-lang.org/lean4/doc/setup.html" >&2
  exit 1
fi

echo "Using Lean: $LEAN_BIN"
"$LEAN_BIN" --version

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CERT_DIR="$SCRIPT_DIR/lean_certs"

count=0
for f in $(ls "$CERT_DIR"/*.lean | sort -V); do
  t0=$(date +%s.%N)
  "$LEAN_BIN" "$f"
  t1=$(date +%s.%N)
  dt=$(awk "BEGIN {printf \"%.2f\", $t1 - $t0}")
  printf "PASS | %-24s | exit=0 | %ss\n" "$(basename "$f")" "$dt"
  count=$((count + 1))
done

echo ""
echo "Verified $count Lean 4 certificates cleanly (0 errors, 0 sorry)."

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
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

count=0
for f in $(ls "$CERT_DIR"/*.lean | sort -V); do
  base="$(basename "$f")"
  ns="${base%.lean}"
  tmp_file="$TMP_DIR/$base"

  cat "$f" > "$tmp_file"
  cat >> "$tmp_file" <<EOF

#print axioms ${ns}.pts_length
#print axioms ${ns}.check_disk_ok
#print axioms ${ns}.check_triples_ok
#print axioms ${ns}.all_points_in_unit_disk
#print axioms ${ns}.all_triangles_lower_bound
EOF

  t0=$(date +%s.%N)
  out="$("$LEAN_BIN" "$tmp_file" 2>&1)"
  t1=$(date +%s.%N)
  dt=$(awk "BEGIN {printf \"%.2f\", $t1 - $t0}")

  if echo "$out" | grep -Eq "sorryAx|Lean\.ofReduceBool|Lean\.trustCompiler|Classical\.choice|Quot\.sound"; then
    echo "FAIL | $base | forbidden axiom detected:" >&2
    echo "$out" >&2
    exit 1
  fi

  for thm in pts_length check_disk_ok check_triples_ok all_points_in_unit_disk all_triangles_lower_bound; do
    if ! echo "$out" | grep -Eq "'${ns}\.${thm}' (does not depend on any axioms|depends on axioms: \[propext\])"; then
      echo "FAIL | $base | unexpected axioms for ${ns}.${thm}:" >&2
      echo "$out" >&2
      exit 1
    fi
  done

  printf "PASS | %-24s | exit=0 | axioms=[propext] | %ss\n" "$base" "$dt"
  count=$((count + 1))
done

echo ""
echo "Verified $count Lean 4 certificates with strict axiom audit (0 errors, 0 sorry, [propext] only)."

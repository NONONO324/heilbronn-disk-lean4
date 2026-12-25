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

# Manifest check: require exactly HeilbronnDiskN14.lean .. HeilbronnDiskN30.lean (17 files)
shopt -s nullglob
actual_files=("$CERT_DIR"/*.lean)
shopt -u nullglob

if [ "${#actual_files[@]}" -ne 17 ]; then
  echo "FAIL | Expected exactly 17 .lean certificates (n=14..30) in $CERT_DIR; found ${#actual_files[@]}." >&2
  exit 1
fi

for n in 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30; do
  if [ ! -f "$CERT_DIR/HeilbronnDiskN${n}.lean" ]; then
    echo "FAIL | Missing required certificate: $CERT_DIR/HeilbronnDiskN${n}.lean" >&2
    exit 1
  fi
done

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

strip_comments() {
  # Remove Lean nested block comments /- ... -/ and line comments -- ... portably via awk
  awk '
    BEGIN { depth = 0 }
    {
      line = $0
      out = ""
      while (length(line) > 0) {
        if (depth > 0) {
          ib = index(line, "/-")
          ie = index(line, "-/")
          if (ib > 0 && (ie == 0 || ib < ie)) {
            depth++
            line = substr(line, ib + 2)
          } else if (ie > 0) {
            depth--
            line = substr(line, ie + 2)
          } else {
            line = ""
          }
        } else {
          ib = index(line, "/-")
          il = index(line, "--")
          if (ib > 0 && (il == 0 || ib < il)) {
            out = out substr(line, 1, ib - 1)
            line = substr(line, ib + 2)
            depth = 1
          } else if (il > 0) {
            out = out substr(line, 1, il - 1)
            line = ""
          } else {
            out = out line
            line = ""
          }
        }
      }
      print out
    }
    END { if (depth != 0) exit 2 }
  ' "$1"
}

extract_b_literal() {
  # Strictly validate canonical header (rejects expressions such as `def B : Nat := X / X`)
  awk -v ns="$1" '
    { buf = buf " " $0 }
    END {
      gsub(/[[:space:]]+/, " ", buf)
      sub(/^ /, "", buf)
      prefix = "namespace " ns " def S : Int := 1000000000000 def S2 : Int := S * S def B : Nat := "
      if (index(buf, prefix) != 1) exit 1
      rest = substr(buf, length(prefix) + 1)
      if (match(rest, /^[0-9]+ def pts : List \(Int × Int\) := \[/)) {
        b = rest
        sub(/ .*/, "", b)
        if (b == "0") exit 1
        print b
        exit 0
      }
      exit 1
    }
  '
}

count=0
total_start=$SECONDS

for n in 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30; do
  base="HeilbronnDiskN${n}.lean"
  f="$CERT_DIR/$base"
  ns="HeilbronnDiskN${n}"
  tmp_file="$TMP_DIR/$base"

  # Static source screening (outside comments; POSIX ERE without non-portable \b)
  stripped="$(strip_comments "$f")"
  if printf '%s\n' "$stripped" | grep -Eq '(^|[^A-Za-z0-9_])(sorry|axiom|native_decide|unsafe|partial|extern|implemented_by)([^A-Za-z0-9_]|$)|#(eval|print|check|reduce)([^A-Za-z0-9_]|$)'; then
    echo "FAIL | $base | forbidden keyword or command in source" >&2
    exit 1
  fi

  if ! b_lit="$(printf '%s\n' "$stripped" | extract_b_literal "$ns")"; then
    echo "FAIL | $base | non-canonical or non-literal S/S2/B header" >&2
    exit 1
  fi

  cat "$f" > "$tmp_file"
  cat >> "$tmp_file" <<EOF

example : ${ns}.S = 1000000000000 := by decide
example : ${ns}.S2 = 1000000000000000000000000 := by decide
example : ${ns}.B = ${b_lit} := by decide
example : 0 < ${ns}.B := by decide
#print axioms ${ns}.pts_length
#print axioms ${ns}.check_disk_ok
#print axioms ${ns}.check_triples_ok
#print axioms ${ns}.all_points_in_unit_disk
#print axioms ${ns}.all_triangles_lower_bound
EOF

  t0=$SECONDS
  set +e
  raw_out="$("$LEAN_BIN" "$tmp_file" 2>&1)"
  rc=$?
  set -e
  dt=$((SECONDS - t0))

  if [ "$rc" -ne 0 ]; then
    echo "FAIL | $base | lean exited with code $rc:" >&2
    printf '%s\n' "$raw_out" >&2
    exit 1
  fi

  # Normalize CR and drop blank lines; require EXACTLY the 5 expected axiom lines
  lines=()
  while IFS= read -r line; do
    line="${line%$'\r'}"
    if [ -n "$line" ]; then
      lines+=("$line")
    fi
  done <<< "$raw_out"

  e0="'${ns}.pts_length' does not depend on any axioms"
  e1="'${ns}.check_disk_ok' does not depend on any axioms"
  e2="'${ns}.check_triples_ok' does not depend on any axioms"
  e3a="'${ns}.all_points_in_unit_disk' depends on axioms: [propext]"
  e3b="'${ns}.all_points_in_unit_disk' does not depend on any axioms"
  e4a="'${ns}.all_triangles_lower_bound' depends on axioms: [propext]"
  e4b="'${ns}.all_triangles_lower_bound' does not depend on any axioms"

  ok=1
  if [ "${#lines[@]}" -ne 5 ]; then
    ok=0
  elif [ "${lines[0]}" != "$e0" ] || [ "${lines[1]}" != "$e1" ] || [ "${lines[2]}" != "$e2" ]; then
    ok=0
  elif [ "${lines[3]}" != "$e3a" ] && [ "${lines[3]}" != "$e3b" ]; then
    ok=0
  elif [ "${lines[4]}" != "$e4a" ] && [ "${lines[4]}" != "$e4b" ]; then
    ok=0
  fi

  if [ "$ok" -ne 1 ]; then
    echo "FAIL | $base | unexpected Lean output (${#lines[@]} lines):" >&2
    printf '%s\n' "$raw_out" >&2
    exit 1
  fi

  printf "PASS | %-24s | exit=0 | axioms=[propext] | %ds\n" "$base" "$dt"
  count=$((count + 1))
done

total_dt=$((SECONDS - total_start))
echo ""
echo "Verified $count Lean 4 certificates with strict manifest, literal B/S check & exact axiom audit in ${total_dt}s (0 errors, 0 sorry, [propext] only)."

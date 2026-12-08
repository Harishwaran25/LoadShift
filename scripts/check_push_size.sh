#!/usr/bin/env bash
# Dry-run: flag any staged/tracked file >= 50MB.
set -euo pipefail
cd "$(dirname "$0")/.."
if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "Not a git repo yet. Run: git init && git add -A"
  exit 1
fi
echo "=== Checking staged+tracked candidate sizes ==="
big=0
total=0
count=0
while IFS= read -r f; do
  [ -f "$f" ] || continue
  size=$(stat -c%s "$f")
  total=$((total + size))
  count=$((count + 1))
  if [ "$size" -ge $((50*1024*1024)) ]; then
    echo "BIG $(numfmt --to=iec --suffix=B "$size")  $f"
    big=1
  fi
done < <(git ls-files -c --others --exclude-standard; git diff --cached --name-only --diff-filter=A)
echo "File count: $count"
echo "Approx total: $(numfmt --to=iec --suffix=B "$total")"
if [ "$big" -eq 1 ]; then echo "FAIL: >=50MB files present"; exit 2; fi
echo "OK: no file >= 50MB."

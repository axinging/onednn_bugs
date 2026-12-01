#!/bin/bash
# Locate WHICH shape (M, K, N) fails for oneDNN issue #6440, using only benchdnn (nothing to compile).
#
# Usage:  BENCHDNN=./build/tests/benchdnn/benchdnn ./scan_benchdnn.sh
# Use the same environment as for your earlier benchdnn runs (LD_LIBRARY_PATH, OCL_ICD_VENDORS, ...).
# Output: scan_benchdnn_summary.txt (please attach) and mismatch_512x512x512.csv.
# Run time: a few minutes (about 250 small benchdnn runs). Set QUICK=1 for a shorter run.
#
# Notation: ok = PASSED, F<n> = FAILED with n wrong elements (as counted by benchdnn),
#           ERR = benchdnn printed neither PASSED nor FAILED (crash, timeout, unsupported shape).
# mismatch_512x512x512.csv is written only if that shape has wrong elements.
set -u
B=${BENCHDNN:-./build/tests/benchdnn/benchdnn}
OUT=scan_benchdnn_summary.txt
TMP=$(mktemp -d)
QUICK=${QUICK:-0}
ENGINE=${ENGINE:-gpu}            # e.g. ENGINE=gpu:1 to select another GPU
if [ ! -x "$B" ]; then
  echo "benchdnn not found or not executable: $B"
  echo "Set BENCHDNN=<path to>/build/tests/benchdnn/benchdnn"
  exit 1
fi
TO=""; command -v timeout >/dev/null 2>&1 && TO="timeout 300"   # per-run limit, 300 s

bd() { $TO $B --matmul --engine=$ENGINE --mode=C --dt=f16 --stag=ab --wtag=ba --dtag=ab "${1}x${2}:${2}x${3}" 2>&1; }

# cell M K N -> "ok", "F<errors>" or "ERR"
cell() {
  local out e
  out=$(bd "$@")
  if echo "$out" | grep -q "^0:PASSED"; then echo ok
  elif echo "$out" | grep -q "^0:FAILED"; then
    e=$(echo "$out" | grep -m1 -o "errors:[0-9]*" | cut -d: -f2); echo "F${e:-?}"
  else echo ERR; fi
}
fails() { [[ $(cell "$@") == F* ]]; }

# sweep NAME "template with X" values... : one line "X=value:result" per value
sweep() {
  local name=$1 tpl=$2; shift 2
  local line="" x r args
  for x in "$@"; do
    args=${tpl//X/$x}; r=$(cell $args); line="$line  $x:$r"
  done
  echo "  $name"; echo "   $line"
}

# bisect over multiples of 16: largest passing value and smallest failing value
bisect() {
  local name=$1 tpl=$2 lo=$3 hi=$4 mid
  if fails ${tpl//X/$lo}; then echo "  $name : already fails at $lo"; return; fi
  if ! fails ${tpl//X/$hi}; then echo "  $name : no failure up to $hi"; return; fi
  while [ $((hi - lo)) -gt 16 ]; do
    mid=$(( (lo + hi) / 2 / 16 * 16 ))
    [ "$mid" -le "$lo" ] && break
    if fails ${tpl//X/$mid}; then hi=$mid; else lo=$mid; fi
  done
  echo "  $name : largest passing=$lo, smallest failing=$hi"
}

# grid K : table of M (rows) x N (columns) at the given K
grid() {
  local K=$1 M N line
  shift
  printf "  K=%s (rows: M, columns: N)\n" "$K"
  printf "   %8s" ""; for N in "$@"; do printf " %8s" "N=$N"; done; echo
  for M in "$@"; do
    line=$(printf "   %8s" "M=$M")
    for N in "$@"; do line="$line $(printf '%8s' "$(cell $M $K $N)")"; done
    echo "$line"
  done
}

# detail M K N [csv] : full set of wrong elements with -v99 (every element is printed)
detail() {
  local M=$1 K=$2 N=$3 CSV=${4:-} summary h=none
  rm -f "$TMP/pos.txt"
  summary=$($TO $B -v99 --matmul --engine=$ENGINE --mode=C --dt=f16 --stag=ab --wtag=ba --dtag=ab \
      ${M}x${K}:${K}x${N} 2>&1 | awk -v pos="$TMP/pos.txt" '
    /^[0-9]+:(PASSED|FAILED)/ { if (res == "") { res = $0; sub(/ \(.*/, "", res);
        if (match($0, /errors:[0-9]+/)) res = res " " substr($0, RSTART, RLENGTH) } }
    /\]\[DST\]\[[0-9]+:[0-9]+\]/ {
      d = ""; for (i = 1; i <= NF; i++) if ($i == "diff:") { d = $(i + 1); break }
      if (d == "" || d == "0") next
      match($0, /\]\[DST\]\[[0-9]+:[0-9]+\]/); rc = substr($0, RSTART + 7, RLENGTH - 8)
      split(rc, a, ":"); r = a[1] + 0; c = a[2] + 0
      for (i = 1; i <= NF; i++) { if ($i == "exp:") ex = $(i + 1); if ($i == "got:") go = $(i + 1) }
      print r "," c "," ex "," go >> pos
      n++; col[c]++; if (minr == "" || r < minr) minr = r; if (maxr == "" || r > maxr) maxr = r
      if (go ~ /inf|nan/) ninf++
    }
    END {
      if (res == "") res = "NO-RESULT-LINE"
      printf "%s | wrong elements=%d (non-finite=%d)", res, n, ninf
      if (n > 0) { printf " | rows %d..%d | top columns:", minr, maxr
        for (k = 0; k < 6; k++) { best = -1; bc = ""
          for (c in col) if (col[c] > best) { best = col[c]; bc = c }
          if (bc == "") break; printf " %s(x%d)", bc, best; delete col[bc] } }
    }')
  if [ -s "$TMP/pos.txt" ]; then
    h=$(cut -d, -f1,2 "$TMP/pos.txt" | sort | md5sum | cut -c1-8)
    if [ -n "$CSV" ]; then { echo "row,col,expected,got"; cat "$TMP/pos.txt"; } > "$CSV"; fi
  fi
  rm -f "$TMP/pos.txt"
  echo "$summary | wrong_set_hash=$h"
}

{
echo "# scan_benchdnn, $(date -u +%FT%TZ), kernel $(uname -r)"
echo "# dmesg xe/guc lines (needs permission, may be empty):"
(dmesg 2>/dev/null | grep -iE "xe .*(guc|huc|firmware|error|hang|reset|timeout)" | tail -n 10) || true
echo
echo "## 1) The original benchdnn shapes (M K N)"
for s in "64 64 64" "256 256 256" "512 512 512" "1024 1024 1024" "40 2048 8192" "128 4096 4096" "1 2048 8192"; do
  echo "  $s : $(cell $s)"
done
echo
echo "## 2) One dimension at a time (the other two fixed)"
sweep "vary K, M=N=512"  "512 X 512"  16 32 64 96 128 192 256 320 384 448 512 640 768 1024 2048 4096
sweep "vary N, M=K=512"  "512 512 X"  16 32 64 96 128 192 256 320 384 448 512 640 768 1024 2048 4096
sweep "vary M, N=K=512"  "X 512 512"  1 2 4 8 16 32 64 128 192 256 320 384 448 512 640 768 1024 2048
sweep "vary K, M=N=64"   "64 X 64"    64 256 512 1024 2048 4096 8192
sweep "vary K, M=N=128"  "128 X 128"  64 256 512 1024 2048 4096 8192
sweep "vary K, M=N=1024" "1024 X 1024" 64 256 512 1024 2048
sweep "vary N, M=1, K=2048" "1 2048 X" 256 512 1024 2048 4096 8192
echo
echo "## 3) Largest passing / smallest failing value (bisection, multiples of 16)"
bisect "K, M=N=64"     "64 X 64"      16 8192
bisect "K, M=N=512"    "512 X 512"    16 4096
bisect "K, M=N=1024"   "1024 X 1024"  16 4096
bisect "N, M=512 K=64"   "512 64 X"   16 4096
bisect "N, M=512 K=512"  "512 512 X"  16 4096
bisect "N, M=512 K=2048" "512 2048 X" 16 4096
bisect "M, N=512 K=64"   "X 64 512"   16 4096
bisect "M, N=512 K=512"  "X 512 512"  16 4096
bisect "M, N=512 K=2048" "X 2048 512" 16 4096
echo
echo "## 4) M x N tables"
grid 512  64 128 256 512 1024
if [ "$QUICK" != 1 ]; then grid 2048 64 128 256 512 1024; fi
echo
echo "## 5) Sizes that are not multiples of 16 (tail handling)"
sweep "square" "X X X" 17 31 33 63 65 100 255 257 500 513 1000 1023
echo
echo "## 6) Full set of wrong elements (-v99), failing shapes"
for s in "512 512 512" "1024 1024 1024" "40 2048 8192" "128 4096 4096" "1 2048 8192"; do
  set -- $s
  csv=""; [ "$1 $2 $3" = "512 512 512" ] && csv=mismatch_512x512x512.csv
  echo "  M=$1 K=$2 N=$3 : $(detail $1 $2 $3 $csv)"
done
echo
echo "## 7) 512x512x512 repeated 10 times: is the set of wrong (row,col) the same every time?"
for i in $(seq 10); do echo "  run $i : $(detail 512 512 512)"; done
} 2>&1 | tee "$OUT"
rm -rf "$TMP"

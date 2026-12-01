# oneDNN issue #6440: which shape (M, K, N) fails?

Goal: find out exactly for which M, K and N the f16 matmul gives wrong results on your GPU, and where the wrong elements are. Everything is based on the benchdnn you already built; nothing has to be installed or compiled, and it changes nothing on your system.

## Step: `scan_benchdnn.sh`
Uses only your existing benchdnn. About 250 small runs; run time is a few minutes.

```sh
chmod +x scan_benchdnn.sh
# same environment as for your earlier benchdnn runs (LD_LIBRARY_PATH, OCL_ICD_VENDORS, ...)
BENCHDNN=<path to>/build/tests/benchdnn/benchdnn ./scan_benchdnn.sh
```

It writes `scan_benchdnn_summary.txt` and `mismatch_512x512x512.csv` in the current directory. Please attach `scan_benchdnn_summary.txt` (and `mismatch_512x512x512.csv` if it was created; it is written only when that shape has wrong elements). 
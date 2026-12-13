#!/bin/bash
# F8 arm launcher: one B580 instance on card 1, port 8111, vision on CPU.
# Started with setsid so the harness's process-group signal does not reach it.
set -e
A=/mnt/500GB/AI/Strata/docs/bench-results/2026-12-13-sycl-b580-vision-cpu/artifacts
cd /mnt/500GB/AI/Strata/terminal
if ss -tln 2>/dev/null | grep -q ':8111 '; then echo "port 8111 busy" >&2; exit 3; fi
if pgrep -f 'build-sycl-q4lite/strata --serve' >/dev/null; then echo "SYCL engine already running" >&2; exit 3; fi
rm -f /mnt/500GB/AI/Strata/terminal/strata-qwen4-q6-intel-1.log
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
echo "[launch] $(date -Is) LD_LIBRARY_PATH set: ${LD_LIBRARY_PATH:+yes}"
exec .venv/bin/python serve/server.py --engine strata --config strata-qwen4-q6-intel-1.json --port 8111

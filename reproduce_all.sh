#!/bin/sh
set -eu
DIR="$(cd "$(dirname "$0")" && pwd)"
OMP_NUM_THREADS=1 exec python3 -B "$DIR/verify_all.py" "$@"

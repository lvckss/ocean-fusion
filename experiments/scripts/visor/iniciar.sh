#!/bin/sh
set -eu
VISOR_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python3 "$VISOR_DIR/server.py" "$@"

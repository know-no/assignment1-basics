#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: bash hope/package.sh NEW_DIRECTORY" >&2
    exit 2
fi
dst=$1
src=$(cd "$(dirname "$0")/.." && pwd)
mkdir -- "$dst"
mkdir -p "$dst/cs336_basics" "$dst/tests/fixtures"
cp "$src"/cs336_basics/*.py "$dst/cs336_basics/"
cp "$src"/tests/fixtures/gpt2_{vocab.json,merges.txt} "$dst/tests/fixtures/"
cp "$src/hope/start.sh" "$dst/"
python3 - "$src/hope/TinyPretrain.hope" "$dst/TinyPretrain.hope" <<'PY'
import configparser
import os
import secrets
import sys

template, output = sys.argv[1:]
config = configparser.ConfigParser(interpolation=None)
config.optionxform = str
with open(template, encoding="utf-8") as source:
    config.read_file(source)
worker = config["others"]
worker["afo.role.worker.env.INIT_SCRIPT_SSHD_ENABLED"] = "true"
worker["afo.role.worker.env.INIT_SCRIPT_SSHD_PROT"] = "8022"
worker["afo.role.worker.env.INIT_SCRIPT_SSHD_PASSWORD"] = secrets.token_urlsafe(32)
fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
with os.fdopen(fd, "w", encoding="utf-8") as target:
    config.write(target)
PY

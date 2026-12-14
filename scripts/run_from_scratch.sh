#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-$(pwd)}"
python "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run.py" full --project-root "$ROOT" --from-scratch

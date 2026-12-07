#!/bin/bash
cd "$(dirname "$0")" || exit 1
echo "Evaluating all saved sessions"
bash ./_run.sh --evaluate

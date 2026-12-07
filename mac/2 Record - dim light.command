#!/bin/bash
cd "$(dirname "$0")" || exit 1
echo "Recording session: dim light"
bash ./_run.sh --setup --condition "dim light"

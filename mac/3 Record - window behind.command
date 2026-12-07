#!/bin/bash
cd "$(dirname "$0")" || exit 1
echo "Recording session: window behind"
bash ./_run.sh --setup --condition "window behind"

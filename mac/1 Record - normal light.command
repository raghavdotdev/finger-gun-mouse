#!/bin/bash
cd "$(dirname "$0")" || exit 1
echo "Recording session: normal room light"
bash ./_run.sh --setup --condition "normal room light"

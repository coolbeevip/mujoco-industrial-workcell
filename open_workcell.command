#!/bin/zsh
set -eu
cd "${0:A:h}"
for launcher in .venv/bin/mjpython "${commands[mjpython]:-}"; do
    if [[ -x "$launcher" && -f "$launcher" ]]; then
        exec "$launcher" teleop.py --vision --seed 104
    fi
done
echo "Install the Python 3.12 environment from README.md first." >&2
exit 1

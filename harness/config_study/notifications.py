"""Local macOS operator alerts, invoked outside measured acquisition windows."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

SCRIPT = """on run argv
    display notification (item 2 of argv) with title (item 1 of argv)
end run"""


def notify_operator(message, title="Mac benchmark needs attention", chimes=3):
    """Best-effort banner and explicit sound playback; never alters volume/DND."""
    if sys.platform != "darwin":
        return {"supported": False, "reason": "Local macOS notification only"}

    def invoke(command):
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=15)
            return {"returncode": result.returncode, "stderr": result.stderr.strip()}
        except (OSError, subprocess.TimeoutExpired) as error:
            return {"returncode": None, "error": str(error)}

    banner = invoke(["/usr/bin/osascript", "-e", SCRIPT, title, message])
    sounds = []
    for index in range(chimes):
        if index:
            time.sleep(0.35)
        sounds.append(invoke(["/usr/bin/afplay", "/System/Library/Sounds/Glass.aiff"]))
    return {
        "supported": True,
        "epoch": time.time(),
        "title": title,
        "message": message,
        "banner": banner,
        "sound_playback": sounds,
        "note": "Command success does not confirm human receipt; macOS notification settings, audio routing and mute still apply.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--title", default="Mac benchmark needs attention")
    parser.add_argument("--message", required=True)
    args = parser.parse_args()
    result = notify_operator(args.message, args.title)
    print(json.dumps(result, indent=2))
    return 0 if result.get("supported") else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Import a local .pez via the Android system file provider. No root or account needed."""

import argparse
import re
import secrets
import subprocess
import time
from pathlib import Path


def import_file(serial, path):
    if path.suffix.lower() != ".pez" or not path.is_file():
        raise ValueError("Choose a Phira .pez archive")

    def call(*args):
        return subprocess.check_output(["adb", "-s", serial, *args], text=True, timeout=30)

    name = f"pm-{secrets.token_hex(6)}.pez"
    dest = f"/sdcard/Download/{name}"
    call("push", str(path), dest)
    call(
        "shell",
        "am",
        "broadcast",
        "-a",
        "android.intent.action.MEDIA_SCANNER_SCAN_FILE",
        "-d",
        "file://" + dest,
    )
    for _ in range(20):
        info = call(
            "shell",
            f"""content query --uri content://media/external/file --projection _id --where "_display_name='{name}'" """,
        )
        m = re.search(r"_id=(\d+)", info)
        if m:
            break
        time.sleep(0.2)
    else:
        raise RuntimeError(f"Open {dest} manually with Phira. The media provider did not index it.")
    uri = "content://media/external/file/" + m[1]
    return call(
        "shell",
        "am",
        "start",
        "-a",
        "android.intent.action.VIEW",
        "-t",
        "application/octet-stream",
        "-d",
        uri,
        "--grant-read-uri-permission",
        "-n",
        "org.flos.phira/.ImportActivity",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--serial", required=True)
    p.add_argument("chart", type=Path)
    a = p.parse_args()
    print(import_file(a.serial, a.chart))

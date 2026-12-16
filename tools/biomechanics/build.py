"""Build the identical, import-free WebAssembly hand solver for Python and browsers."""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "phiramind/models/hand.wasm"


def main():
    command = [
        sys.executable,
        "-m",
        "ziglang",
        "c++",
        "-target",
        "wasm32-wasi",
        "-std=c++17",
        "-mexec-model=reactor",
        "-O3",
        "-ffp-contract=off",
        "-fno-rtti",
        "-fno-exceptions",
        "-Wl,--strip-all",
        "-Wall",
        "-Wextra",
        "hand.cpp",
        "-o",
        str(OUT),
    ]
    subprocess.run(command, cwd=HERE, check=True)
    OUT.chmod(0o644)
    print(OUT.name, OUT.stat().st_size)


if __name__ == "__main__":
    main()

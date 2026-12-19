"""Compile the C++17 acceleration extension `cs336_data/_cpp_accel*.so` in-place."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
import sysconfig
from pathlib import Path


def build() -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    src = repo_root / "cs336_data" / "cpp" / "_cpp_accel.cpp"
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    out = repo_root / "cs336_data" / f"_cpp_accel{ext_suffix}"
    include_dir = sysconfig.get_paths()["include"]

    cxx = os.environ.get("CXX", "c++" if platform.system() == "Darwin" else "g++")
    cmd = [
        cxx,
        "-O3",
        "-std=c++17",
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-Wno-unused-function",
        f"-I{include_dir}",
        str(src),
        "-o",
        str(out),
    ]

    if platform.system() == "Darwin":
        cmd.extend(["-bundle", "-undefined", "dynamic_lookup"])
        if platform.machine() == "arm64":
            cmd.append("-mcpu=native")
        else:
            cmd.append("-march=native")
    else:
        cmd.extend(["-shared", "-march=native", "-mtune=native"])

    print("Building:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    print(f"Successfully built {out} ({out.stat().st_size:,} bytes)", flush=True)
    return out


if __name__ == "__main__":
    build()

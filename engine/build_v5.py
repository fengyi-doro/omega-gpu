"""Build the v5 Windows playing binary with the pinned v4 toolchain."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys

from cpu_guard import restrict

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = HERE / "src"
ENGINE = SRC / "engine"
RAPFI = SRC / "rapfi"
OV = ROOT / "gpu_hybrid/.venv/Lib/site-packages/openvino"
BIN = HERE / "bin"
BUILD = HERE / "build"
EXE = BIN / "pbrain-omega-gpu-v5.exe"
FLAGS = ["-std=c++20", "-O3", "-DNDEBUG", "-g0", "-march=x86_64_v3",
         "-mavx2", "-mbmi2", "-mfma", "-DUSE_SSE", "-DUSE_AVX2", "-DOMEGA_F68_ARM=2"]
INCLUDES = [ENGINE, SRC/"v2", SRC/"v2/tactics", RAPFI, RAPFI/"external/lz4/include", OV/"include"]


def sha(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(file, obj):
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(obj, indent=2, ensure_ascii=False)+"\n", encoding="utf8")


def native(args):
    cmd = [sys.executable, "-m", "ziglang", "c++", *map(str, args)]
    subprocess.run(cmd, cwd=BUILD, check=True)
    return cmd


def prepare():
    limits = restrict()
    BUILD.mkdir(exist_ok=True)
    os.environ["ZIG_LOCAL_CACHE_DIR"] = str(BUILD/"zig-local")
    os.environ["ZIG_GLOBAL_CACHE_DIR"] = str(BUILD/"zig-global")
    return limits


def compile_unit(unit, obj, extra=()):
    return native([*FLAGS, *extra, *["-I"+str(d) for d in INCLUDES], "-c", unit, "-o", obj])


def link(objects, exe):
    return native(["-g0", *objects, OV/"libs/openvino_c.lib", "-o", exe])


def main():
    limits = prepare()
    base = json.loads((HERE/"base_lock.json").read_bytes())
    if importlib.metadata.version("ziglang") != "0.14.1":
        raise RuntimeError("use the frozen Zig 0.14.1 compiler")
    for file, h in ((BIN/"mix62.dll", base["mix62"]), (BIN/"b24_rotary.onnx", base["model"]),
                    (BIN/"cpu/pbrain-rapfi-plus-v4.exe", base["shield"])):
        if sha(file) != h: raise ValueError(file)
    units = [ENGINE/name for name in ("protocol.cpp", "search.cpp", "shield.cpp", "solver_bridge.cpp")]
    units.append(RAPFI/"search/ab/rzone.cpp")
    commands, objects = [], []
    for unit in units:
        obj = BUILD/(unit.stem+".o")
        print("compile", unit.name, flush=True)
        commands.append(compile_unit(unit, obj))
        objects.append(obj)
    # OpenVINO uses the dynamically linked x64 Visual C++ runtime.
    for name in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
        if not (BIN/name).is_file():
            shutil.copy2(Path(os.environ["SystemRoot"])/"System32"/name, BIN/name)
    staged = BUILD/EXE.name
    commands.append(link(objects, staged))
    staged.replace(EXE)
    runtime = [p for p in BIN.iterdir() if p.is_file() and p.suffix.lower() in (".exe",".dll",".onnx",".cfg")]
    runtime += [p for p in (BIN/"cpu").iterdir() if p.is_file()]
    save(HERE/"build_manifest.json", dict(
        base=base["freeze"], compiler="Zig "+importlib.metadata.version("ziglang"),
        placement=limits, flags=FLAGS, commands=commands, binary=sha(EXE),
        compiler_sha256=sha(Path(importlib.metadata.distribution("ziglang").locate_file("ziglang/zig.exe"))),
        objects={p.name: sha(p) for p in objects},
        sources={p.relative_to(SRC).as_posix(): sha(p) for p in sorted(SRC.rglob("*")) if p.is_file()},
        runtime={p.relative_to(BIN).as_posix(): sha(p) for p in sorted(runtime)},
        openvino_import_lib=sha(OV/"libs/openvino_c.lib")))
    print(EXE, sha(EXE), flush=True)


if __name__ == "__main__":
    main()

"""Native (MSVC/GCC + nvcc) build helper for the MoE tiered-cache kernels.

The repository ships two optional native accelerators:

``cpu_w4a16`` (``.dll`` on Windows, ``.so`` on Linux)
    AVX2 + OpenMP W4A16 (group_size=32) SwiGLU experts for the pinned L2
    arena.  Built with ``cl.exe /O2 /openmp /arch:AVX2`` on Windows or
    ``g++ -O3 -shared -fPIC -fopenmp -mavx2 -mfma`` on Linux.

``cuda_w4a16`` (``.dll`` on Windows, ``.so`` on Linux)
    Fused CUDA int4 GEMV SwiGLU kernel (no BF16 weight materialisation).
    Built with ``nvcc -arch=sm_120 -cudart static``.

Both are plain C-ABI shared libraries loaded with :mod:`ctypes`; they do not
depend on the PyTorch extension ABI, so a PyTorch/CUDA upgrade cannot
invalidate them.  Build artifacts live in ``moe_cache/_native`` and are keyed
by a hash of source + flags, so repeated runs load instantly with no
compilation.

``cl.exe`` is not on the default PATH on this machine.  The helper loads the
``PATH`` / ``INCLUDE`` / ``LIB`` environment written by ``vcvars64.bat`` into a
clean copy of ``os.environ`` (never mutating the caller's process), and falls
back to invoking the compiler through ``cmd /c call vcvars64.bat && ...`` if
that environment cannot be parsed.

CLI
---
    python -m moe_cache.native_build --cpu --cuda
    python -m moe_cache.native_build --check
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent
CSRC = ROOT / "csrc"
NATIVE_DIR = Path(os.environ.get("MOE_NATIVE_DIR", ROOT / "_native"))

CPU_SRC = CSRC / "cpu_w4a16.cpp"
CUDA_SRC = CSRC / "cuda_w4a16.cu"
CONV_SRC = CSRC / "cuda_conv1d.cu"

# Registry of every optional native target: name -> (source, compiler family).
# ``targets`` is kept as a public alias so callers can discover the full set.
_SOURCES: Dict[str, tuple] = {
    "cpu_w4a16": (CPU_SRC, "cl"),
    "cuda_w4a16": (CUDA_SRC, "nvcc"),
    "cuda_conv1d": (CONV_SRC, "nvcc"),
}
targets = _SOURCES

_IS_WIN = sys.platform == "win32"
_EXT = ".dll" if _IS_WIN else ".so"

CPU_FLAGS = (
    ["/nologo", "/LD", "/O2", "/openmp", "/arch:AVX2", "/EHsc", "/std:c++17"]
    if _IS_WIN
    else ["-O3", "-shared", "-fPIC", "-fopenmp", "-mavx2", "-mfma", "-std=c++17"]
)
def detect_cuda_arch() -> str:
    """Resolve the NVCC ``sm_XX`` target from env or the active CUDA device."""

    override = os.environ.get("MOE_NATIVE_CUDA_ARCH")
    if override and override.strip():
        return override.strip()
    nvsmi = shutil.which("nvidia-smi")
    if nvsmi:
        try:
            proc = subprocess.run(
                [nvsmi, "--query-gpu=compute_cap", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    cap = line.strip()
                    if "." in cap:
                        major, minor = cap.split(".", 1)
                        if major.isdigit() and minor.isdigit():
                            return f"sm_{int(major)}{int(minor)}"
        except Exception:
            pass
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and torch_mod.cuda.is_available():
        try:
            major, minor = torch_mod.cuda.get_device_capability(0)
            return f"sm_{int(major)}{int(minor)}"
        except Exception:
            pass
    return "sm_120"


CUDA_ARCH = detect_cuda_arch()
CUDA_FLAGS = (
    [
        "-O3",
        "-std=c++17",
        "-shared",
        f"-arch={CUDA_ARCH}",
        "-cudart",
        "static",
        "-Xcompiler",
        "/O2 /MD /EHsc",
    ]
    if _IS_WIN
    else [
        "-O3",
        "-std=c++17",
        "-shared",
        f"-arch={CUDA_ARCH}",
        "-cudart",
        "static",
        "-Xcompiler",
        "-fPIC,-O3",
    ]
)

_VCVARS_CANDIDATES = (
    Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
    Path(r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
    Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"),
    Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"),
)

_VC_ENV: Optional[Dict[str, str]] = None
_VC_ENV_ERROR: Optional[str] = None


# ---------------------------------------------------------------------------
# environment discovery
# ---------------------------------------------------------------------------
def find_vcvars() -> Optional[Path]:
    """Return the vcvars64.bat path, honouring ``VCVARS64``/``VCVARS``."""
    for key in ("VCVARS64", "VCVARS"):
        value = os.environ.get(key)
        if value and Path(value).is_file():
            return Path(value)
    for candidate in _VCVARS_CANDIDATES:
        if candidate.is_file():
            return candidate
    # vswhere fallback (any VS 2022 install with the C++ workload).
    vswhere = Path(
        r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
    )
    if vswhere.is_file():
        try:
            out = subprocess.run(
                [
                    str(vswhere),
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            ).stdout.strip()
            if out:
                bat = Path(out) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                if bat.is_file():
                    return bat
        except Exception:
            pass
    return None


def vc_env(refresh: bool = False) -> Optional[Dict[str, str]]:
    """Return ``os.environ`` merged with the vcvars64 PATH/INCLUDE/LIB.

    The caller's environment is never modified.  ``None`` means the file could
    not be parsed; callers may still use :func:`run_build_command`, which wraps
    the command in ``cmd /c call vcvars64.bat && ...``.
    """
    global _VC_ENV, _VC_ENV_ERROR
    if _VC_ENV is not None and not refresh:
        return _VC_ENV
    if _VC_ENV_ERROR is not None and not refresh:
        return None
    bat = find_vcvars()
    if bat is None:
        _VC_ENV_ERROR = "vcvars64.bat not found"
        return None
    try:
        # shell=True goes through COMSPEC; the list form mis-quotes the
        # ``call ... && set`` string on some cmd.exe builds (rc=1, no output).
        proc = subprocess.run(
            f'call "{bat}" >nul 2>&1 && set',
            shell=True,
            capture_output=True,
            timeout=180,
        )
        text = proc.stdout.decode("mbcs", errors="replace")
        env: Dict[str, str] = {}
        for line in text.splitlines():
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key:
                env[key] = value
        if "INCLUDE" not in env or "LIB" not in env:
            _VC_ENV_ERROR = "vcvars64.bat did not export INCLUDE/LIB"
            return None
        merged = dict(os.environ)
        merged.update(env)
        _VC_ENV = merged
        return merged
    except Exception as exc:  # pragma: no cover - environment specific
        _VC_ENV_ERROR = f"{type(exc).__name__}: {exc}"
        return None


def _run(cmd: List[str], *, cwd: Optional[Path] = None, env=None) -> subprocess.CompletedProcess:
    """Run a build command through a vcvars shell.

    ``cmd.exe`` is always used: it resolves ``cl.exe`` / ``nvcc`` against the
    vcvars PATH reliably, whereas ``CreateProcess`` searches the *parent*
    process PATH even when a modified environment block is supplied.
    """
    bat = find_vcvars()
    quoted = " ".join(f'"{c}"' if " " in c else c for c in cmd)
    prefix = f'call "{bat}" >nul 2>&1 && ' if bat is not None else ""
    proc = subprocess.run(
        prefix + quoted,
        cwd=str(cwd) if cwd else None,
        shell=True,
        capture_output=True,
        timeout=1800,
        env=env,
    )
    stdout = proc.stdout.decode("mbcs", errors="replace")
    stderr = proc.stderr.decode("mbcs", errors="replace")
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


def _find_nvcc() -> Optional[str]:
    nvcc = shutil.which("nvcc")
    if nvcc:
        return nvcc
    if not _IS_WIN:
        for cand in ("/usr/local/cuda/bin/nvcc", "/opt/cuda/bin/nvcc"):
            if Path(cand).is_file():
                return cand
    return None


def _find_cxx() -> Optional[str]:
    for cand in (os.environ.get("CXX"), "g++", "c++", "clang++"):
        if cand:
            resolved = shutil.which(cand)
            if resolved:
                return resolved
    return None


def _compiler_version(env: Optional[Dict[str, str]] = None) -> str:
    nvcc = _find_nvcc() or "nvcc"
    try:
        proc = subprocess.run(
            [nvcc, "--version"],
            capture_output=True,
            text=True,
            timeout=60,
            env=env,
        )
        for line in proc.stdout.splitlines():
            if "release" in line:
                return line.strip()
    except Exception:
        pass
    return "unknown"


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------
def _hash_source(src: Path, flags: List[str], extra: str = "") -> str:
    h = hashlib.sha256()
    h.update(src.read_bytes())
    h.update("\0".join(flags).encode())
    h.update(extra.encode())
    return h.hexdigest()[:12]


def _artifact(name: str, digest: str) -> Path:
    return NATIVE_DIR / f"{name}_{digest}{_EXT}"


def build_cpu(force: bool = False) -> Optional[Path]:
    """Compile ``cpu_w4a16.cpp`` into ``moe_cache/_native`` and return the library."""
    if not CPU_SRC.is_file():
        return None
    NATIVE_DIR.mkdir(parents=True, exist_ok=True)
    if _IS_WIN:
        digest = _hash_source(CPU_SRC, CPU_FLAGS)
        out = _artifact("cpu_w4a16", digest)
        if out.is_file() and not force:
            return out
        env = vc_env()
        with tempfile.TemporaryDirectory(prefix="moe_cpu_") as tmp:
            obj = Path(tmp) / "cpu_w4a16.obj"
            cmd = [
                "cl.exe",
                *CPU_FLAGS,
                f"/Fo{obj}",
                f"/Fe{out}",
                str(CPU_SRC),
            ]
            print(f"[native] cl.exe -> {out.name}", flush=True)
            proc = _run(cmd, cwd=tmp, env=env)
            if proc.returncode != 0 or not out.is_file():
                print(proc.stdout[-4000:], file=sys.stderr)
                print(proc.stderr[-4000:], file=sys.stderr)
                print(f"[native] cpu build failed (rc={proc.returncode})", file=sys.stderr)
                return None
    else:
        cxx = _find_cxx()
        if cxx is None:
            print("[native] g++/c++ not found on PATH; CPU kernel unavailable", file=sys.stderr)
            return None
        digest = _hash_source(CPU_SRC, CPU_FLAGS, "linux")
        out = _artifact("cpu_w4a16", digest)
        if out.is_file() and not force:
            return out
        with tempfile.TemporaryDirectory(prefix="moe_cpu_") as tmp:
            cmd = [cxx, *CPU_FLAGS, "-o", str(out), str(CPU_SRC)]
            print(f"[native] {Path(cxx).name} -> {out.name}", flush=True)
            proc = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=1800)
            if proc.returncode != 0 or not out.is_file():
                print(proc.stdout[-4000:], file=sys.stderr)
                print(proc.stderr[-4000:], file=sys.stderr)
                print(f"[native] cpu build failed (rc={proc.returncode})", file=sys.stderr)
                return None
    _write_manifest()
    return out


def build_cuda(force: bool = False) -> Optional[Path]:
    """Compile ``cuda_w4a16.cu`` into ``moe_cache/_native`` and return the library."""
    return build_cuda_source(CUDA_SRC, "cuda_w4a16", force=force)


def build_conv_cuda(force: bool = False) -> Optional[Path]:
    """Compile the causal-conv1d kernels and return the shared library."""
    return build_cuda_source(CONV_SRC, "cuda_conv1d", force=force)


def build_cuda_source(
    src: Path, name: str, force: bool = False
) -> Optional[Path]:
    """Compile one CUDA translation unit with the shared ``CUDA_FLAGS``."""
    if not src.is_file():
        return None
    nvcc = _find_nvcc()
    if nvcc is None:
        print("[native] nvcc not on PATH; CUDA kernel unavailable", file=sys.stderr)
        return None
    NATIVE_DIR.mkdir(parents=True, exist_ok=True)
    digest = _hash_source(
        src, CUDA_FLAGS, _compiler_version() + ("" if _IS_WIN else "|linux")
    )
    out = _artifact(name, digest)
    if out.is_file() and not force:
        return out
    if _IS_WIN:
        env = vc_env()
        with tempfile.TemporaryDirectory(prefix="moe_cuda_") as tmp:
            cmd = [nvcc, *CUDA_FLAGS, "-o", str(out), str(src)]
            print(f"[native] nvcc ({CUDA_ARCH}) -> {out.name}", flush=True)
            proc = _run(cmd, cwd=tmp, env=env)
            if proc.returncode != 0 or not out.is_file():
                print(proc.stdout[-6000:], file=sys.stderr)
                print(proc.stderr[-6000:], file=sys.stderr)
                print(f"[native] {name} build failed (rc={proc.returncode})", file=sys.stderr)
                return None
            # Keep the CUDA runtime DLLs discoverable even with static cudart.
            for dll in ("cudart64_13.dll", "cudart64_12.dll"):
                path = Path(os.environ.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4")) / "bin" / dll
                if path.is_file():
                    try:
                        shutil.copy2(path, NATIVE_DIR / dll)
                    except OSError:
                        pass
                    break
    else:
        with tempfile.TemporaryDirectory(prefix="moe_cuda_") as tmp:
            cmd = [nvcc, *CUDA_FLAGS, "-o", str(out), str(src)]
            print(f"[native] nvcc ({CUDA_ARCH}) -> {out.name}", flush=True)
            proc = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=1800)
            if proc.returncode != 0 or not out.is_file():
                print(proc.stdout[-6000:], file=sys.stderr)
                print(proc.stderr[-6000:], file=sys.stderr)
                print(f"[native] {name} build failed (rc={proc.returncode})", file=sys.stderr)
                return None
    _write_manifest()
    return out


def _write_manifest() -> None:
    entries = {}
    for pattern in ("*.dll", "*.so"):
        for path in sorted(NATIVE_DIR.glob(pattern)):
            entries[path.name] = {
                "bytes": path.stat().st_size,
                "mtime": path.stat().st_mtime,
            }
    (NATIVE_DIR / "manifest.json").write_text(
        json.dumps({"artifacts": entries}, indent=2), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
_LOADED: Dict[str, ctypes.CDLL] = {}


def load(name: str) -> Optional[ctypes.CDLL]:
    """Load the newest ``name_*.{dll,so}`` from ``_native`` (no compilation)."""
    if name in _LOADED:
        return _LOADED[name]
    if not NATIVE_DIR.is_dir():
        return None
    candidates = sorted(NATIVE_DIR.glob(f"{name}_*{_EXT}"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        return None
    if _IS_WIN:
        try:
            # The DLL directory is added so dependent MSVC/OpenMP runtimes resolve.
            os.add_dll_directory(str(NATIVE_DIR))
        except (AttributeError, OSError):
            pass
    for path in reversed(candidates):
        try:
            lib = ctypes.CDLL(str(path))
        except OSError as exc:
            print(f"[native] failed to load {path.name}: {exc}", file=sys.stderr)
            continue
        _LOADED[name] = lib
        lib._moe_path = str(path)  # type: ignore[attr-defined]
        return lib
    return None


def available() -> dict:
    cpu = load("cpu_w4a16")
    cuda = load("cuda_w4a16")
    conv = load("cuda_conv1d")
    return {
        "cpu": cpu is not None,
        "cuda": cuda is not None,
        "conv1d": conv is not None,
        "cpu_path": getattr(cpu, "_moe_path", None),
        "cuda_path": getattr(cuda, "_moe_path", None),
        "conv1d_path": getattr(conv, "_moe_path", None),
        "vcvars": (str(find_vcvars()) if find_vcvars() else None) if _IS_WIN else None,
        "vc_env": vc_env() is not None if _IS_WIN else False,
        "error": _VC_ENV_ERROR if _IS_WIN else None,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build the native MoE kernels")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--cuda", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    do_all = not (args.cpu or args.cuda)
    ok = True
    if args.check:
        info = available()
        print(json.dumps(info, indent=2) if args.json else info)
        return 0 if (info["cpu"] and info["cuda"]) else 1
    if do_all or args.cpu:
        ok = build_cpu(force=args.force) is not None and ok
    if do_all or args.cuda:
        ok = build_cuda(force=args.force) is not None and ok
        ok = build_conv_cuda(force=args.force) is not None and ok
    info = available()
    print(json.dumps(info, indent=2) if args.json else f"[native] {info}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

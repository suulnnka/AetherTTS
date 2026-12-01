#!/usr/bin/env python3
"""
离线获取 ONNX Runtime C/C++ SDK 目录（供 cmake -DONNXRUNTIME_DIR=... 编译 cpp/ 使用）。

来源为微软官方 NuGet 包 Microsoft.ML.OnnxRuntime（与 GitHub release 资产同一套二进制；GitHub 不可达时可用），
PyPI / conda-forge 的 onnxruntime wheel 不含 C++ 头文件。仅依赖标准库：

  1. 头文件 build/native/include/onnxruntime_*.h -> <out>/include/
  2. 运行时库默认软链到当前 Python 环境已安装的同版本 pip onnxruntime 自带的 libonnxruntime
     （原生库与 Python 侧复用同一个 ORT 二进制）；未安装或版本不同则改用 NuGet 包内的库副本，
     也可用 --lib-from-sdk 强制使用包内副本。

用法：
    python scripts/fetch_ort_sdk.py                       # 版号取自当前环境 pip 的 onnxruntime
    python scripts/fetch_ort_sdk.py --version 1.32.0 --out cpp/third_party/onnxruntime-1.32.0
    cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_DIR=$(pwd)/cpp/third_party/onnxruntime-1.32.0
"""
import argparse
import io
import platform
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

NUGET_FLAT = "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime"
NUPKG = f"{NUGET_FLAT}/{{version}}/microsoft.ml.onnxruntime.{{version}}.nupkg"
UA = {"User-Agent": "aethertts-fetch-ort-sdk"}


def _download(url: str) -> bytes:
    print(f"[Download] {url}")
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600) as r:
        return r.read()


def _elf_soname(path: Path) -> str:
    """纯标准库读取 ELF 的 DT_SONAME（链接器写入 NEEDED 的名字就是它，运行时需在 RPATH 目录里能找到）。"""
    data = path.read_bytes()
    if data[:4] != b"\x7fELF":
        return ""
    is64 = data[4] == 2
    order = "little" if data[5] == 1 else "big"
    def u(nbytes: int, off: int) -> int:
        return int.from_bytes(data[off : off + nbytes], order)

    if is64:
        phoff, phentsize, phnum = u(8, 0x20), u(2, 0x36), u(2, 0x38)
    else:
        phoff, phentsize, phnum = u(4, 0x1C), u(2, 0x2A), u(2, 0x2C)
    loads, dyn = [], None
    for i in range(phnum):
        ph = phoff + i * phentsize
        p_type = u(4, ph)
        if is64:
            p_offset, p_vaddr, p_filesz = u(8, ph + 0x08), u(8, ph + 0x10), u(8, ph + 0x20)
        else:
            p_offset, p_vaddr, p_filesz = u(4, ph + 0x04), u(4, ph + 0x08), u(4, ph + 0x10)
        if p_type == 1:
            loads.append((p_vaddr, p_offset, p_filesz))
        elif p_type == 2:
            dyn = (p_offset, p_filesz)
    if dyn is None:
        return ""
    strtab, soname_idx, ent = None, None, 16 if is64 else 8
    for off in range(dyn[0], dyn[0] + dyn[1], ent):
        tag = int.from_bytes(data[off : off + (8 if is64 else 4)], order, signed=True)
        val = int.from_bytes(data[off + (8 if is64 else 4) : off + ent], order)
        if tag == 0:
            break
        if tag == 5:
            strtab = val
        elif tag == 14:
            soname_idx = val
    if strtab is None or soname_idx is None:
        return ""
    file_off = next(strtab - vaddr + offset for vaddr, offset, filesz in loads if vaddr <= strtab < vaddr + filesz)
    end = data.index(b"\x00", file_off + soname_idx)
    return data[file_off + soname_idx : end].decode("utf-8", "replace")


def _rid() -> str:
    machine = platform.machine().lower()
    if sys.platform == "linux":
        return "linux-arm64" if machine in ("aarch64", "arm64") else "linux-x64"
    if sys.platform == "darwin":
        return "osx-arm64" if machine == "arm64" else "osx-x64"
    if sys.platform == "win32":
        return "win-arm64" if machine in ("arm64", "aarch64") else "win-x64"
    sys.exit(f"[Error] 不支持的平台: {sys.platform}")


def _installed_ort():
    """返回 (版本, wheel 内的主动态库路径)；未安装时版本为空字符串。"""
    try:
        import onnxruntime

        capi = Path(onnxruntime.__file__).resolve().parent / "capi"
    except Exception:
        return "", None
    lib_name = {"linux": "libonnxruntime.so", "darwin": "libonnxruntime.dylib", "win32": "onnxruntime.dll"}[sys.platform]
    cands = sorted(
        (p for p in capi.iterdir() if p.name.startswith(lib_name) and "providers_shared" not in p.name and ".pyd" not in p.name),
        key=lambda p: len(p.name),  # 无版本号或最短名字的入口优先
    )
    return getattr(onnxruntime, "__version__", ""), (cands[0] if cands else None)


def main():
    ap = argparse.ArgumentParser(description="从官方 NuGet 包获取 ONNX Runtime C/C++ SDK（头文件 + 动态库）")
    ap.add_argument("--version", default="", help="ORT 版本（默认取当前环境 pip 的 onnxruntime 版本）")
    ap.add_argument("--out", default="", help="输出目录（默认 cpp/third_party/onnxruntime-<version>）")
    ap.add_argument("--lib-from-sdk", action="store_true", help="动态库固定使用 NuGet 包内副本（默认优先软链到 pip wheel 自带的库）")
    args = ap.parse_args()

    py_ver, py_lib = _installed_ort()
    version = args.version or py_ver
    if not version:
        sys.exit("[Error] 无法确定 ORT 版本，请用 --version 指定（如 1.32.0）")
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = Path(args.out).expanduser().resolve() if args.out else repo_root / "cpp" / "third_party" / f"onnxruntime-{version}"
    rid = _rid()
    print(f"[Fetch] Microsoft.ML.OnnxRuntime {version} ({rid}) -> {out_dir}")

    pkg = _download(NUPKG.format(version=version))
    print(f"[Download] {len(pkg) / 1e6:.1f} MB")
    include_dir, lib_dir = out_dir / "include", out_dir / "lib"
    include_dir.mkdir(parents=True, exist_ok=True)
    lib_dir.mkdir(parents=True, exist_ok=True)
    lib_prefix = {"linux": "libonnxruntime.so", "darwin": "libonnxruntime.dylib", "win32": "onnxruntime.dll"}[sys.platform]
    n_headers = 0
    with zipfile.ZipFile(io.BytesIO(pkg)) as zf:
        for name in zf.namelist():
            parts = name.split("/")
            base = parts[-1]
            # 只取头文件与当前平台的动态库，逐个按我们自己的路径落盘（不做整包解压）
            if len(parts) >= 3 and parts[-2] == "include" and base.startswith("onnxruntime_") and base.endswith(".h"):
                (include_dir / base).write_bytes(zf.read(name))
                n_headers += 1

    if n_headers == 0:
        sys.exit("[Error] NuGet 包内未找到 build/native/include/onnxruntime_*.h")
    print(f"[SDK] 头文件 {n_headers} 个 -> {include_dir}")

    # 动态库入口：优先与当前环境 pip onnxruntime 复用同一个二进制
    entry = lib_dir / lib_prefix
    for stale in lib_dir.iterdir():
        stale.unlink()
    real = None
    if py_lib is not None and py_lib.exists() and py_ver == version and not args.lib_from_sdk:
        real = py_lib
        print(f"[SDK] 动态库来自 pip wheel: {real}")
    else:
        with zipfile.ZipFile(io.BytesIO(pkg)) as zf:
            for name in zf.namelist():
                base = name.split("/")[-1]
                if name.startswith(f"runtimes/{rid}/native/") and base.startswith(lib_prefix):
                    (lib_dir / base).write_bytes(zf.read(name))
        versioned = next((p for p in lib_dir.iterdir() if p.name != lib_prefix), None)
        real = versioned or entry
        print(f"[SDK] 动态库来自 NuGet 包: {sorted(p.name for p in lib_dir.iterdir())}")
    # 链接期用无版本号入口；运行期按 SONAME（如 libonnxruntime.so.1）在 RPATH 目录查找，两个名字都要有
    names = {lib_prefix, real.name}
    soname = _elf_soname(real) if sys.platform == "linux" else ""
    if soname:
        names.add(soname)
        print(f"[SDK] SONAME = {soname}")
    for name in names:
        link = lib_dir / name
        if link == real or link.exists():
            continue
        link.symlink_to(real)

    # 头文件与请求版号一致性：ORT_API_VERSION 等于版本号的主版本数字（1.32.0 -> 32）
    m = re.search(r"^#define ORT_API_VERSION (\d+)", (include_dir / "onnxruntime_c_api.h").read_text(encoding="utf-8", errors="ignore"), re.M)
    if not m or int(m.group(1)) != int(version.split(".")[1]):
        sys.exit(f"[Error] 头文件 ORT_API_VERSION={m and m.group(1)} 与版本 {version} 不匹配")
    print(f"[SDK] ORT_API_VERSION={m.group(1)}")
    print(f"[Done] cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_DIR={out_dir}")


if __name__ == "__main__":
    main()

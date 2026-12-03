# PyInstaller recipe for the SweScribe app:  uv run pyinstaller swescribe.spec --noconfirm
# Output: dist/SweScribe/ (a folder with SweScribe.exe or SweScribe, plus its libraries)
#
# Not bundled on purpose: PyTorch and NeMo. The app installs them on demand into their own environment,
# using the uv binary that is bundled here, and talks to them through nemo_worker.py.
import os
import re
import shutil
import sys
from importlib import metadata
from pathlib import Path, PurePosixPath

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from PyInstaller.utils.hooks import collect_all

# --- license collection start
APP_REQUIREMENTS = ["pyside6-essentials", "numpy", "sounddevice", "soundfile", "onnx-asr", "onnxruntime", "huggingface-hub"]
LICENSE_FILE = re.compile(r"(licen[cs]e|copying|notice|authors?)[^/]*$", re.IGNORECASE)


def license_datas(roots):
    """License files of the packages the app needs (and what they need), for the `licenses` folder."""
    found, todo, seen = [], [canonicalize_name(r) for r in roots], set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        for line in dist.requires or []:
            req = Requirement(line)
            if req.marker is None or req.marker.evaluate({"extra": ""}):
                todo.append(canonicalize_name(req.name))
        count = 0
        for in_dist_info in (True, False):  # older packages keep their license next to the code instead
            for f in dist.files or []:
                path = PurePosixPath(f.as_posix())
                if not LICENSE_FILE.search(path.name) or count and not in_dist_info:
                    continue
                if in_dist_info and not path.parts[0].endswith(".dist-info"):
                    continue
                if not in_dist_info and (path.parts[0].endswith(".dist-info") or len(path.parts) > 3):
                    continue
                rel = PurePosixPath(*path.parts[1:]).parent if in_dist_info else PurePosixPath(".")
                dest = f"licenses/{dist.metadata['Name']}" + ("" if str(rel) == "." else f"/{rel.as_posix()}")
                found.append((str(dist.locate_file(f)), dest))
                count += 1
            if count:
                break
        if count == 0:
            print(f"WARNING: no license file found for {name}")
    return found
# --- license collection end


datas = [("nemo_worker.py", "."), ("THIRD_PARTY_NOTICES.md", ".")]  # the worker runs inside the NeMo environment
datas += license_datas(APP_REQUIREMENTS)
python_license = Path(sys.base_prefix) / "LICENSE.txt"
if python_license.exists():
    datas.append((str(python_license), "licenses/python"))
extra = Path("licenses_extra")  # texts the CI downloads for bundled tools (uv)
for f in extra.rglob("*") if extra.exists() else []:
    if f.is_file():
        rel = f.parent.relative_to(extra).as_posix()
        datas.append((str(f), "licenses" if rel == "." else f"licenses/{rel}"))
binaries = []
hiddenimports = []

for package in ("onnx_asr",):  # make sure the package's data files and submodules come along
    pkg_datas, pkg_binaries, pkg_hidden = collect_all(package)
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hidden

uv = os.environ.get("UV") or shutil.which("uv")  # `uv run` sets $UV to the real binary
if uv:
    binaries.append((uv, "."))
else:
    print("WARNING: uv was not found, so this build can't install NeMo for its users.")

a = Analysis(
    ["asr_app.py"],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["torch", "torchaudio", "nemo", "scipy", "tkinter", "matplotlib", "IPython", "pytest"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="SweScribe", console=False, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="SweScribe", upx=False)

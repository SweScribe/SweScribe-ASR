# PyInstaller recipe for the SweScribe app:  uv run pyinstaller swescribe.spec --noconfirm
# Output: dist/SweScribe/ (a folder with SweScribe.exe or SweScribe, plus its libraries)
#
# Not bundled on purpose: PyTorch and NeMo. The app installs them on demand into their own environment,
# using the uv binary that is bundled here, and talks to them through nemo_worker.py.
import os
import shutil

from PyInstaller.utils.hooks import collect_all

datas = [("nemo_worker.py", ".")]  # runs inside the NeMo environment, so it ships as a plain file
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

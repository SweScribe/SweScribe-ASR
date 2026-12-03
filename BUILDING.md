# Building SweScribe

## How the pieces fit

- `asr_app.py` is the app. It contains the ONNX engine and is what gets packaged.
- NeMo (PyTorch, several GB) is **not** packaged. When the user clicks "Install NeMo support", the app uses a
  bundled `uv` to create a separate environment (`%LOCALAPPDATA%\SweScribe\nemo-env` on Windows,
  `~/.local/share/SweScribe/nemo-env` on Linux) and installs a PyTorch build that matches the GPU driver.
- `nemo_worker.py` runs inside that environment. The app starts it and exchanges audio and text over a pipe,
  so a broken NeMo install can't take the app down.

For development, `SWESCRIBE_NEMO_PYTHON=/path/to/python` makes the app use an existing Python that already has
NeMo instead of the managed environment.

## Windows build

Builds run on GitHub Actions (PyInstaller can't cross-compile): **Actions → Build Windows → Run workflow**, or push
a tag like `v0.1.0` to also attach the zip to a release. The workflow builds `dist/SweScribe/`, runs
`SweScribe.exe --selftest --with-model` (imports, audio libraries, bundled uv/worker script, loads the ONNX model),
and uploads `SweScribe-windows.zip`.

Locally on Windows: `uv sync --group build` then `uv run pyinstaller swescribe.spec --noconfirm`.

## Not done yet

- Windows installer and code signing (unsigned downloads trigger SmartScreen warnings).
- Linux AppImage (the spec is shared; the code already handles PyInstaller's `LD_LIBRARY_PATH`).
- An app icon.

## Licenses

`THIRD_PARTY_NOTICES.md` lists the models and software SweScribe uses and their licenses. The build copies it next to
the app (it is shown under Settings → About) and puts the license texts of all bundled Python packages into a
`licenses` folder (`swescribe.spec`; the CI adds uv's license texts). Update the notices when you add a dependency
or change the models. SweScribe's own license is not set yet: add a `LICENSE` file for it.

# Third-party notices

SweScribe runs speech-recognition models and uses open-source software made by others. This file lists what is
used and under which license. Packaged builds also contain the full license texts of the bundled libraries in the
`licenses` folder next to the program. (This is an overview, not legal advice.)

## Models (downloaded from Hugging Face on first use, not bundled with the app)

| Model | Author | License |
|---|---|---|
| Pianissimo (Swedish), `KlangAI/pianissimo-sv` (used by the NeMo engine) | Klang | CC BY 4.0 |
| Pianissimo (Swedish), `KlangAI/pianissimo-sv-onnx` (used by the ONNX engine; a quantized version of the above) | Klang | CC BY 4.0 |
| Parakeet TDT 0.6B v3, `nvidia/parakeet-tdt-0.6b-v3` (the model Pianissimo is fine-tuned from) | NVIDIA | CC BY 4.0 |

License: Creative Commons Attribution 4.0 International, https://creativecommons.org/licenses/by/4.0/

SweScribe does not modify the models. It downloads them and runs them locally on your computer; your audio and
transcriptions are not sent anywhere. The ONNX model is a quantized derivative made by Klang from their
fine-tuned model, which in turn is a derivative of NVIDIA's Parakeet TDT 0.6B v3.

Pianissimo is by Klang, https://klang.ai/. Suggested citation from the model card:

```
@misc{klang2026pianissimo,
  title = {Klang Pianissimo},
  author = {{Klang}},
  year = {2026},
  howpublished = {Hugging Face model repository},
  url = {https://huggingface.co/KlangAI/pianissimo-sv}
}
```

## Software included in the packaged app

| Component | License | Notes |
|---|---|---|
| Python | PSF License 2.0 | https://docs.python.org/3/license.html |
| PySide6 and shiboken6 (Qt for Python) and the Qt libraries | LGPL-3.0 (also available as GPL-2.0 / GPL-3.0 / commercial) | Used unmodified and linked dynamically. The libraries are separate files in the app folder and can be replaced with another build of the same version. Source: https://code.qt.io/cgit/pyside/pyside-setup.git/ and https://download.qt.io/ |
| NumPy | BSD-3-Clause | |
| ONNX Runtime (`onnxruntime`) | MIT | Microsoft |
| onnx-asr | MIT | https://github.com/istupakov/onnx-asr |
| huggingface-hub | Apache-2.0 | Downloads the models |
| flatbuffers (needed by ONNX Runtime) | Apache-2.0 | |
| sounddevice | MIT | Includes PortAudio (MIT-style license) |
| SoundFile | BSD-3-Clause | Includes libsndfile (LGPL-2.1-or-later), used unmodified and linked dynamically; the library is a separate file in the app folder and can be replaced |
| uv | MIT or Apache-2.0 | Bundled to install NeMo on request. https://github.com/astral-sh/uv |
| PyInstaller (build tool) | GPL-2.0-or-later with an exception for the programs it builds | Its runtime is part of the packaged app; the exception allows distributing the result under other licenses |

The libraries these depend on are bundled too. The license texts of all bundled Python packages are in the
`licenses` folder.

## Installed on request into a separate environment (not distributed with SweScribe)

When you choose "Install NeMo support", SweScribe downloads the following from their official sources into its own
environment. They are covered by their own licenses and are not part of SweScribe:

- PyTorch: BSD-style license, https://github.com/pytorch/pytorch/blob/main/LICENSE
- NVIDIA NeMo Toolkit: Apache-2.0, https://github.com/NVIDIA/NeMo
- NVIDIA CUDA libraries that come with the GPU build of PyTorch: NVIDIA's license terms
- The many Python packages these need, each under its own license (see each package)

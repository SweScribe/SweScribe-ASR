"""NeMo side of SweScribe. Runs in its own Python environment, never inside the app.

The app can't contain PyTorch and NeMo (several GB, and they must match the user's GPU driver), so it
installs them into a separate environment and talks to this script over stdin/stdout.

    python nemo_worker.py --check          answer with one JSON frame describing PyTorch / NeMo / the GPU
    python nemo_worker.py --serve MODEL    load MODEL, then answer requests until stdin closes

Protocol (both directions are length-prefixed frames, 4-byte little-endian size):
    worker -> app : JSON {"ready": true, "device": "cuda"|"cpu"}   once the model is loaded
                    JSON {"error": "..."}                            if loading failed (then exits)
    app -> worker : raw float32 mono 16 kHz audio
    worker -> app : JSON {"text": "..."}  or  {"error": "..."}
"""
import importlib.util
import json
import os
import struct
import sys


def hyp_text(result) -> str:
    """NeMo returns different shapes depending on model type and version."""
    if isinstance(result, tuple):
        result = result[0]
    if isinstance(result, (list, tuple)):
        if not result:
            return ""
        result = result[0]
    return str(getattr(result, "text", result)).strip()


def check() -> dict:
    info: dict = {}
    if importlib.util.find_spec("torch") is None:
        info["torch_missing"] = True
        return info
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        info["torch_error"] = f"{type(exc).__name__}: {exc}"
        return info
    info.update(torch=torch.__version__, cuda_build=torch.version.cuda, cuda_ok=bool(torch.cuda.is_available()))
    if info["cuda_ok"]:
        info["gpu"] = torch.cuda.get_device_name(0)
    if importlib.util.find_spec("nemo") is None:
        info["nemo_missing"] = True
        return info
    try:
        from nemo.collections.asr.models import ASRModel  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        info["nemo_error"] = f"{type(exc).__name__}: {exc}"
    return info


def serve(model_name: str, send) -> int:
    try:
        import numpy as np
        import torch
        from nemo.collections.asr.models import ASRModel

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = ASRModel.from_pretrained(model_name=model_name, map_location=device).eval()
    except Exception as exc:  # noqa: BLE001
        send({"error": f"{type(exc).__name__}: {exc}"})
        return 1
    send({"ready": True, "device": device.type})

    stdin = sys.stdin.buffer
    while True:
        header = stdin.read(4)
        if len(header) < 4:
            return 0  # the app closed the pipe (or died): quit
        size = struct.unpack("<I", header)[0]
        raw = stdin.read(size)
        if len(raw) < size:
            return 0
        try:
            audio = np.clip(np.frombuffer(raw, dtype=np.float32), -1.0, 1.0)
            with torch.inference_mode():
                result = model.transcribe(audio=[audio], batch_size=1, return_hypotheses=True)
            send({"text": hyp_text(result)})
        except Exception as exc:  # noqa: BLE001
            send({"error": f"{type(exc).__name__}: {exc}"})


def main() -> int:
    # NeMo and PyTorch print to stdout. Keep the real stdout for our frames and point fd 1 at stderr.
    channel = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)

    def send(obj):
        data = json.dumps(obj).encode("utf-8")
        channel.write(struct.pack("<I", len(data)) + data)
        channel.flush()

    if sys.argv[1:2] == ["--check"]:
        send(check())
        return 0
    if sys.argv[1:2] == ["--serve"] and len(sys.argv) == 3:
        return serve(sys.argv[2], send)
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())

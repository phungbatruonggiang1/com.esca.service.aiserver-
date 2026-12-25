#!/usr/bin/env python3
"""Golden vectors for the C++ port, from the reference AI server's own code.

    <ESCAServerAI>/.venv/bin/python tools/make_golden.py <ESCAServerAI> <out dir>

Writes, for five deterministic clips of 2 s at 44.1 kHz, the int16 clip
(clipN.raw), its normalised gammatone feature (clipN.feat, 32x32 float32)
and the reference score in golden.json, computed exactly as the server does
(features.extract, then the ONNX model with the output transposed).
"""
import json, sys
from pathlib import Path

import numpy as np

root, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(root))
from server.anomaly import AnomalyDetector  # noqa: E402
from server.features import FeatureSpec, extract  # noqa: E402

spec = FeatureSpec()
det = AnomalyDetector(root / "models" / "vqvae32.onnx", 0.35, spec)
rng = np.random.default_rng(7)
t = np.arange(spec.samples) / spec.sample_rate
clips = {
    "noise": rng.normal(0, 3000, spec.samples),
    "hum": 8000 * np.sin(2 * np.pi * 120 * t) + 2000 * np.sin(2 * np.pi * 240 * t),
    "chirp": 6000 * np.sin(2 * np.pi * (200 + 2000 * t) * t),
    "clicks": np.where((np.arange(spec.samples) % 4410) < 40, 20000, 0) + rng.normal(0, 200, spec.samples),
    "quiet": rng.normal(0, 30, spec.samples),
}
out.mkdir(parents=True, exist_ok=True)
golden = {}
for i, (name, x) in enumerate(clips.items()):
    pcm = np.clip(x, -32768, 32767).astype("<i2")
    (out / f"clip{i}.raw").write_bytes(pcm.tobytes())
    feat = extract(pcm, spec)
    (out / f"clip{i}.feat").write_bytes(feat.astype("<f4").tobytes())
    v = det.score(pcm)
    golden[f"clip{i}"] = {"name": name, "score": v.score}
    print(name, v.score)
(out / "golden.json").write_text(json.dumps(golden, indent=1))

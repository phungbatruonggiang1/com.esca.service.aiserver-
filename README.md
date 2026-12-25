# com.esca.service.aiserver

`esca-aiserverd` (SDD-43): the ESCA AI server's HTTP contract served on the
board at `127.0.0.1:8099`, so the anomaly detector, the voice service and
the recorder work without the remote server. The endpoints, headers, JSON
and constants are those of the remote server (ESCAServerAI).

| Endpoint | |
|---|---|
| `GET /v1/health` | models (loaded, not built, failed with the reason), the corpus |
| `GET /v1/anomaly/model` | the contract: 44.1 kHz mono, 2 s, gammatone, threshold |
| `POST /v1/anomaly/infer` | WAV or raw s16le with `X-Sample-Rate`; `X-Sequence` echoed |
| `POST /v1/data/upload` | multipart: file, machine, label, device, started_ns, dropped |
| `GET /v1/data/stats` | clips by machine and label |
| `POST /v1/stt` | WAV → text (whisper.cpp) — 503 at L2 |
| `POST /v1/tts` | `{"text"}` → WAV (eSpeak) — 503 at L2 |

- **Same numbers**: the gammatone filterbank (`gtgram(audio, 44100, 0.12,
  0.06, 32, 100)`, flipped, 20·log10, normalised over −23.15…51.68 dB) is
  ported from the Python package, and the VQ-VAE is computed natively from
  the weights in `vqvae32.onnx` (no ONNX runtime). `test/golden` holds five
  clips with the reference server's features and scores; the port matches
  them exactly (features to 0, scores to 1e-6). About 0.16 s a clip on one
  CPU core.
- **Speech**: whisper.cpp (`ggml-base.en.bin`) and eSpeak, each loaded on
  first use behind its own lock and unloaded at protection level L2; a build
  without one answers 503 for it and says so in `/v1/health`.
- **Corpus**: the file, then its manifest line, then the reply; clips are
  forwarded to `[forward] remote` later, oldest first, and removed here once
  the remote has them.
- **Exposure**: 127.0.0.1 by default; another address needs `[server] token`
  (`Authorization: Bearer …` from anywhere but the board itself).
- D-Bus `vn.sparc.esca.AiServer1` is its presence for esca-healthd, with
  `GetHealth()`.

## Build and test

```
cmake -S . -B build -DESCA_TEST_MODEL=<ESCAServerAI>/models/vqvae32.onnx && cmake --build build
build/model-test test/golden <vqvae32.onnx>   # the port against the reference numbers
build/http-test                               # HTTP front, decoding, corpus
test/integration.sh build <vqvae32.onnx> <ESCAServerAI>   # incl. the reference smoke test
tools/make_golden.py                          # regenerates test/golden with the reference code
```

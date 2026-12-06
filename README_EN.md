# X-ASR — on-device streaming ASR in Rust

[![CI](https://github.com/HagimeLab/xasr-onnx-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/HagimeLab/xasr-onnx-rs/actions/workflows/ci.yml)

[简体中文](./README.md) | **English**

A local, offline **streaming Zipformer-Transducer** speech-recognition / subtitle framework built on
**Rust + ONNX Runtime**. Input is 16 kHz mono wav; output is text plus character-level timestamps.
Nothing leaves the device.

```
audio → kaldi fbank → streaming encoder (chunk 3840 ms) → transducer greedy → timestamps → text / SRT
```

Two delivery forms share the same `xasr-core`:

| Form | Artifact | Use |
|---|---|---|
| Desktop CLI | `xasr-cli` (`decode` / `stream` / `track`) | batching, offline video subtitles |
| Android JNI | `libxasr_jni.so` + `XasrNative.java` | in-app subtitles, real-time progress bar |

## Architecture

![X-ASR three-layer architecture](docs/assets/architecture-layers.jpg)

The system splits into three layers that couple only through the audio stream, control commands and
intermediate tensors: upper layers never see kernel details, lower layers never see business semantics.

| Layer | Components | Role and key parameters |
|---|---|---|
| Entry | `xasr-cli`, `xasr-jni` | Thin shells. CLI for batch recognition and benchmarking (~2.3 MB, peak ~300 MB); JNI for in-app subtitles (arm64, ~1.6 MB, ~275 MB resident). Argument parsing and session lifetime only — audio and control go straight down to core |
| Core pipeline | `xasr-core` | Single-stream serial: fbank → stream session → encoder → decode. One `StreamSession` per audio stream, no multi-stream parallelism — on device, predictable latency and memory matter more than throughput |
| Support | `device`, `xasr-kernels`, `ctx` | Three cross-cutting capabilities: thread pinning, fused custom ops, n-gram context bias |

The pipeline runs four stages in order:

1. **Audio & Fbank** — 16 kHz mono, 25 ms window / 10 ms hop, 80-dim frames, bit-exact against the
   training-side front end; no resampling or interpolation shortcuts.
2. **Stream session (`stream.rs`)** — a rolling audio window kept by base offset, so memory does not
   grow with total duration; 1.6 s (40 frames) of continuous silence marks an endpoint, cutting the
   utterance and emitting it.
3. **Streaming encoder (`encoder.rs`)** — ONNX Runtime loaded dynamically, never linked statically;
   inputs handed over as `TensorRef` so the fbank buffer is not copied again; 115 state tensors
   totalling 3.96 MB are carried forward chunk by chunk at a 3840 ms stride.
4. **Decode & output (`transducer` + `srt`)** — an adaptive-batch joiner scores several frames at
   once and a 4096-entry cache absorbs repeated history prefixes; emits tokens plus character-level
   timestamps and renders SRT directly.

Three cross-cutting channels of the support layer:

| Channel | Attached to | Effect |
|---|---|---|
| `device.rs` | Session thread pool | Thread count picked from `[3, 6]` per device and pinned to big cores to avoid migration jitter; steps down at 38 ℃ / 42 ℃ battery temperature, supplied by the host (Rust cannot read battery temperature) |
| `xasr-kernels` | Encoder op registration | Six `com.xasr` fused op kinds registered into ORT, covering 65 nodes in the graph; encode 23% faster on desktop, output identical to the base package |
| `ctx.rs` | Decode logits | XNG1 3-gram stupid backoff biasing joiner output — shallow fusion: graph untouched, model and lexicon replaceable independently |

Three deliberate trade-offs:

- **Single stream, not many** — predictable memory and latency; concurrency is left to multiple
  processes or instances rather than in-framework stream scheduling.
- **Copy-free where it pays** — encoder input is `TensorRef`; state-slot write-back is unavoidable at
  0.093 ms per chunk (1.2% of a chunk), so no ping-pong double buffering was added — the benefit is
  below the complexity.
- **Fusion is an optional accelerator** — the base package uses standard ONNX ops only and runs on
  any ORT 1.27; only the `combo` package needs the `swoosh` op set. Both produce identical results;
  the base package stays as the fallback and reference path.

## Why it is fast

The speed comes from the model export and graph work, not from rewriting the runtime in Rust
(Rust vs sherpa-onnx on the same model is within ~2%):

- 3840 ms chunk (vs the usual 1920 ms) — fewer encoder passes per second of audio
- MatMul-only int8 + Conv fp32 mixed precision, `onnxsim`
- **Swoosh fusion** (`com.xasr` custom ops): 4 conv clusters → `SwooshPre/Post`, 57 FFN clusters →
  `SwooshLFull`, 6,259 → 5,604 nodes; needs the `swoosh` feature of this crate
- x86 AVX2 vectorized `exp`/`log`; Android uses a NEON path with MLAS-matching constants

## Models

Production package: **3840 ms chunk + int8 + Swoosh fusion** (`model-xasr-zh-en-chunk3840ms-int8-combo`).

| Asset | Size | SHA256 |
|---|---:|---|
| `xasr-zh-en-zipformer2-chunk3840ms-int8-combo-onnxsim.zip` | 128,877,185 B | `32557e76…4847a6e` |
| base package (`…int8mix`) | 169,811,057 B | `0f7c9c45…` |

Weights are not in git; they ship through GitHub Releases. `scripts/fetch_model.*` downloads,
verifies (size + SHA256 + per-file `SHA256SUMS`), and unpacks into `models/`.
Details and manual download links: [`docs/MODELS.md`](./docs/MODELS.md).

## Performance

60 s of audio, encode stage only:

| Platform | base | combo | ratio |
|---|---:|---:|---:|
| x86 (AVX2, 6 threads) | 1.00× | 0.77–0.79× | −21~23% |
| M600 Pro (Android 11, 6 T) | 7.6 s | 6.4 s | −16% |
| Mate 30 Pro (Android 12, 4 T) | 1.97 s | 1.75 s | −11% |

On Mate 30 Pro the full pipeline runs at RTF ≈ 0.05 (`decode`), and the Android JNI `track` path
handles a 60.9 s clip in ~3.5 s including session setup. Recognition text is byte-identical between
combo and base on both devices.

## Quick start

```bash
# 1. model (~129 MB, verified download)
pwsh scripts/fetch_model.ps1        # Windows
./scripts/fetch_model.sh            # macOS / Linux

# 2. build
cargo build --release -p xasr-cli

# 3. run
xasr-cli decode --models models/xasr-3840ms-int8-combo --wav input16k.wav \
  --threads auto --txt out.txt --srt out.srt
xasr-cli track  --models models/xasr-3840ms-int8-combo --wav input16k.wav --txt out.json
```

ONNX Runtime is loaded dynamically. `xasr-cli` looks for it via `ORT_DYLIB_PATH`, next to the
executable (and `lib/`), the model directory, then system paths; `--ort <dir|lib>` overrides.
Use ORT 1.27.x on the desktop and the arm64-v8a build on Android.

CI runs `cargo fmt --check`, `clippy`, `cargo test` and `cargo check` on `ubuntu-latest`, plus a
type-only `cargo check -p xasr-jni --target aarch64-linux-android` (no NDK linker needed) to keep
the `#[cfg(target_os = "android")]` code paths compiling.

## Configuration (no machine-specific paths in the repo)

| Variable | Purpose |
|---|---|
| `CARGO_TARGET_DIR` | build output dir (point to an ASCII path if the repo path contains CJK/spaces) |
| `CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER` | MinGW linker for the GNU toolchain |
| `CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER` | NDK clang for Android cross builds |
| `ORT_DYLIB_PATH` | onnxruntime shared library |
| `XASR_JNI_PACKAGE` / `XASR_JNI_CLASS` | package/class used to generate JNI symbols (default `com.fan.shuatiku` / `XasrNative`) |

`pwsh scripts/dev-env.ps1 -Apply` (or `source scripts/dev-env.sh`) detects MinGW / NDK / ORT and
sets these. JNI symbols are generated by `crates/xasr-jni/build.rs` from the two `XASR_JNI_*`
variables, so adopting the framework in another app does not require editing Rust sources.

## Android

```powershell
$env:XASR_JNI_PACKAGE = "com.your.app"
pwsh scripts/build_android.ps1 -Out app/src/main/jniLibs/arm64-v8a
```

Ship `libxasr_jni.so`, `libonnxruntime.so` (1.27+, arm64-v8a) and the model directory (downloaded at
first launch, ~129 MB — do not bundle it in the APK). `arm64-v8a` only. See
[`docs/DEPLOY_ANDROID.md`](./docs/DEPLOY_ANDROID.md) for Gradle setup, Java usage, tuning and
troubleshooting.

## Layout

```
crates/xasr-core/     fbank / encoder / transducer / stream / srt / wav / device
crates/xasr-kernels/  com.xasr fused operators (optional for inference)
crates/xasr-cli/      desktop CLI and diagnostics examples
crates/xasr-jni/      Android JNI (symbol names generated at build time)
android/              XasrNative.java bridge
scripts/              fetch_model / setup-env / dev-env / build_android / ci / models_manifest
docs/                 MODELS / DEPLOY_ANDROID / ACCEPTANCE / INVARIANTS / ROADMAP / RELEASES
experiments/          research scripts and logs (not needed for deployment)
tests/golden/         L1 bit-exact baselines (hashes only)
```

## Docs

| File | Topic |
|---|---|
| [`docs/DEPLOY_ANDROID.md`](./docs/DEPLOY_ANDROID.md) | full Android flow: `.so`, Gradle, model delivery, Java API, tuning |
| [`docs/MODELS.md`](./docs/MODELS.md) | model packages, hashes, loading rules, failure modes |
| [`docs/ACCEPTANCE.md`](./docs/ACCEPTANCE.md) | four-layer acceptance and measurement rules |
| [`docs/INVARIANTS.md`](./docs/INVARIANTS.md) | timeline / state-tensor / fbank invariants |

## Known limits

- Desktop input must be 16 kHz mono wav; convert with `ffmpeg -ar 16000 -ac 1` first.
- Android is `arm64-v8a` only; real-time streaming subtitles are not viable (RTF ≈ 2.0 at 160 ms
  chunks) — the product shape is per-segment subtitles.
- On x86 CPUs without AVX2 the fused package falls back to scalar code and is slower than the base
  package; use the base package there.
- Verified on two phones (M600 Pro, Mate 30 Pro) and x86; newer cores with i8mm are untested.

## License

[MIT](./LICENSE).

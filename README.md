# X-ASR 端侧推理框架

[![CI](https://github.com/HagimeLab/xasr-onnx-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/HagimeLab/xasr-onnx-rs/actions/workflows/ci.yml)

**简体中文** | [English](./README_EN.md)

基于 **Rust + ONNX Runtime** 的流式 Zipformer-Transducer 离线语音识别 / 字幕框架。
输入 16 kHz 单声道 wav，输出文本（5000 词表，含中英文标点 token）与字级时间戳，整条链路本地跑完，不联网：

```
音频 → kaldi fbank → 流式 encoder（chunk 3840 ms）→ transducer greedy → 字级时间戳 → 文本 / SRT
```

两种交付形态，共用同一份 `xasr-core`：

| 形态 | 产物 | 用途 |
|---|---|---|
| 桌面 CLI | `xasr-cli`（约 2.3 MB） | 整段识别、整轨字幕、基准测试、对齐验证 |
| Android JNI | `libxasr_jni.so`（约 1.6 MB）+ `XasrNative.java` | App 内离线字幕引擎，只支持 arm64-v8a |

**当前生产模型是 `models/xasr-3840ms-int8-combo`（Swoosh 融合版）**：encoder 里 4 个 conv 簇和
57 个 FFN 簇被折叠成 65 个 `com.xasr` 算子，图从 6,259 节点降到 5,604 节点，桌面 60 s 音频
encode 快 23%，token 序列与文本和基础包完全一致。它要求运行时启用 `swoosh` 算子集（本仓库
默认 feature 已包含）。`models/xasr-3840ms-int8`（基础包）同时保留：只用标准 ONNX 算子，
拿到 ORT 1.27 就能跑，适合自行裁剪内核或换用其他运行时。

---

## 架构总览

![X-ASR 三层架构](docs/assets/architecture-layers.jpg)

整体按职责分三层，层与层之间只通过音频流、控制指令和中间张量耦合：上层不感知内核细节，下层不感知业务语义。

| 层 | 组成 | 职责与关键参数 |
|---|---|---|
| 交付入口 | `xasr-cli`、`xasr-jni` | 两个薄壳。CLI 面向整段识别与基准测试（约 2.3 MB，峰值约 300 MB）；JNI 面向 App 内离线字幕（arm64，约 1.6 MB，常驻约 275 MB）。只做参数解析和会话生命周期，音频与控制一律下沉给 core |
| 核心管线 | `xasr-core` | 单流串行：fbank → 流式会话 → Encoder → 解码。一条音频对应一个 `StreamSession`，不做多流并行——端侧优先要延迟与内存的可预测性，而不是吞吐 |
| 支撑加速 | `device`、`xasr-kernels`、`ctx` | 三条横切能力：线程与绑核调度、自定义融合算子、n-gram 上下文偏置 |

核心管线从上到下依次是四段：

1. **音频与 Fbank**：16 kHz 单声道，25 ms 窗 / 10 ms 移，80 维帧，逐位对齐训练侧特征，不做插值或重采样近似。
2. **流式会话（`stream.rs`）**：用基址偏移维护滚动音频窗口，只保留窗口内样本，长音频的内存占用不随总时长线性增长；连续 1.6 s（40 帧）静音判定为一个句端点，切句并回吐结果。
3. **流式 Encoder（`encoder.rs`）**：ONNX Runtime 动态加载、不静态链接；输入用 `TensorRef` 直接引用上游缓冲，省掉一次整块拷贝；115 个状态张量合计 3.96 MB，按 3840 ms 的 chunk 逐块前推并回写隐状态。
4. **解码与输出（`transducer` + `srt`）**：自适应批 Joiner 在若干帧上一次性打分，4096 条解码缓存兜住重复的历史前缀；输出 token 序列与字级时间戳，直接渲染成 SRT。

支撑层三条通道各自挂在不同环节上：

| 通道 | 挂载点 | 作用 |
|---|---|---|
| `device.rs` 调度 | 会话线程池 | 线程数在 `[3, 6]` 之间按机型选取，线程固定到大核避免迁移抖动；按电池温度 38 ℃ / 42 ℃ 两档下调线程数，温度由宿主传入（Rust 侧读不到电池温度） |
| `xasr-kernels` | Encoder 算子注册 | 6 类 `com.xasr` 融合算子注册进 ORT，覆盖模型图里 65 个节点，桌面 encode 快 23%，输出与基础包一致 |
| `ctx.rs` 语言模型 | 解码 logits | XNG1 格式的 3-gram stupid backoff，对 Joiner 输出做偏置，属于浅融合：不改图、词典与模型可独立替换 |

三处有意的取舍：

- **单流而非多流**：换来内存与延迟可预测，代价是并发要靠多进程或多实例，框架内不做流间调度。
- **零拷贝优先，但不强求**：encoder 输入走 `TensorRef`；状态槽回填是绕不开的一次拷贝，实测 0.093 ms/chunk（单 chunk 的 1.2%），因此没有引入 Ping-Pong 双缓冲——收益低于复杂度。
- **融合算子是可选加速**：`xasr-3840ms-int8`（基础包）只用标准算子，任何 ORT 1.27 都能跑；`combo` 包才依赖 `swoosh` 算子集。两条路径结果一致，前者留作对照与降级路径。

---

## 一、环境要求

| 依赖 | 版本 | 说明 |
|---|---|---|
| Rust | 1.80+（stable） | `rustup` 安装即可；仓库 `rust-toolchain.toml` 只声明 stable 通道 |
| ONNX Runtime | **1.27.x** | 运行时动态加载，框架不静态链接；64 位 |
| 模型包 | `xasr-3840ms-int8-combo` | 约 129 MB 压缩包，走 GitHub Release，仓库不含权重 |
| Android NDK | r26+ | 仅编译 `.so` 时需要 |
| ffmpeg | 任意较新版本 | 仅用于把 mp4/m4a 转成 16 kHz 单声道 wav |

内存：桌面峰值约 300 MB；Android 会话常驻约 275 MB。

---

## 二、桌面部署（约 5 分钟）

### 1. 取模型

```powershell
pwsh scripts/fetch_model.ps1          # Windows
./scripts/fetch_model.sh              # macOS / Linux
```

脚本会下载 Release 里的 zip，校验大小（128,877,185 B）与 SHA256，解压成
`models/xasr-3840ms-int8-combo/{encoder,decoder,joiner}.onnx + tokens.txt`，
再把 Release 附带的 `SHA256SUMS.txt` 取回来逐文件复核。校验不通过不会写盘；已有模型时直接跳过。

模型包由 GitHub Release 分发（仓库不含权重），该 Release 下有 3 个资产：

| 资产 | 内容 |
|---|---|
| `xasr-zh-en-zipformer2-chunk3840ms-int8-combo-onnxsim.zip` | 四个模型文件 + model_info，128,877,185 B |
| `SHA256SUMS.txt` | 逐文件哈希，`fetch_model` 用它做二次校验 |
| `model_info.txt` | 融合口径、规模与实测差异，与 [`docs/MODELS.md`](./docs/MODELS.md) 一致 |

发布页：[model-xasr-zh-en-chunk3840ms-int8-combo](https://github.com/HagimeLab/xasr-onnx-rs/releases/tag/model-xasr-zh-en-chunk3840ms-int8-combo)。
手动下载也可以，地址与逐文件校验值见 [`docs/MODELS.md`](./docs/MODELS.md)。
基础包 `xasr-3840ms-int8`（169,811,057 B，无自定义算子）仍在
[model-xasr-zh-en-chunk3840ms-int8mix](https://github.com/HagimeLab/xasr-onnx-rs/releases/tag/model-xasr-zh-en-chunk3840ms-int8mix) 发布页。

### 2. 编译

```bash
cargo build --release -p xasr-cli
# 产物：target/release/xasr-cli（Windows 为 xasr-cli.exe）
```

Windows 分两种情况：

- **装了 Visual Studio Build Tools**（默认 MSVC 工具链）：上面的命令直接可用，不需要任何本机配置。
- **没有 MSVC**：用 GNU 工具链 + MinGW，步骤是
  ```powershell
  rustup override set stable-x86_64-pc-windows-gnu
  # 让脚本探测本机 MinGW/NDK/ORT 并写入当前会话
  pwsh scripts/dev-env.ps1 -Apply
  ```
  也可以不用脚本，自己设等价的环境变量：
  ```powershell
  $env:CARGO_TARGET_DIR = "D:/build/xasr-target"                       # 可选：放到纯 ASCII 路径
  $env:CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER = "C:/path/to/mingw64/bin/x86_64-w64-mingw32-gcc.exe"
  $env:ORT_DYLIB_PATH = "C:/path/to/onnxruntime.dll"
  ```
  仓库本身不依赖任何本机绝对路径；`.cargo/config.toml` 只在想长期固定这些值时才有用（模板：`.cargo/config.example.toml`，不入库）。

常用环境变量一览：

| 变量 | 作用 | 谁用 |
|---|---|---|
| `CARGO_TARGET_DIR` | 构建产物目录（路径含中文时指到 ASCII 目录） | cargo |
| `CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER` | Windows GNU 的 linker | cargo |
| `CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER` | Android 交叉编译 linker | cargo / `build_android.*` |
| `ORT_DYLIB_PATH` | onnxruntime 动态库或所在目录 | `xasr-cli` / JNI |
| `XASR_JNI_PACKAGE` / `XASR_JNI_CLASS` | 生成 JNI 符号用的包名/类名（默认 `com.fan.shuatiku` / `XasrNative`） | `xasr-jni` 构建 |

`pwsh scripts/dev-env.ps1` / `source scripts/dev-env.sh` 会按本机情况把上面几项探测好。

### 3. 准备音频

CLI 只吃 16 kHz 单声道 PCM wav：

```bash
ffmpeg -i input.mp4 -ar 16000 -ac 1 -c:a pcm_s16le input16k.wav
```

### 4. 跑

```bash
# 整段识别，出文本 + SRT
xasr-cli decode --models models/xasr-3840ms-int8-combo --wav input16k.wav \
  --threads auto --txt out.txt --srt out.srt

# 整轨字幕（与 App 的 buildTrackCb 同一条路径：切句 + 尾块自动补静音）
xasr-cli track --models models/xasr-3840ms-int8-combo --wav input16k.wav \
  --threads auto --txt out.json
```

`track` 输出 `[{"s":0.3,"e":5.1,"t":"…"}, …]`，时间单位是秒。

### 5. ONNX Runtime 放哪

`--ort` 现在是**可选**的。不传时按以下顺序查找，找到即用：

1. 环境变量 `ORT_DYLIB_PATH`
2. 可执行文件同目录，及其 `lib/` 子目录（推荐：把 `onnxruntime.dll` / `libonnxruntime.so` 和 `xasr-cli` 放一起）
3. `--models` 指向的模型目录、当前目录
4. 系统库目录（Linux：`/usr/lib`、`/usr/local/lib` 等；macOS：`/opt/homebrew/lib` 等）
5. 最后交给系统加载器（PATH / ldconfig）

只想指定目录也行：

```bash
xasr-cli decode --models models/xasr-3840ms-int8-combo --wav a.wav --ort /opt/onnxruntime/lib
```

ORT 官方包在 [onnxruntime releases](https://github.com/microsoft/onnxruntime/releases)（取 1.27.x 的
`onnxruntime-*-x64` 压缩包），Python 环境里 `pip install onnxruntime==1.27.*` 后的
`site-packages/onnxruntime/capi/` 里也有对应的动态库，拷出来即可。

### 6. 自检（可选）

```powershell
pwsh scripts/setup-env.ps1          # Windows
./scripts/check-env.sh              # macOS / Linux
```

逐项检查工具链、ORT、模型四个文件、构建产物；缺什么会直接给出下一步命令。

---

## 三、命令行速查

```
xasr-cli <decode|stream|track> --models <dir> --wav <16k.wav> [选项]
```

| 参数 | 说明 |
|---|---|
| `--models <dir>` | 模型目录，需含 4 个文件 |
| `--wav <file>` | 16 kHz 单声道 wav |
| `--ort <path>` | ORT 库文件或所在目录；省略则自动查找 |
| `--threads <N\|auto>` | ORT 线程数；`auto` = 在线核/2，夹在 3..6 |
| `--txt <out>` | 文本；`track` 输出 JSON 分句 |
| `--srt <out>` | `decode` 输出 SRT |
| `--tail-pad <sec>` | 额外补尾静音。`track` 已补到 chunk 边界再加一个 chunk；`decode` 已默认补一个 chunk，一般不用，`--no-auto-pad` 可关闭自动补尾 |
| `--ep <kind>` | `cpu`（默认）\| `xnnpack` \| `nnapi` \| `nnapi-nocpu` |
| `--join-threads <N>` | joiner 会话线程数。离线 `decode` 用 4 更快；`track` 保持 1 |
| `--quiet` | 不打印统计，只写结果文件 |
| `-h/--help`、`-V/--version` | 帮助 / 版本 |

子命令差异：

- `decode`：先 fbank 全量、再 encode、再 greedy，适合整段识别与基准
- `stream`：按 `--chunk-ms`（默认 130）切片喂入，返回每步当前整句，用于观察中间结果
- `track`：整轨字幕，内部按最多 18 字切句，带进度回调，和 App 完全同一条实现

---

## 四、部署到 Android

端侧只有三样东西：`libxasr_jni.so`（Rust）+ `libonnxruntime.so`（1.27+，arm64-v8a）+ 模型目录。
**完整流程、Gradle 配置、Java 调用、调参、排错见 [`docs/DEPLOY_ANDROID.md`](./docs/DEPLOY_ANDROID.md)**，这里只列五步：

```powershell
# 1. 告诉构建脚本你的包名/类名（JNI 符号按它生成，源码不用改）
$env:XASR_JNI_PACKAGE = "com.your.app"
$env:XASR_JNI_CLASS   = "XasrNative"

# 2. 编 .so 到 jniLibs（脚本自动找 NDK；也可 -Ndk 指定）
pwsh scripts/build_android.ps1 -Out app/src/main/jniLibs/arm64-v8a
```

改完变量直接重编就行：`build.rs` 已声明 `rerun-if-env-changed`，Cargo 会自动重跑并重新生成
`jni_exports.rs`，同一个 target 目录下切换包名也不需要用 `cargo clean`。

3. 把 `android/XasrNative.java` 拷进工程，改 `package` / 类名与上面两个变量一致；
   ORT 的 `libonnxruntime.so` 放同目录。
4. 模型约 129 MB（压缩包），不要打进 APK：首次启动下载 zip → 解压到 `files/asr/xasr/` → 校验 SHA256。
5. 调用：

```java
XasrNative.ensureLoaded(ctx);
long h = XasrNative.create(modelDir, ortSoPath, 0 /*线程自适应*/, 8 /*joiner 批*/, true /*spin*/);
String json = XasrNative.buildTrackCb(h, pcm16kMono, 18, (done, total) -> !canceled);
// → [{"s":0.3,"e":5.1,"t":"..."}, ...]

// 长音频零拷贝：用 direct ByteBuffer 替代 float[]（JNI 直接读原生内存）
ByteBuffer bb = ByteBuffer.allocateDirect(pcm.length * 4).order(ByteOrder.nativeOrder());
bb.asFloatBuffer().put(pcm);
String json2 = XasrNative.buildTrackBuffer(h, bb, 18); // feedBuffer / buildTrackCbBuffer 同理
```

要点：`create()` 要读 155 MB encoder，耗时约 3.2 s，**长音频按 10 分钟切段复用同一个 handle**，
`buildTrackCb` 每次开头自动 `reset()`；`threads=0` 表示自适应；只支持 arm64-v8a；大核亲和默认关
（需要时在 `create()` 前调 `setPinAffinity(true)`）；
实时字幕不可行（160 ms 流式 RTF 约 2.0），产品形态是整段出字幕。

---

## 五、作为 Rust 库使用

```rust
use xasr_core::encoder::{open_session_tuned, EpKind, StreamingEncoder};
use xasr_core::stream::StreamSession;
use xasr_core::transducer::Transducer;

// 1) 先建 ORT 环境（load-dynamic：自己指定动态库路径）
let env = ort::init_from("path/to/onnxruntime.dll")?.build()?;

// 2) 三个会话 + encoder 包装（threads = 0 表示自适应；spin 一般开）
let enc = StreamingEncoder::new(open_session_tuned(&env, enc_path, threads, EpKind::Cpu, true)?)?;
let dec = open_session_tuned(&env, dec_path, 1, EpKind::Cpu, true)?;
let join = open_session_tuned(&env, join_path, 1, EpKind::Cpu, true)?;
let tr = Transducer::new(dec, join, tokens_path)?;   // tokens_path: &str

// 3) 整轨字幕，回调返回 false 即可取消
let mut sess = StreamSession::new(enc, tr)?;
let segs = sess.build_track_cb(&pcm, 18, |done, total| true)?;
```

模块划分：`fbank`（kaldi 对齐）、`encoder`（会话与执行后端）、`transducer`（greedy 解码）、
`stream`（流式 / 整轨）、`srt`（时间戳与断句）、`wav`（读取）、`device`（线程与大小核策略）。
`xasr-kernels` 是 `com.xasr` 融合算子集合：生产包 combo 依赖其中的 `swoosh` 算子，
基础包不需要。默认 feature 全开，加载基础包不受影响；要裁剪体积可以用
`default-features = false` 再按需打开。

---

## 六、性能参考

**桌面 x86（12 核，`--threads 6`，60 s 音频）**

| 模型 | encode 相对耗时 | encode RTF | 说明 |
|---|---:|---:|---|
| `xasr-3840ms-int8`（基础包） | 1.00×（基准） | 0.014 | 只用标准 ONNX 算子 |
| `xasr-3840ms-int8-combo`（生产） | **0.77~0.79×** | 0.011 | 65 个 `com.xasr` 算子，需 `swoosh` |

绝对值随 CPU 频率、功耗墙和后台负载波动很大：同一台机器不同时段测，两个包会整体一起变快或变慢
（combo 既测过 663~687 ms，也测过 823~838 ms），所以这里只给相对值，比值稳定在 −21~23%。
要报绝对值就以本机三次中位数为准，别跨机器、跨天直接比。

两包 token 序列相同，识别文本一致或只差标点 / 个别近音字；combo 约 6~9% 的 token 时间戳差 1 帧（40 ms）。
提速来自把 61 个 elementwise 簇折成单 pass，再配 AVX2 的 exp/log 向量化；没有 AVX2 的老 CPU
会退回标量路径，融合包反而比基础包慢，这类机器直接用基础包。

**移动端（M600 Pro，Android 11，60 s 音频）**

| 配置 | 模型加载 | 整轨耗时 | RTF |
|---|---:|---:|---:|
| 3840 ms chunk + int8 基础包 | 3.2 s | 7.2~7.4 s | 0.12 |
| 1920 ms chunk + int8 上一版 | 3.2 s | 8.3 s | 0.14 |

**2026-12-03 真机复测**（设备充电中、电池约 34 °C、后台 load 4~9，绝对值偏慢，只看比例）：

- `decode`，60.9 s 中文，`--threads 6 --join-threads 4`：基础包 6.8 / 7.5 / 7.6 / 8.2 s（中位 **7.6 s**），combo 5.9 / 6.2 / 6.5 / 7.0 s（中位 **6.4 s**），**−16%**
- 60 s 英文：基础 7.0 / 7.0 s，combo 6.0 / 6.9 s，−8~14%
- 文本：两包逐字相同，中文输出与桌面端一致
- `track`（App 同路径）：4/4 跑到 60.44 s，尾句完整（“…我们下期再见”），旧库只到 57.6 s；耗时受热影响在 9~18 s 间漂，不作性能口径
- App 内（新 `libxasr_jni.so` + debug 包，`asrBenchTrack` 同一段 60.9 s 中文）：`segs=10`，尾段 `[57.8-60.44] …天的节目我们下期再见`，热态 rtf 0.28
- ARM 上的收益小于 x86 的 23%（1920 同构包历史为 8~10%），与 NEON 没有 AVX2 那套 exp/log 向量化相符

**2026-12-04 第二台真机**（HUAWEI Mate 30 Pro / LIO-AN00，Android 12，Kirin 990；
8 核 = 4×A55 1.95 GHz + 2×A76 2.36 + 2×A76 2.86；电池 100%、30~31 °C，未热降频）：

| 配置 | `decode` encode（4T，60.9 s 中文） |
|---|---:|
| combo | 1.73~1.78 s（中位 **1.75 s**） |
| 3840 ms int8 基础包 | 1.93~2.12 s（中位 **1.97 s**） |

- 交错 4 轮，**−11%**；60 s 英文 1.74 vs 1.95 s，同为 −11%
- 线程扫描（combo）：1T 3.78 s / 2T 2.34 / 3T 1.98 / **4T 1.74** / 6T 2.00 / 8T 2.55，
  `--threads auto` 落 4 正好是最优点
- 文本两包 md5 相同、分句边界一致；`track` 尾段 `[53.84-60.44] …感谢收听今天的节目我们下期再见` 完整
- App 内（debug 1.1.9 + 新 `libxasr_jni.so`，`asrBenchTrack`）：`segs=10`、`ms=3455`（含约 1.1 s 建会话），
  rtf 0.057，尾段 `[57.8-60.44]` 完整
- 该机比 M600 Pro 快约 3.7×（1.75 vs 6.4 s）；combo 相对收益 11%，低于 M600 Pro 的 16%，
  说明老 A76 的 NEON 吞吐也吃不满融合包的访存优化

- 时间几乎全花在 encoder；`decode` 的 greedy 段只有 50~60 ms。
- **加速来自模型导出、量化与图融合，不来自"用 Rust 重写"**：同模型下 Rust 与 sherpa-onnx
  差距 ≤2%；chunk 加大、MatMul-int8/Conv-fp32 混合精度、onnxsim、Swoosh 融合才是主要来源。
  推导过程与实测边界见 [`experiments/docs/PERF_BOUNDARY.md`](./experiments/docs/PERF_BOUNDARY.md)。

调参建议：

| 场景 | 建议 |
|---|---|
| 桌面离线 | `--threads auto` 或物理核数；`--join-threads 4` |
| 手机 App | `threads=0`、`batch=8`、`spin=true`，大核亲和默认开 |
| 跑不出参考值 | 先确认用的是 combo 包、CPU 支持 AVX2（`--version` 里会打印）、线程真的落成 `auto`、设备没被别的负载占着 |

---

## 七、验收

四层，缺一层都不算"生产就绪"：

| 层 | 内容 | 命令 |
|---|---|---|
| L0 | 编译 / 单测 / clippy | `pwsh scripts/ci.ps1` |
| L1 | 同模型同线程逐位回归（fbank / encoder / tokens / 文本） | `pwsh scripts/parity.ps1 -Wav 60s.wav -Models models/xasr-3840ms-int8-combo -Threads 6 -Update` |
| L2 | ≥50 条 / ≥60 分钟 / ≥5 域 的 CER | `python experiments/tools/eval_vs_cloud.py …` |
| L3 | op 级 profile、CPU 秒、RSS、30 分钟稳定性 | `python experiments/tools/prof_sum.py …` |

单条音频逐位通过不算精度证明；墙钟不足以判 <5% 的差异，只认节点级 profile。
口径、报告 JSON 格式见 [`docs/ACCEPTANCE.md`](./docs/ACCEPTANCE.md)。

CI（[`.github/workflows/ci.yml`](./.github/workflows/ci.yml)）在 `ubuntu-latest` 上复刻 L0 的
fmt / clippy / test / check，并额外跑一次
`cargo check -p xasr-jni --target aarch64-linux-android`——只做类型检查、不需要 NDK 链接器，
用来守住 `#[cfg(target_os = "android")]` 分支不被改坏。徽章见页首。

---

## 八、常见问题

**`无法加载 ONNX Runtime`**
库路径不对、版本低于 1.27、或位数/架构不符。把对应平台的动态库放到 `xasr-cli` 同目录，
或设 `ORT_DYLIB_PATH`，或用 `--ort` 指定目录。

**`模型目录缺少 tokens.txt`**
`--models` 指错目录，或 zip 没解开。四个文件必须平铺在同一个目录里。

**最后一句被吞**
`decode` 尾块不足一个 chunk 时需要 `--tail-pad 2.1`；`track` 和 JNI 已按
`decode_chunk_len` 补到 chunk 边界、再多补一个 chunk 作右上下文，不需要处理。
更新过 `libxasr_jni.so` 后仍丢尾句，先确认 App 用的是新库（旧库只补到边界）。

**Android `UnsatisfiedLinkError`**
ABI 没打进 APK（只允许 `abiFilters "arm64-v8a"`），或包名与 JNI 符号不一致，
用 `scripts/rename_jni_package.ps1` 统一改后重新编译。

**Windows 编译报 `os error 193` / `ld` 打不开中文路径**
前者是 NDK 的 `*-clang` 是 sh 脚本，用 `build_android.ps1`（内部走 `clang.exe`）；
后者把 `target-dir` 指到纯 ASCII 路径，见 `.cargo/config.example.toml`。

**跑出来比参考值慢很多**
确认不是 1920 老模型、`--threads` 不是被显式压到 4（12 核机）、设备没在降频。

---

## 九、仓库结构

```
crates/xasr-core/        推理链路：fbank / encoder / transducer / stream / srt / wav / device
crates/xasr-kernels/     com.xasr 融合算子（可选，发布模型不需要）
crates/xasr-cli/         桌面 CLI 与诊断 examples
crates/xasr-jni/         Android JNI（导出 create/feed/feedBuffer/finish/buildTrack/buildTrackBuffer/buildTrackCb/buildTrackCbBuffer/cut/reset/destroy 等）
android/                 Java 桥 XasrNative.java，可直接拷进 App 工程
scripts/                 fetch_model / setup-env / dev-env / build_android / parity / ci / models_manifest
docs/                    MODELS / DEPLOY_ANDROID / ACCEPTANCE / INVARIANTS / ROADMAP / RELEASES
experiments/             实验脚本与实验记录（部署不需要，见 experiments/README.md）
tests/golden/            L1 逐位回归基线（只存哈希）
models/                  模型权重，gitignore，走 Release 分发
```

> `experiments/` 下的脚本是当时的实验留存，里面保留了那台机器的绝对路径
> （如 `C:/xasr-target/...`、Python 环境里的 ORT 路径），只作复现记录，不参与构建。
> 构建与部署只依赖 `crates/`、`scripts/`、`docs/`；这些地方不含任何本机绝对路径。

文档索引：

| 文件 | 内容 |
|---|---|
| [`docs/DEPLOY_ANDROID.md`](./docs/DEPLOY_ANDROID.md) | Android 全流程：编译 .so、Gradle、模型下发、Java 接入、调参、排错 |
| [`docs/MODELS.md`](./docs/MODELS.md) | 模型包、SHA256、加载规则、失败排查 |
| [`docs/ACCEPTANCE.md`](./docs/ACCEPTANCE.md) | 四层验收、测量规范、报告格式 |
| [`docs/INVARIANTS.md`](./docs/INVARIANTS.md) | 时间轴 / 状态张量 / fbank 等实现约束，改链路前必读 |
| [`docs/ROADMAP.md`](./docs/ROADMAP.md) · [`docs/RELEASES.md`](./docs/RELEASES.md) | 计划与发布记录 |
| [`experiments/README.md`](./experiments/README.md) | 融合 / 量化 / 评测脚本与实验结论 |

---

## 十、已知限制

- CLI 只吃 16 kHz 单声道 wav；mp4/m4a 解码在 App 侧或先用 ffmpeg 转换。
- 无 VAD；静音占比低，切段反而伤精度，已判定不做。
- 实时字幕不可行（160 ms 流式 RTF 约 2.0），产品形态是整段出字幕。
- 精度弱项：快语速喜剧 / 俚语、纯音乐等域外内容。
- 性能结论主要来自一台 M600 Pro 与一台 12 核 x86；8 核、带 i8mm 的机型未做设备矩阵验证。
- 真机只在 M600 Pro（Android 11）与 Mate 30 Pro（Android 12）上测过，未覆盖带 i8mm 的新核；
  x86 上不支持 AVX2 的机器会自动退回标量路径，融合包比基础包慢。
- 融合包与基础包在 x86 上 token 与文本一致，但时间戳有少量 ±1 帧抖动，需要绝对时间轴稳定的场景请用基础包做基线。
- macOS 走同一套源码，未在真机验证。

## 许可

MIT许可，见 [`LICENSE`](./LICENSE)。

# 部署到 Android App

本框架的端侧形态就是一个 `.so`（`libxasr_jni.so`，Rust）+ 一份 ONNX 模型 + 一个 Java 桥。
下面是从零接入一个 Android 工程的完整步骤，全部命令都在这台机器上验证过。

> 参考实现：`GIme` 的 `AsrEngine` / `TrackBuilder` / `TrackPost` 三件套（把 Rust 结果拼成字幕轨）。
> 本文只讲“怎么把框架跑起来”，字幕排版逻辑按你们自己的产品改。

---

## 0. 前置条件

| 依赖 | 版本 | 说明 |
|---|---|---|
| Rust | 1.80+ | `rustup target add aarch64-linux-android` |
| NDK | r26+（r28c 实测） | 编译 `.so`；`scripts/build_android.*` 会自动找 `-Ndk` / `ANDROID_NDK_HOME` / Android SDK 里的 `ndk/` |
| ONNX Runtime | **1.27.x（arm64-v8a）** | 运行时动态加载，框架不静态链接；ort crate 用的是 api-27 |
| 模型包 | Release 里的 zip | `models/xasr-3840ms-int8-combo`，压缩包约 129 MB，**不要打进 APK**；`scripts/fetch_model.*` 一键取 |

---

## 1. 编译 `libxasr_jni.so`

```powershell
# Windows
pwsh scripts/build_android.ps1 -Out app/src/main/jniLibs/arm64-v8a

# macOS / Linux
NDK=/path/to/android-ndk-r28c ./scripts/build_android.sh -o app/src/main/jniLibs/arm64-v8a
```

脚本做的事：找 NDK → 设 `CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER`
（Windows 额外传 `-Clink-arg=--target=aarch64-linux-android30`）→
`cargo build --release -p xasr-jni --target aarch64-linux-android`
→ 把 `libxasr_jni.so` 拷到指定目录。target 目录由 cargo 自己解析，仓库里没有写死的路径。

手动等价命令：

```bash
export ANDROID_NDK_HOME=/path/to/android-ndk-r28c
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android30-clang
cargo build --release -p xasr-jni --target aarch64-linux-android
```

产物约 1.6 MB（LTO + strip 后）。**只支持 arm64-v8a**：框架用到 NEON 与 64 位地址，v7a 未验证。

> Windows 的 NDK 包里 `aarch64-linux-android30-clang` 是没有扩展名的 sh 脚本，cargo 直接 exec 会报
> `os error 193`（不是有效的 Win32 应用程序）。所以脚本统一用 `clang.exe`，目标三元组通过
> `CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS=-Clink-arg=--target=aarch64-linux-android30` 传；
> 自己写命令时也照这个来。

---

## 2. 放进工程

```
app/src/main/jniLibs/arm64-v8a/
├── libxasr_jni.so          # 第 1 步产物
├── libonnxruntime.so       # ORT 1.27.x 官方 Android 包里的 arm64-v8a 版本
└── (可选) libc++_shared.so # 视你的 NDK/ORT 组合而定
```

`build.gradle` 里确认 ABI 与解压策略：

```gradle
android {
    defaultConfig {
        ndk { abiFilters "arm64-v8a" }
    }
    packagingOptions {
        jniLibs { useLegacyPackaging = true }   // extractNativeLibs=true
    }
}
```

`useLegacyPackaging = true` 会更省事：`.so` 被解压到 `nativeLibraryDir`，`initOrt()` 直接拿绝对路径即可；
设为 false 时框架也会退回按库名加载（`libonnxruntime.so`），但个别 ROM 上动态加载器解析不到，建议 true。

---

## 3. 放模型

模型 170 MB，别打进 APK（Google Play 单 APK 上限、以及首次安装体积）。推荐首次启动下载：

```
<app files>/asr/xasr/encoder.onnx    155.9 MB
<app files>/asr/xasr/decoder.onnx     11.3 MB
<app files>/asr/xasr/joiner.onnx       2.6 MB
<app files>/asr/xasr/tokens.txt       58.8 KB
```

```bash
curl -L -o xasr.zip https://github.com/HagimeLab/xasr-onnx-rs/releases/download/\
model-xasr-zh-en-chunk3840ms-int8mix/xasr-zh-en-zipformer2-chunk3840ms-int8mix-onnxsim.zip
# zip 内 4 个文件在根目录，解压到 files/asr/xasr/
```

下发时务必校验（防半包）：

```
size   169,811,057 B
sha256 0f7c9c45e5aeb2081718ca650b0cd1f6feae7144c349a829ecdebdb1d73edc33
```

> 模型目录可以随便放，`create()` 收的是绝对路径。文件名必须精确（加载器按名字找）。

---

## 4. 接入代码

### 4.1 拷 Java 桥

`android/XasrNative.java` 是这份 `.so` 的完整绑定，直接拷进工程。

**包名不写死在源码里**：14 个原生符号由 `crates/xasr-jni/build.rs` 按构建时的
`XASR_JNI_PACKAGE` / `XASR_JNI_CLASS` 生成（默认 `com.fan.shuatiku.XasrNative`）。

```powershell
$env:XASR_JNI_PACKAGE = "com.your.app"
$env:XASR_JNI_CLASS   = "XasrNative"
pwsh scripts/build_android.ps1 -Out app/src/main/jniLibs/arm64-v8a
# 产物里就是 Java_com_your_app_XasrNative_create 等 14 个符号
```

接别人的工程时只改这两个变量 + Java 文件的 `package`/类名，不需要动 Rust 源码。
`build.rs` 里已经写了 `cargo:rerun-if-env-changed=XASR_JNI_PACKAGE/XASR_JNI_CLASS`，
所以同一工作区里改完变量直接 `cargo build` 就会重跑构建脚本、重新生成符号，不用 `cargo clean`。
历史上那个 `scripts/rename_jni_package.ps1` 现在只是个辅助：帮你改 `android/XasrNative.java`
的包名，并提示构建要用的变量。

### 4.2 加载 + 建会话

```java
String err = XasrNative.ensureLoaded(ctx);      // 加载 libxasr_jni.so + initOrt
if (err != null) throw new IllegalStateException(err);

long h = XasrNative.create(
        modelDir.getAbsolutePath(),             // files/asr/xasr
        ortSoAbsolutePath,                      // nativeLibraryDir/libonnxruntime.so
        0,                                      // threads: 0 = 自适应（核数/2，3~6）
        8,                                      // joiner 批：8 是实测最优
        true);                                  // spin: true（端侧降延迟）
if (h == 0) throw new IllegalStateException("create failed");   // 失败原因看 logcat "xasr-jni"
```

`create()` 会读模型、建三个 ORT 会话，**耗时 3.2 s 左右**（155 MB encoder）。
生产上必须复用句柄：长视频按 10 分钟切段，同一 handle 连跑，`buildTrack` 每次开头会 `reset()`。

大核亲和默认关；要开必须在 `create()` **之前**调：

```java
XasrNative.setPinAffinity(true);    // 返回上一状态
```

整段 PCM 零拷贝（推荐长音频用，避免 Java `float[]` 再拷进 Rust 堆）：

```java
ByteBuffer bb = ByteBuffer.allocateDirect(pcm.length * 4).order(ByteOrder.nativeOrder());
bb.asFloatBuffer().put(pcm);
String json = XasrNative.buildTrackBuffer(h, bb, 18);
// 流式：String text = XasrNative.feedBuffer(h, bb);
// 需要传子区间时先 bb.position(off * 4); bb.limit(end * 4); 再传 bb.slice()。
```

JNI 只读取 direct buffer 的地址与容量，忽略 Java 侧 position/limit；buffer 必须按
`ByteOrder.nativeOrder()` 存 float32，调用期间保持存活且不修改。旧的 `float[]` 接口仍保留。
`buildTrackBuffer` / `buildTrackCbBuffer` / `feedBuffer` 的输出与 `float[]` 版本一致；
格式错误（非 direct、容量不是 4 的倍数、未对齐）返回空结果且 `lastErrorCode() == 2`。

### 4.2.1 句柄的线程模型（务必遵守）

`handle` 在 Rust 侧是 `Box::into_raw` 的裸指针，每个方法都直接 `&mut *handle`，**没有锁**：

- 同一 handle 的任意两个调用**不能并发**（feed / feedBuffer / finish / buildTrack / buildTrackBuffer / buildTrackCb / buildTrackCbBuffer / cut / reset / destroy），必须串行。
- 典型形态：一条识别线程串行跑 `buildTrackCb`，UI 线程只读进度；**不要**识别中从别的线程 `destroy`，会 use-after-free。
- 取消走 `ProgressCb` 返回 `false`（原生侧 `TrackCanceled` 安全收尾、返回 `"[]"`，handle 可继续用），不要用 destroy 当取消。
- `destroy` 必须在该 handle 的所有调用返回之后、且只调一次；销毁后再用该 handle 是未定义行为。
- 多个 handle 互不影响，可一 handle 一线程并行，但每个 handle 仍串行。
- 回调是在调用线程的 JNI 栈内**同步**执行的：**回调里不能再调本类任何 handle 方法**（此时原生侧正持有 `&mut`）。
- `ensureLoaded` 失败不会永久锁死（只有成功才置 `sLoaded`），补 `.so` / 修权限后可直接重试；
  但 ORT 环境是进程级 `Once`，`.so` 已加载而 ORT 初始化失败时需要重启进程。最近一次失败原因见 `lastLoadError()`。

不想手工配对 destroy 时用 `XasrNative.Session`（`AutoCloseable`）：

```java
try (XasrNative.Session s = XasrNative.Session.create(ctx, modelDir, 0, 8, true)) {
    String json = s.buildTrackCb(pcm, 18, (done, total) -> !canceled);
}
```

### 4.3 一次整段字幕

```java
// pcm: 16 kHz / 单声道 / float[-1,1]，至少 1 秒
String json = XasrNative.buildTrackCb(h, pcm, 18, (done, total) -> {
    progressBar.setProgress(done * 100 / total);
    return !canceled;          // 返回 false = 立即中止（取消按钮）
});

// [{"s":0.3,"e":5.1,"t":"..."}, ...]
```

- `maxChars=18` 是“满 N 字强制切句”的阈值，和实时链路一致；想更细的条，客户端再按标点二次切。
- 尾巴不足一个 chunk 时框架会**自动补静音**：补到 chunk 边界，再多补一个 chunk 作右上下文（2026-12-03 修正），不需要自己 `--tail-pad` 那种手工处理。
- 返回的 JSON 时间是**字符级插值前的整段**，要上屏建议按“碎片 → 整句 → 按宽度分行”再排一次（见 GIme 的 `TrackPost`）。

### 4.4 流式（实时字幕）

```java
XasrNative.reset(h);
String text = XasrNative.feed(h, pcmChunk);   // 每次 ~0.13 s，返回当前整句文本
XasrNative.cut(h);                            // 断句：保留状态，当前句下次从头显示
String tail = XasrNative.finish(h);           // 收尾，吐出最后一句
```

---

## 5. 参数与预期性能

M600 Pro（12 核：A55×6 + A75×6，Android 11）上，60 s 中文口播：

| 配置 | load | 单段识别 | rtf |
|---|---:|---:|---:|
| 3840ms chunk + int8（当前模型） | 3.2 s | **7.2~7.4 s** | **0.12** |
| 1920ms chunk + int8（上一版） | 3.2 s | 8.3 s | 0.14 |

内存：会话常驻约 **275 MB**（encoder 155 MB + 三会话工作区）；建议 `android:largeHeap` 不必须，但 512 MB 以下低端机要评估。

调参建议：

| 参数 | 建议 | 说明 |
|---|---|---|
| `threads` | `0`（自适应） | 规则：在线核/2，上限 6、下限 3；12 核机落 6、8 核机落 4 |
| `batch` | `8` | joiner 批；改成 1 会慢，32 无收益 |
| `spin` | `true` | 低端机烫手可关，省电但延迟升 |
| 大核亲和 | 默认开 | 建 encoder 会话时把 ORT 工作线程钉到大核；App cpuset 只有 cpu0-7 时自动退化为“只钉自己” |

---

## 6. 常见问题

**`System.loadLibrary("xasr_jni")` 抛 UnsatisfiedLinkError**
ABI 没打进去或只打了 v7a。确认 `abiFilters "arm64-v8a"`、`jniLibs/arm64-v8a/libxasr_jni.so` 存在。

**`java.lang.UnsatisfiedLinkError: No implementation found for ... XasrNative.create`**
包名/类名与编译 `.so` 时的 `XASR_JNI_PACKAGE` / `XASR_JNI_CLASS` 对不上。
用 `llvm-nm -D libxasr_jni.so | grep Java_` 看实际符号，再按符号调整 Java 的 `package`/类名，
或设好变量重新编 `.so`。

**`initOrt` 返回 `ERR ...`**
`libonnxruntime.so` 路径不对或版本低于 1.27。框架用 `load-dynamic` 加载，必须是 1.27+ 的 Android 包，
且与 `.so` 同 ABI。若 App 里另有 ORT AAR，注意别装了两份同名 `.so`。

**`create()` 返回 0**
看 logcat tag `xasr-jni`：常见是模型文件缺失/文件名不对，或 encoder metadata 里没有 `T`/`decode_chunk_len`
（说明拿到的不是本框架导出的包）。

**首次识别很慢（>10 s / 60 s）**
多半是模型没跑 onnxsim（节点 1.2 万 vs 6 千，加载和推理都会退化）。用 Release 里那份，别自己重导后跳过 onnxsim。

**尾句丢失**
2026-12-03 二次修正之前的 `libxasr_jni.so` 会丢（只补到 chunk 边界，尾部还差一个 chunk 的右上下文）；
更新到本次构建即可，`build_track_cb` 现在补到边界再加一个 chunk。

---

## 7. 最小可跑清单

1. 取模型：`pwsh scripts/fetch_model.ps1`（或 `./scripts/fetch_model.sh`）
2. `pwsh scripts/build_android.ps1 -Out <jniLibs>/arm64-v8a`
3. 拷 ORT 1.27 `libonnxruntime.so` 同目录
4. 拷 `android/XasrNative.java`（包名对齐）
5. 把 `models/xasr-3840ms-int8-combo` 四个文件下发到 `files/asr/xasr/`（首次启动下载 zip，校验 sha256）
6. `ensureLoaded` → `create(线程0, 批8, spin=true)` → `buildTrackCb(pcm, 18, cb)`

# 实现约束（改推理链路前先读）

这几条是逐位对齐与时间轴正确性的前提。它们不是风格建议，改了会直接表现为
「时间戳错一半」「最后一句被吞」「encoder 输出对不上基线」。

## 一、时间轴

1. **`pl` 自己维护**，每步 `+= decode_chunk_len`（当前包 384；早期 160ms 模型是 16、1920ms 是 192）。
   不要用模型返回的 `new_processed_lens` 递推——它只 +8，会让时间轴错位一半。
2. **帧率**：每个 encoder 步输出 4 帧、40 ms/帧，时间戳 = 帧号 × 0.04 s。
3. **尾部**：凑不满一个 encoder window（当前模型 `T=397` 帧，约 3.97 s）的尾帧会被丢弃；
   在意句尾就补静音帧。`track` 与 JNI 的 `buildTrackCb` 补到 chunk 边界后**再加一个 chunk**
   （右上下文，2026-12-03 修正：只补到边界时 60.92 s 音频仍丢最后 3.3 s），
   CLI 的 `decode` 默认自动补一个 `decode_chunk_len`（`--tail-pad` 只额外加余量）。

## 二、状态与批次

4. 状态张量**全零初始化**，`batch = 1`；输出 `new_*` 按名字（去掉 `new_`）回填到输入状态。
5. joiner 会话线程数：App 的 track 交错路径保持 1（多线程反而慢），离线 `decode` 可用 `--join-threads 4`。

## 三、fbank

6. 边界必须 **reflect**；**预加重必须帧内做**，不能跨帧。
7. fbank 的循环下标刻意与 kaldi 参考实现同构：改成迭代器会改变浮点累加顺序，
   逐位对齐就没了（`crates/xasr-core/src/fbank.rs` 顶部有说明）。

## 四、模型与算子

8. 生产包 `xasr-3840ms-int8-combo` 的 encoder 含 65 个 `com.xasr` 节点（`SwooshPre/Post/LFull`），
   加载它的构建必须打开 `swoosh` feature 并注册算子域；基础包 `xasr-3840ms-int8` 只用标准 ONNX 算子，
   两种包可以共存，靠 `--models` 选择。
9. 模型与算子必须同版本发布：关掉 feature 后加载引用该算子的模型会直接报 `not implemented`。
10. 融合核的 exp/log 必须按平台走向量化实现：aarch64 用 NEON（`vexpq`/`vlogq`），
    x86_64 用 AVX2（`vexp8`/`vlog8`），没有 AVX2 才允许退回标量 libm。

## 五、线程与亲和

11. 线程规则在 `crates/xasr-core/src/device.rs`：在线核/2，夹在 3..=6；≥38℃→4、≥42℃→3。
    真机实测大核亲和无稳定收益，CLI 的 `--pin` 只留作诊断，JNI 默认关。

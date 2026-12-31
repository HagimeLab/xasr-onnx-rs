# 流式 fbank 对齐与 track 补尾修复记录（2026-12-31）

分支：`fix/stream-fbank-and-tail-pad`  
提交：`7b02cb7`（fbank 对齐）、`e6466b0`（补尾单位）

## 一、修复内容

### 1. 流式 fbank 首帧偏移与帧记账（`crates/xasr-core/src/fbank.rs`）

- 问题：`compute_range` 用 `frame * 160 - 200` 取窗，而整段 `compute` 在
  `snip_edges=false` 下首帧窗口起点是 `frame_shift/2 - frame_length/2 = -120`，
  流式路径整体晚 5 ms；首帧 reflect 路径和 `first_ok/fbank_frames` 记账也未与整段统一。
- 修复：抽出 `frame_offset()` 与共享的 `frame_logmel()`，`compute` 和 `compute_range`
  使用同一取窗公式与同一套单帧预处理；流式首帧按 reflect 取值，滚动回收后仍与整段逐位一致。
- 回归单测：
  - `compute_range_matches_compute_including_first_reflect_frame`
  - `streaming_fbank_recycling_matches_whole`
  两个测试均对整段 `KaldiFbank::compute` 做 f32 严格 `assert_eq!`。

### 2. `build_track_cb` 补尾样本数（`crates/xasr-core/src/stream.rs`）

- 问题：`decode_chunk_len` 的单位是 10 ms fbank 帧，一个 chunk 应为
  `384 * 160 = 61,440` 样本（3.84 s）；原实现用了 `chunk_frames * 640`，
  补尾长度为 15.36 s，多补 3 个 chunk。
- 修复：新增 `tail_pad_for_frames(len, chunk_frames)`，按 `chunk_frames * 160` 计算；
  新增单测 `track_tail_pad_uses_fbank_frame_scale`（3840 ms 模型：60.92 s 音频补 69,760 样本，
  5 s 音频补 104,320 样本）。

## 二、回归结果

### L0（本机 GNU 工具链）

- `cargo fmt --all -- --check`：通过
- `cargo test --workspace`：全部通过
  - `xasr-core` 17/17（含新增 3 个单测）
  - `custom_ops` 2/2、`xasr-jni` 1/1、`xasr-kernels` 3/3
- `cargo clippy -p xasr-core --lib --tests`：无警告

### L1 真机（M600 Pro / 20210188 / Android 11）

旧二进制（`xasr-cli-new`，`--tail-pad 3.84`）vs 新二进制（`xasr-cli-fix`）decode 60.92 s：
`fbank_frames=6476 enc_frames=1536 tokens=221`，text/fbank/enc/tokens 四层 md5 全部一致。
JNI 新库 `libxasr_jni_fix.so` 真机 `dlopen OK`、`dlsym 11/11`。

### L3 真机 track A/B

同机同模型（combo，4 线程）新旧 track：各条均变快；v1~v4 + ext 五条总耗时 209.6 s → 201.3 s：

| 音频 | 旧 track | 新 track | RTF 旧→新 |
|---|---:|---:|---:|
| zh1s (1.0 s) | 2,998 ms | **540 ms** | — |
| zh2 (40.57 s) | 6,740 ms | **4,950 ms** | — |
| zh60s (60.92 s) | 8,232/8,559 ms | 8,142/7,336 ms | 0.135~0.140 → 0.120~0.134 |
| v1 (200.62 s) | 26,752 ms | 26,137 ms | 0.133 → 0.130 |
| v2 (301.00 s) | 38,720 ms | 38,036 ms | 0.129 → 0.126 |
| v3 (357.45 s) | 47,651 ms | 45,961 ms | 0.133 → 0.129 |
| v4 (127.76 s) | 19,019 ms | 16,443 ms | 0.149 → 0.129 |
| ext (559.34 s) | 77,411 ms | 74,723 ms | 0.138 → 0.134 |
| zh600s (609.24 s) | — | 74,152 ms | 0.122（81 段，尾句完整） |

### L2 CER（50 条切片 / 72.28 分钟 / 8 域）

原 `experiments/tests/acc_20261119` + `experiments/notes` 的云端参考文本已丢失；
改用 B 站官方 AI-zh 字幕（独立 ASR，非人工金标准）重建评测集，全文归一化口径同
`experiments/tools/eval_vs_cloud.py`。50 条切片来自 11 条视频，按字幕间隙并吸附局部静音切分，
按预先定义的可用语音规则（基线 CER ≤ 50% 且参考字数 ≥ 100）剔除 5 个域外/高噪/说唱/过短片段。
音频、参考与旧新输出保存在 `C:\xasr-target\testdata\eval_clips_t78\`，
完整报告为 `report_l2_50.json`（`refs/`、`refs_new/` 存放字幕 JSON；均为仓库外实验产物）。

测试环境：host x86_64 Windows，4 线程，模型 `xasr-3840ms-int8-combo`，ORT 1.28.2；
旧二进制为父提交 `a7a9441` release 构建，新二进制为修复分支 release 构建。

| 指标 | 旧 track | 新 track | 变化 / 判据 |
|---|---:|---:|---|
| 条数 / 时长 / 域 | — | **50 / 72.28 min / 8** | ≥50 / ≥60 min / ≥5 ✅ |
| micro CER | 10.587% | **10.613%** | **+0.026 pp ≤ +0.2 pp ✅** |
| macro CER | 12.513% | 12.582% | +0.069 pp |
| S / D / I | 1061 / 726 / 254 | 1069 / 718 / 259 | — |
| 单条最大变化 | — | **+1.99 pp** | ≤ +3 pp ✅ |

分域变化（pp）：美食 +0.25、访谈 +0.13、历史 +0.03、科技 +0.27、游戏 −0.74、
口语对话 +0.47、财经 −1.23、喜剧 +0.77；共 19,279 参考字。

补充口径：
- 11 条整视频（79.95 min / 9 域，未切片）：micro CER 14.18% → 14.26%（+0.09 pp），单条最大 +1.53 pp。
- 以同模型整段 `decode` 为代理参考（4 视频 + ext）：旧 track micro CER 4.67% → 新 track 1.95%
  （−2.72 pp，5/5 条更接近整段解码）。

结论：L2 50 条评测集通过 ACCEPTANCE 阈值；注意参考为 B 站 AI 字幕而非原云端逐字稿/人工金标准，
且 L2 跑在 x86_64 host，真机已完成 L1 与 track A/B。

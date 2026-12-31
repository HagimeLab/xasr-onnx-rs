# 路线图与决策记录

本文件是项目的“待办 + 已决事项”。新的实验结论先改这里，再改 `README.md` 的状态摘要。

---

## 一、本次已落地（2026-11-23）

| 项 | 内容 | 验收 |
|---|---|---|
| 版本控制 | `git init` + 基线提交；模型/构建产物/音频进 `.gitignore` | `git log`、`git status` 干净 |
| 算子分层 | 新增 `crates/xasr-kernels`，`swoosh/layout/ewchain/qgemm` 迁出；`xasr-core` 透传 feature | `cargo check` 全绿；`--no-default-features` 可裁剪 |
| 文档 | README 精简；原 135KB 全文归档为 `../experiments/docs/EXPERIMENTS_FULL.md`；新增实验索引/模型/验收/路线图 | 链接可点、命令可跑 |
| 脚本 | `models_manifest` / `ci` / `parity` / `setup-env` | 本机已运行 |

> 拆分后 `xasr_core::swoosh::…` 等旧路径仍可用（re-export），CLI/JNI 无需改 import。

---

## 二、P0：发布闭环（最高价值，尚未完成）

**现状**：`enc_combo` 只在 debug 版设备上生效；release 包仍挂 base 模型。
**风险**：release 用户一旦重下模型，旧清单 size/sha 与公网包不符 → 校验失败。

发版清单（每一步都要留记录）：

- [ ] 打整包：`models_1920_int8_swoosh_combo/sim` 四文件 store 压缩，记录 size + sha256
- [ ] 生成清单：`pwsh scripts/models_manifest.ps1 -Package models_1920_int8_swoosh_combo -Out docs/models_manifest_combo.json`
- [ ] 上传：GitHub Release asset + Gitee 分卷（顺序、大小、分卷 sha 全部记录）
- [ ] 改 App：`MODEL_URL`、`AsrModels` 的 `size`/`sha256`、`MODEL_TAG`、`TRACK_VER`
- [ ] 灰度：debug 包 → 小范围 release → 全量；保留回滚到 base 的开关
- [ ] 验收：L1 逐位、L2 ≥50 条 CER、L3 30 分钟长跑（见 `ACCEPTANCE.md`）
- [ ] 发布记录写入 `docs/RELEASES.md`（包 sha、App 版本、回滚方式）

**完成标志**：一台干净的、非 root 的 release 设备，全新安装后自动下载 combo 包并通过 sha 校验，字幕 rtf 进入 0.14~0.20。

---

## 三、P1：验收体系与设备矩阵

### 3.1 固定评测集

- [ ] `tests/eval_set.json`：≥50 条 / ≥60 分钟 / ≥5 域，带参考文本与来源
- [ ] 参考文本：云端 ASR + 10% 人工校对；标注“上界”口径
- [ ] 固化脚本：一条命令输出 micro/macro CER、S/D/I、标点 F1、时间轴健康度
- [ ] 基线入库：`tests/reports/baseline-<tag>.json`

### 3.2 三层验收常态化

- [ ] CI 跑 L0（fmt/clippy/test/check）
- [ ] 每次改图/改核跑 L1（多输入，≥8 条）
- [ ] 每次换模型跑 L2
- [ ] 每次定档跑 L3，报告 JSON 入库

### 3.3 设备矩阵

| 项 | Kirin 990（Mate 30 Pro / LIO-AN00） | 虎贲 UMS512（M600 Pro / 20210188） |
|---|---|---|
| 核心拓扑 | 2×A76@2.86（cap 1024）+ 2×A76@2.36（845）+ 4×A55@1.954（257） | 2×A75@2.0（cap 1024）+ 6×A55@2.0（544） |
| 指令集 | dotprod，无 i8mm | dotprod（asimddp），无 i8mm |
| RAM / Android | — / 12 | 16 GB / 11 |
| 1 小时音频 RTF（4T） | 0.034~0.044 | **0.162** |
| 600 s RTF（4T） | 0.038 | 0.186 |
| 模型加载 | 1.26 s | 3.2~3.8 s |
| 首字上屏 热/冷 | 159 / 1470 ms | **742 / 4393 ms** |
| 首行上屏 热/冷 | 404 / 1650 ms | 1453 / 5174 ms |
| 峰值 RSS（1 s / 600 s / 1200 s / 3600 s） | 276 / 312 / 351 / 500 MB | 274 / 312 / 348 / 510 MB |
| 输出 md5（60 s / 3600 s） | `f54ba9ab…` / `a0f47380…` | 相同，**逐位一致** |
| 电池温度（1 小时连续跑） | 28.0 → 36.0 ℃ | 36.8 → 38.4 ℃ |

- [x] 第二台实机接入并跑完六项（正确性 / 性能 / 线程 / 首包 / 内存 / 长稳）
- [x] 跨 SoC（A76 vs A75）、跨 ORT 库（22 MB vs 28 MB）、跨 Android 版本下输出逐位一致 → 正确性不依赖机型
- [x] `threads=cores/2 → 4` 在 8 核机上验证成立：M600 Pro 2T 0.193 / **4T 0.186** / 6T 0.289（−36%）/ 8T 0.453（−59%）
- [x] 内存由模型决定、与设备无关：两台固定开销 274 / 280 MB，斜率均 0.06 MB/s
- [ ] 补一台 4×A78 + 4×A55 中端，验证 4 线程是否仍是甜点（当前两台都是 4）
- [ ] 补一台有 i8mm 的机型（A710/X2），验证 KleidiAI 路径
- 部署注意：旧 APK 自带的 `libonnxruntime.so`（2020 版 / 11 MB）不满足 ORT 1.27 API，需换官方 `onnxruntime-android-1.27.0.aar` 的 arm64 库（28 MB）

---

## 四、P2：技术收敛（按 ROI 排序）

| 方向 | 预期 | 状态 | 前置条件 |
|---|---|---|---|
| 识别期停渲染 | 1.77×（23.7 实测）；**11-26 已实现两档自动化（GIme RenderGuard）**：熄屏/后台挂起 WebView+timer；亮屏空闲 2min 自动伪熄屏黑页（触摸即退）。真机验证：静止队列页三态 rtf 均 0.15~0.16（收益在噪声内）；持续滑动列表 rtf 0.190，伪熄屏回收至 0.152（−20%）。**收益前提是页面在 actively 渲染**，静止页无差 | 已实现待 L3 长跑；视频播放态（23.7 的 0.298 场景）未复测 |
| 大核亲和（worker 钉 A75 / App 内只钉调用线程） | **实测 ≈0，默认关（11-24）**：4T base 0.130 vs pin 0.131（+0.8%）；2T 全钉 A75 0.168 vs 0.169（−0.6%）；均在噪声内。机制验证通过（B≈C、线程继承 cpus=[6,7]）；M600 Pro 可用 cpuset 仅 0-7，大核只有 2 个，EAS 已把忙线程放对地方 | 其他机型可用 `setPinAffinity(true)` 验证；CLI `--pin` 保留作诊断 |
| joiner 三件套（QGemm 预打包 / 多线程 / 自适应批）+ env-pool | **11-24 实测**：decode（离线整批）jt1 779ms → jt2 ~540（−31%）→ jt4 435（−44%），e2e −3.9%，全部逐位；track（App 交错管线）jt4 +10%、jt2 中性 | CLI 采纳 `--join-threads`（离线 decode 场景）；App 维持 jt1，jt2 待 App 内 L3；QGemm 否决（内核 m=8 慢 ~2.6×，N%16 已补零 5008+Slice 绕过，pack cache 验证有效）；abatch 否决（jt1 仅 −3.1% decode、jt4 +22%）；env-pool 否决（track +8%，与自旋开关无关） |
| 动态布局链 106 条 | ~1~2% | 未做 | 符号形状引擎；成本高 |
| 模型侧蒸馏 / 更小 encoder | 不确定，可能数倍 | 未做 | 训练管线；换模型必须重跑 L2 |
| 更大 chunk 重导（T=397） | ~6~8% | **12-03 复测：track −7% 成立，但现成包标点密度 0.3% 不可用；需用带标点 ckpt 重导** | 见 `../experiments/docs/NOTE_3840_CHUNK_L0.md` |
| 停用 QGemm / EwChain | 减二进制与维护面 | **已决：关闭**（12-04 真机补测：单线程手写 GEMM 37.5~42.6 GMAC/s，同形状 ORT 4 线程 62~92，单点替换无增量） | 代码保留为实验，不进生产包 |
| 静态 QDQ / fp16 / XNNPACK | — | **已决：否决** | 不再投入 |

**线程口径（定档）**：

- CLI 独占：`threads = 6`（12 核机），RTF 0.104~0.111
- App 内：`threads = 4`（渲染/解码/WebView 争核），长跑稳定 0.137~0.195
- 温度：≥38℃→4，≥42℃→3

---

## 五、决策记录

| 日期 | 决策 | 依据 |
|---|---|---|
| 11-15 | 生产用 1920ms 而非 160ms | encode 6.3×，CER 低 1.0pp |
| 11-16 | 不做 VAD、不做实时字幕 | 静音仅 8.4%；流式 RTF 2.02 |
| 11-16 | GIme 走整段字幕（选项 C） | 端侧实时物理不可行 |
| 11-21 | 停止现成内核路线（QDQ/fp16/XNNPACK） | 全部实测更慢 |
| 11-22 | A 全融合否决、B 混合融合生产 | 多输入精度不稳；B 逐位 |
| 11-22 | `enc_combo` 定档 | 8 输入逐位；比 B 快 6% |
| 11-22 | QGemm / MLAS 重写判死 | 0.4×；大 N 慢 4~5× |
| 11-22 | 元素级链判死、布局链有限采纳 | 0 收益；op 级 1.5% |
| 11-23 | `combo_ly` 不强制上线 | 端到端无可测差异 |
| 11-23 | App 线程 6→4 | 资源竞争下 4T 快 20~33% |
| 11-23 | 引擎拆分 `xasr-kernels` | 生产可裁剪、依赖方向干净 |
| 11-24 | 大核亲和判“无收益”，默认关 | 真机 A/B（track，8 对去 top2 取中位）：4T 0.130→0.131、2T 0.169→0.168（Encoder 全钉 A75）；B≈C 验证钉核生效；此前"taskset 3f 慢 44%"钉的是 A55 |
| 11-24 | joiner 多线程只进 CLI 选项（`--join-threads`），App 维持 jt1 | track（App 路径）jt4 +10%（两池交替争核）、jt2 中性（5/7 对略优）；decode（离线整批）jt4 −44% 且全部逐位一致（72+ 轮 token md5 同） |
| 11-24 | QGemm joiner 否决，手术脚本与 _qg 包保留作实验 | QGemm sdot 内核在 m=8 逐行处理比 MLAS 慢 ~2.6×（jt1 decode 2356 vs 779ms）；N%16 限制用权重/bias 补零到 5008 + Slice 绕过；pack cache 验证有效（每进程仅 1 次 miss） |
| 11-24 | 自适应批（`--abatch`）与 env-pool（`--env-pool`）否决，保留开关 | abatch：jt1 仅 −3.1% decode（噪声内），jt4 +22%（更多调用×串行 pack）；env-pool：track +8%（自旋开/关同） |
| 11-25 | in_proj 融合（QGemm 预打包）否决，不再投入 | qg_bench 真机：in_proj 级形状（96,768,2560 等 5 组）QGemm 内核 0.33~0.82× 全败；另发现 QGemm 非普遍 ulp0（这些形状 0.003~0.005% ULP 差异，"12/12 ulp0" 是形状限定的） |
| 11-25 | 本会话全部改动（亲和/joiner/abatch/env-pool/开关）默认参数回归通过：改动前后 fbank、encoder、tokens、字幕 JSON 四层 16 轮 md5 逐位一致，速度差 <5% 噪声内（track 降温补测 5 对成对持平） | 新开关全部默认关；实验不改变生产行为 |
| 11-26 | RenderGuard 两档停渲染落地 GIme（debug 真机 M600 Pro）：机制全验证（熄屏/后台/伪熄屏 web+timers pause/resume、触摸即退无白屏、任务完成自动撤页）；静止页三态 rtf 0.150~0.161 无差，滑动渲染态 0.190→伪熄屏 0.152。另发现既有 bug：SubsJobService EOS 哨兵 `new Object[]{EOS}` 长度 1 与消费端 `item.length==0` 判断错位，短尾段时哨兵入队触发 ClassCastException（P77 failed，断点保留）；P78~P82 测试中跑完为 ready | 停渲染收益只在 actively 渲染场景成立；EOS bug 待修（一行：哨兵判 `item[0]==EOS`） |
| 11-26 | EOS 哨兵 bug 已修（消费端加 `item[0]==EOS` 判断）并真机回归：修复版构建下 P87（1811s、尾段 0.6s，原必崩短尾路径）完整跑完 ready，全程零 ClassCastException；P77 重试后 ready、断点消费。队列已恢复暂停原状 | 修复进 debug 包；release 未动 |
| 12-03 | L0（3840 chunk）接入测试机复测：**track −7% 属实**（App 4T：8.38/8.43s → 7.66/7.79s，rtf 0.140→0.129）；原包 encoder 未跑 onnxsim（12,099 节点、加载 8.1s），简化后 6,259 节点、加载 3.3s，App 总耗时 11.9→11.0s（−7%）。**但现成 3840 包标点密度 0.3%（1920 为 6.3%），字幕 8 秒一句，不可上线** | 结论：chunk 方向成立，卡在模型侧；用 `fintuned_with_punctuation.pt` 按 T=397/384 重导 + onnxsim 后重跑 L2。数据见 `../experiments/docs/NOTE_3840_CHUNK_L0.md` |
| 12-04 | 手写 int8 GEMM 单点替换**维持判死**（真机补测） | Kirin 990 实测：xkernel 单线程 37.5~42.6 GMAC/s（A76 dotprod 理论峰值 ~91.5 的 46%）；同形状 ORT `MatMulInteger` 4 线程 62~92 GMAC/s，反超 1.4~2.2×；微内核仅 M≤8 领先 2~7×，而生产 GEMM 是 M=24/48。大 N 不受带宽限制：N 512→16384 只掉 8%（41.5→38.0），顺序读带宽 9.9 GB/s，roofline 平衡点 M≈4.2。详见 `experiments/microkernel/README.md` |
| 12-04 | 设备矩阵补入第二台（虎贲 UMS512 / M600 Pro），跨设备**输出逐位一致**；`device.rs` 的 `cores/2 → 4` 规则在 8 核机上成立 | 两台同跑 combo / 4T / 3655.46 s：RTF 0.038 vs 0.162（4.3×）、加载 1.26 s vs 3.3 s、首字 159 vs 742 ms（热），差距超出单核理论比（~1.8×），根因是 M600 Pro 只有 2 个大核、另外 2 个线程落在 A55 上跑 int8 GEMM。输出 md5 两台相同（`f54ba9ab…` / `a0f47380…`），跨 SoC 与跨 ORT 库均逐位。内存两台几乎相同（274 vs 280 MB 固定、均 0.06 MB/s）。M600 Pro 线程扫描 2T 0.193 / 4T 0.186 / 6T 0.289 / 8T 0.453，甜点同样是 4。温度：电池 36.8→38.4 ℃，无降频。详见 §3.3 |
| 12-04 | track 内存随音频时长线性增长的问题**已修复一半**：整段 PCM 二次拷贝消除 | 实测三点峰值 RSS（Kirin 990 / combo / 4T）：609 s 352→**313 MB**、1218 s 426→**351 MB**、3655 s 724→**500 MB**；斜率 0.12→**0.061 MB/s**（432→220 MB/小时），截距仍约 280 MB（模型 72.7 MB + ORT arena + 固定缓冲）。根因：`build_track_cb` 为补最多 1 个 chunk（245 KB）的尾部静音，用 `[pcm, zeros].concat()` 把整段 PCM 复制一份，与调用方持有的原始 PCM 双份共存。改为虚拟尾部（只有跨入静音区的最后一片用 ≤1 chunk 的临时缓冲）后，剩余增量为调用方那份原始 PCM（16000×4 B = 0.064 MB/s），与实测 0.061 吻合。**行为逐位无变化**：zh60s track md5 `f54ba9ab…`、zh3600s track md5 `a0f47380…` 与改动前完全一致；性能同温对照 172.3 s vs 176.5 s（RTF 0.047/0.048，2.4% 噪声内）。进一步压缩需要改 API（分片喂入，不再要求调用方一次性持有整段 PCM），未做 |
| 12-04 | 首包延迟实测：**冷启动 1.47 s / 热启动 0.16 s（首字），首行 1.65 s / 0.40 s**；冷启动瓶颈是模型加载而非推理 | 新增 `xasr-cli firstpkt`（0.13 s 逐片喂，与 `build_track_cb` 同粒度），Kirin 990 / combo / 4T / zh60s，各跑 5 次。加载 1256~1336 ms（中位 1262）。首字上屏 mean 159 ms（157/158/159/207/212，130 ms 分片量化双峰），冷 1420~1493（中位 1468，加载占 86%）；首行（满 18 字）热 294~473（中位 404）、冷 1539~1835（中位 1653）。zh600s 复测同量级（156 / 1309、288 / 1441）。**另修正一处认知**：zh60s / zh600s / zh3600s 拼接素材句间停顿不足以触发静音端点，`first_seg` 全部落到 `finish`（600 s 音频 20.0 s 才定稿整段），说明 track 的切句实际全靠 `max_chars=18`，端点在这些素材上不工作 | 
| 12-04 | 长音频稳定性与热行为**合格**，热降档机制在真机上不生效 | Kirin 990 真机、combo、4 线程、单段 3655.46 s 音频连续 6 轮：**输出 6/6 逐轮一致**（segs 482、尾句相同）；RSS 恒定 724 MB（59 次采样 ±1 MB，无泄漏）；RTF 0.034/0.079/0.038/0.044/0.038/0.040，P50 0.039，5/6 落在 0.034~0.044。唯一异常轮（0.079，慢 2.3×）特征为**加载阶段即慢 3.3×**（4472 ms vs ~1300 ms）、CPU 占用反而降至 359%、同期热区温度从 72.9 ℃ 降至 65.7 ℃——非热降频；复测 3 轮未复现，判为系统级后台干扰。热区峰值 74.9 ℃、电池 28.0→36.0 ℃ 连续满载 6 小时，速度无劣化，`device.rs` 电池温度降档阈值（38/42 ℃）全程未触发。功耗无法量化：USB 充电中、`/sys/class/power_supply/*` 无读权限；代理指标为 4 线程稳定 ~400% CPU、充电下仍 100%→98%（约 1%/6 min 净耗） |
| 12-04 | 模型侧「缩参数换速度」**不成立**（14M 流式对照实测） | 同一 60.9 s 音频、x86 4 线程：sherpa-onnx 14M 中文 zipformer（1/10.5 参数）纯推理 1494 ms、RTF 0.0245，当前 combo 900 ms、RTF 0.0148——小模型慢 1.66×；字级相对差异 5.0%（4 处同音错字：测→策、写→血、戳→出、变→便；3 处漏词）。原因：流式 chunk 320 ms 跑了 192 次 decode，固定开销放大 60 倍，抵消参数优势；当前模型 GEMM 只占 ~16%，瓶颈不在参数量。结论：**缩模型必须保持 3840 ms chunk 口径才可比**；14M 档精度不够。相对差异非 CER（本机无标注集） |
| 12-09 | `xasr-jni` 关闭 `qgemm` / `ewchain` / `layout`，只留 `swoosh`（`default-features = false`） | 生产包 `xasr-3840ms-int8-combo` 的 encoder 只引用 `SwooshLFull`（57 处），三个实验算子在图里为 0；release `.so` 1,676,656 → **1,607,864 B（−68,792 B，−4.1%）**。裁剪后 `cargo test -p xasr-core --no-default-features --features swoosh --test custom_ops` 仍 2/2 通过（域注册与标量参考一致）。`xasr-cli` 保持全特性，实验路径不受影响。将来换到带布局算子的包（如 `combo_ly`）需在 `xasr-jni/Cargo.toml` 补 `"layout"` |
| 12-31 | 修复流式 fbank 取窗 5 ms 偏移 + `build_track_cb` 补尾 4× 错误（分支 `fix/stream-fbank-and-tail-pad`，`7b02cb7` + `e6466b0`） | 流式 fbank 与整段 `compute` 逐位一致（新增 3 个单测）；真机 decode L1 四层 md5 一致；track 真机 A/B 全部变快（v1~v4+ext 209.6→201.3 s，1 s 音频 2998→540 ms）；原云端参考评测集丢失后以 B 站 AI 字幕重建 **50 条 / 72.28 min / 8 域** L2：micro CER 10.587%→10.613%（+0.026 pp ≤ +0.2 pp），单条最大 +1.99 pp（≤ +3 pp），全阈值通过。详见 [`FIX_STREAM_FBANK_TAILPAD.md`](FIX_STREAM_FBANK_TAILPAD.md) |

---

## 六、下一个里程碑

**M1（1~2 周）**：combo 正式发版 + 50 条评测集 + CI 常态化。
**M2（2~4 周）**：8 核/有 i8mm 设备矩阵 + App 停渲染验证。
**M3**：模型侧（蒸馏或更小 encoder）评估，决定是否进入下一轮模型迭代。

每个里程碑只认 `ACCEPTANCE.md` 的四层证据；没有 L2/L3 报告的“优化”不进生产。

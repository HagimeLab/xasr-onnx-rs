//! 流式识别会话：按 GIme 的用法（Web Audio 每 ~0.13s 送一块 PCM）增量喂数据，
//! 每次返回「当前整句的累积文本」。
//!
//! 与整段 `encode()` 的一致性靠两点保证：
//! 1. 只保留当前 fbank/encoder 重叠窗口所需的样本与特征，滚动回收 -- 已算出的帧与整段逐位一致
//! 2. encoder 状态（115 张量 + pl）与解码状态（hyp + dec）跨块保留，每帧只编码一次
//!
//! 内存只与窗口大小相关，不随音频总时长线性增长；但 `build_track_cb` 仍要求调用方
//! 一次性持有整段 PCM（约 0.064 MB/s），JNI 侧已提供 direct-buffer 零拷贝入口。

use anyhow::Result;

use crate::encoder::StreamingEncoder;
use crate::fbank::{FbankConfig, FbankScratch, KaldiFbank};
use crate::transducer::{DecodedToken, GreedyState, Transducer};

/// 批量识别被调用方主动取消（进度回调返回 false）。
#[derive(Debug)]
pub struct TrackCanceled;

impl std::fmt::Display for TrackCanceled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("canceled")
    }
}

impl std::error::Error for TrackCanceled {}

/// 连续 blank 帧达到该值即判定一句话结束（40 帧 × 40ms ≈ 1.6s）。
const ENDPOINT_BLANK_FRAMES: usize = 40;

pub struct StreamSession {
    fbank: KaldiFbank,
    fb_scratch: FbankScratch,
    encoder: StreamingEncoder,
    transducer: Transducer,
    state: GreedyState,
    /// 已喂入样本的尾部窗口（绝对起点 sample_base）。fbank 只需要窗口重叠部分，
    /// 全量囤着会让 10 分钟段白占 38MB。
    samples: Vec<f32>,
    sample_base: usize,
    samples_total: usize,
    /// 已算出的 fbank 帧数
    fbank_frames: usize,
    /// 全部 fbank 特征（帧 × 80），只在 encoder 未消费的尾部保留
    feat: Vec<f32>,
    /// feat 中第 0 帧的绝对帧号
    feat_base_frame: usize,
    /// encoder 下一个要取的绝对帧号
    pl: usize,
    /// 累积的 encoder 输出（绝对帧对齐，从 0 开始）
    enc_all: Vec<f32>,
    /// 已解码到的 encoder 帧号（相对 enc_all）
    decoded: usize,
    /// enc_all 里第 0 帧对应的绝对帧号（回收后递增，保证 token 时间戳单调）
    enc_base_frame: usize,
    /// 本句起始 token 下标
    utt_start: usize,
    /// 本句起始以来的非空白字符数（与 current_text() 计数一致，避免每片重建整句）
    utt_chars: usize,
}

impl StreamSession {
    pub fn new(encoder: StreamingEncoder, transducer: Transducer) -> Result<Self> {
        let mut transducer = transducer;
        let state = GreedyState::new(&mut transducer)?;
        let fbank = KaldiFbank::new(FbankConfig::default());
        let fb_scratch = fbank.make_scratch();
        Ok(Self {
            fbank,
            fb_scratch,
            encoder,
            transducer,
            state,
            samples: Vec::new(),
            sample_base: 0,
            samples_total: 0,
            fbank_frames: 0,
            feat: Vec::new(),
            feat_base_frame: 0,
            pl: 0,
            enc_all: Vec::new(),
            decoded: 0,
            enc_base_frame: 0,
            utt_start: 0,
            utt_chars: 0,
        })
    }

    /// joiner 批大小；设备档位在会话创建后设置一次。
    pub fn set_joiner_batch(&mut self, n: usize) {
        self.state.set_joiner_batch(n);
    }

    /// 喂一段 16k 单声道 float32 PCM，返回当前整句累积文本。
    pub fn feed(&mut self, pcm: &[f32]) -> Result<String> {
        self.feed_inner(pcm)?;
        Ok(self.current_text())
    }

    /// 推进状态但不构造文本；track 自己用 `utt_chars` 判断切句，只需在真正落段时取文本。
    fn feed_inner(&mut self, pcm: &[f32]) -> Result<()> {
        self.samples.extend_from_slice(pcm);
        self.samples_total += pcm.len();
        self.advance()
    }

    /// 收尾：补足静音把最后不足一窗的部分跑完。
    pub fn finish(&mut self) -> Result<String> {
        let pad = self.encoder.window() * 160 + 16000;
        self.samples.extend(std::iter::repeat_n(0.0f32, pad));
        self.samples_total += pad;
        self.advance()?;
        Ok(self.current_text())
    }

    /// 只把「当前句」的起点推到最新，**保留 encoder 状态与样本**。
    ///
    /// 这是字幕定稿该用的操作：一句话满了要换行，但音频流没断，
    /// 不能把 115 个状态张量和解码历史一起清掉 —— 那会让下一句重新等
    /// 一个完整窗口（480ms 模型 0.61s / 1920ms 模型 2.05s）才有输出，
    /// 表现为字幕每隔十几秒就卡一次。
    pub fn mark_utterance(&mut self) {
        self.utt_start = self.state.tokens.len();
        self.state.blank_run = 0;
        self.utt_chars = 0;
    }

    pub fn reset(&mut self) -> Result<()> {
        self.samples.clear();
        self.sample_base = 0;
        self.samples_total = 0;
        self.fbank_frames = 0;
        self.feat.clear();
        self.feat_base_frame = 0;
        self.pl = 0;
        self.enc_all.clear();
        self.decoded = 0;
        self.enc_base_frame = 0;
        self.utt_start = 0;
        self.utt_chars = 0;
        self.encoder.reset();
        self.state.reset(&mut self.transducer)?;
        Ok(())
    }

    /// 整段批量识别：一次跑完 pcm，按「端点 / 满 N 字」切句，返回带时间戳的句子。
    /// 这是离线字幕轨用的接口（对应 GIme 的 TrackBuilder）。
    ///
    /// 返回 (start_sec, end_sec, text)。时间戳由 token 的 encoder 帧号换算：
    /// 每帧 40ms（encoder 下采样 4×，fbank 10ms/帧）。
    pub fn build_track(
        &mut self,
        pcm: &[f32],
        max_chars: usize,
    ) -> Result<Vec<(f32, f32, String)>> {
        self.build_track_cb(pcm, max_chars, |_, _| true)
    }

    /// 带进度回调的版本：每推进约 2 秒音频回调一次 (已处理样本, 总样本)。
    /// 回调返回 false 表示调用方已取消，立即停止并返回 [`TrackCanceled`]。
    ///
    /// 2026-11-19：试过 encode/decode 双线程流水线（输出逐位一致），但在
    /// M600 Pro 上整轨反而慢 ~7%（encoder 自旋线程与解码线程争带宽/抢核），
    /// 已回退为串行；详见 README「第四轮」。
    pub fn build_track_cb<F: FnMut(usize, usize) -> bool>(
        &mut self,
        pcm: &[f32],
        max_chars: usize,
        mut cb: F,
    ) -> Result<Vec<(f32, f32, String)>> {
        /* 尾块补静音：encoder 每步要凑满 decode_chunk_len 帧才推进，且最后一批帧还要
        吃到「下一个 chunk」的右上下文，只补到 chunk 边界不够——3840ms chunk 实测
        边界后仍丢 3.3s（60.92s 音频只剩到 57.6s）。这里统一补「边界 + 1 个 chunk」，
        CLI 的 --tail-pad 只是在此之上额外加余量。 */
        // decode_chunk_len 的单位是 10ms fbank 帧（1 帧 = 160 样本，384 帧 = 3.84s），
        // 不是 encoder 40ms 输出帧，不能乘 640（否则每轨多补 3 个 chunk 静音）。
        let total_samples = pcm.len();
        // 尾部静音用「虚拟尾部」：只在最后一片跨入静音区时拼这一片（≤1 个 chunk），
        // 不再把整段 PCM concat 复制一遍——1 小时音频那样会白占 230 MB，且长音频
        // 场景下 RSS 会随时长线性上涨（实测 0.12 MB/s，其中一半是这份副本）。
        let pad = tail_pad_for_frames(pcm.len(), self.encoder.chunk_frames());
        let pcm_len = pcm.len();
        let total = pcm_len + pad;

        self.reset()?;
        let chunk = 2080usize; // 130ms
        let mut out: Vec<(f32, f32, String)> = Vec::new();
        let mut pos = 0usize;
        let mut seg_start_token = 0usize;
        let mut last_cb = 0usize;
        // 跨入静音区的最后一片临时缓冲，长度 ≤ chunk；不随音频时长增长。
        let mut tail_buf: Vec<f32> = Vec::new();

        while pos < total {
            let end = (pos + chunk).min(total);
            let slice: &[f32] = if end <= pcm_len {
                &pcm[pos..end]
            } else {
                tail_buf.clear();
                tail_buf.extend_from_slice(&pcm[pos.min(pcm_len)..pcm_len]);
                tail_buf.resize(end - pos, 0.0);
                &tail_buf
            };
            // track 不需要中间文本；只推进状态，真正落段时再取整句文本。
            self.feed_inner(slice)?;
            pos = end;

            // 端点切句发生在 feed/advance 内部：utt_start 前进说明上一句已结束。
            // 先把 [seg_start_token, utt_start) 落段，否则短句会被静音吞掉，
            // 且下一段的起始时间戳会串到旧 token 上。
            if self.utt_start > seg_start_token {
                self.push_segment(seg_start_token, self.utt_start, &mut out);
                seg_start_token = self.utt_start;
            }

            let chars = self.utt_chars;
            let at_end = pos >= total;
            if chars >= max_chars || at_end {
                let text = self.current_text();
                if !text.is_empty() {
                    let toks = &self.state.tokens[seg_start_token..];
                    if let (Some(first), Some(last)) = (toks.first(), toks.last()) {
                        let t0 = first.frame as f32 * 0.04;
                        let t1 = (last.frame as f32 + 1.0) * 0.04;
                        out.push((t0, t1.max(t0 + 0.2), text));
                    }
                    self.mark_utterance();
                    seg_start_token = self.state.tokens.len();
                }
            }
            if pos - last_cb >= 32000 {
                last_cb = pos;
                if !cb(pos.min(total_samples), total_samples) {
                    return Err(anyhow::Error::new(TrackCanceled));
                }
            }
        }
        if !cb(total_samples, total_samples) {
            return Err(anyhow::Error::new(TrackCanceled));
        }
        Ok(out)
    }

    /// 把 tokens[from..to) 落成一条字幕。文本与时间戳取自同一 token 区间，
    /// 避免「文本是当前句、时间戳是旧句」的错位。
    fn push_segment(&self, from: usize, to: usize, out: &mut Vec<(f32, f32, String)>) {
        let toks = &self.state.tokens[from..to];
        let (Some(first), Some(last)) = (toks.first(), toks.last()) else {
            return;
        };
        let text = self.transducer.tokens_ref().decoded_to_text(toks);
        if text.is_empty() {
            return;
        }
        let t0 = first.frame as f32 * 0.04;
        let t1 = (last.frame as f32 + 1.0) * 0.04;
        out.push((t0, t1.max(t0 + 0.2), text));
    }

    /// 当前句起点在 token 序列里的下标；端点切句时前进，可用来检测“上一句已定稿”。
    pub fn utterance_start(&self) -> usize {
        self.utt_start
    }

    pub fn current_text(&self) -> String {
        self.transducer
            .tokens_ref()
            .decoded_to_text(&self.state.tokens[self.utt_start..])
    }

    pub fn all_tokens(&self) -> &[DecodedToken] {
        &self.state.tokens
    }

    fn advance(&mut self) -> Result<()> {
        // 1) 计算所有窗口完整的 fbank 帧
        let max_frame = self.fbank.num_frames(self.samples_total);
        if max_frame > self.fbank_frames {
            let (first_ok, count) = self.fbank.compute_range_into(
                &self.samples,
                self.sample_base as isize,
                self.fbank_frames,
                max_frame,
                &mut self.fb_scratch,
                &mut self.feat,
            );
            if count > 0 {
                debug_assert_eq!(first_ok, self.fbank_frames);
                self.fbank_frames += count;
            }
        }

        // 2) encoder：窗口够就跑一块（绝对帧号 pl 递增）
        let window = self.encoder.window();
        let shift = self.encoder.shift();
        while self.pl + window <= self.fbank_frames {
            let rel = self.pl - self.feat_base_frame;
            let s = rel * 80;
            let e = (rel + window) * 80;
            if e > self.feat.len() {
                break;
            }
            let chunk = &self.feat[s..e];
            let enc = self.encoder.run_chunk(chunk, self.pl)?;
            self.enc_all.extend_from_slice(&enc);
            self.pl += shift;
        }

        // 3) 增量解码
        let dim = self.encoder.enc_dim();
        let total_enc = self.enc_all.len() / dim;
        if total_enc > self.decoded {
            let from = self.decoded;
            let enc = std::mem::take(&mut self.enc_all);
            let base = self.enc_base_frame;
            let tokens_before = self.state.tokens.len();
            self.state
                .advance(&mut self.transducer, &enc, dim, from, total_enc, base)?;
            self.enc_all = enc;
            self.decoded = total_enc;
            let new_tokens = &self.state.tokens[tokens_before..];
            if !new_tokens.is_empty() {
                let tokens = self.transducer.tokens_ref();
                let add: usize = new_tokens.iter().map(|t| tokens.char_count(t.id)).sum();
                self.utt_chars += add;
            }
        }

        // 4) 端点：连续 blank 够多就封句
        if self.state.blank_run >= ENDPOINT_BLANK_FRAMES {
            self.utt_start = self.state.tokens.len();
            self.state.blank_run = 0;
            self.utt_chars = 0;
        }

        // 4.5) 回收样本：下一帧窗口最早需要 fbank_frames*160-200，之前的都可以丢。
        //      160=10ms 帧移、200=25ms 窗的一半（16k 采样）。数值不变，只是不再全量囤。
        let keep_from = self.fbank_frames.saturating_mul(160).saturating_sub(200);
        if keep_from > self.sample_base {
            let drop = keep_from - self.sample_base;
            if drop <= self.samples.len() {
                self.samples.drain(..drop);
                self.sample_base = keep_from;
            }
        }

        // 5) 回收已消费的 fbank 特征（encoder 不会再读到的部分）
        if self.pl > self.feat_base_frame {
            let drop_frames = self.pl - self.feat_base_frame;
            let cut = drop_frames * 80;
            if cut <= self.feat.len() {
                self.feat.drain(..cut);
                self.feat_base_frame = self.pl;
            }
        }

        // 6) 回收已解码的 encoder 输出（保留尾部供下一轮对齐）
        let keep_from = self.decoded * dim;
        if keep_from > 0 && keep_from <= self.enc_all.len() {
            self.enc_all.drain(..keep_from);
            self.decoded = 0;
            self.enc_base_frame += keep_from / dim;
        }
        Ok(())
    }
}

/// 整轨尾部要补多少静音样本：先补到 `chunk` 边界，再多补一个 chunk 作右上下文。
/// 只补到边界时，最后一个 chunk 的帧还等不到下一批输入，尾句会被吞。
///
/// `decode`（整段 `Encoder::encode`）**不用**这条规则：那里补「一个 chunk」即可，
/// 再补到边界会过补、尾部多吐字（2026-12-09 AISHELL 100 条同集实测），
/// 见 `crates/xasr-cli/src/main.rs` 的 decode 补尾注释。
pub fn tail_pad_samples(len: usize, chunk: usize) -> usize {
    if chunk == 0 || len == 0 {
        return 0;
    }
    let rem = len % chunk;
    let to_boundary = if rem == 0 { 0 } else { chunk - rem };
    to_boundary + chunk
}

/// `chunk_frames` 是模型 metadata 的 `decode_chunk_len`（10ms fbank 帧数，1 帧 = 160 样本），
/// 换算成样本后按 [`tail_pad_samples`] 补尾。单独抽出来便于单测锁住单位换算。
fn tail_pad_for_frames(len: usize, chunk_frames: usize) -> usize {
    tail_pad_samples(len, chunk_frames.saturating_mul(160))
}

#[cfg(test)]
mod tests {
    use super::{tail_pad_for_frames, tail_pad_samples};

    #[test]
    fn tail_pad_always_keeps_one_chunk_context() {
        // 正好落在边界：也要补一个 chunk 的右上下文
        assert_eq!(tail_pad_samples(61440, 61440), 61440);
        // 差 800 样本到边界：800 + 61440
        assert_eq!(tail_pad_samples(60640, 61440), 61440 + 800);
        // 空音频不补
        assert_eq!(tail_pad_samples(0, 61440), 0);
        // chunk 未知（metadata 缺失）不补
        assert_eq!(tail_pad_samples(12345, 0), 0);
    }

    #[test]
    fn track_tail_pad_uses_fbank_frame_scale() {
        // 3840ms 模型 decode_chunk_len=384：384×160 = 61,440 样本（3.84s），
        // 不是 384×640 = 245,760（那是 encoder 40ms 帧的样本数）。
        // 60.92s 音频：到边界 8,320 + 一个 chunk 61,440 = 69,760。
        assert_eq!(tail_pad_for_frames(974_720, 384), 69_760);
        // 5s 音频：到边界 42,880 + 61,440 = 104,320。
        assert_eq!(tail_pad_for_frames(80_000, 384), 104_320);
        assert_eq!(tail_pad_for_frames(0, 384), 0);
        assert_eq!(tail_pad_for_frames(80_000, 0), 0);
    }
}

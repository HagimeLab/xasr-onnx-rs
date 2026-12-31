//! Stateless transducer decoder + joiner + greedy search，对齐 `xasr_joint_decode.py`。

use crate::encoder::oe;
use crate::error;
use anyhow::{Context, Result};
use ort::session::Session;
use ort::value::{TensorRef, ValueType};
use std::collections::HashMap;
use std::path::Path;

pub struct Tokens {
    pieces: Vec<String>,
    special: Vec<usize>,
    latin: Vec<i32>,
    /// 每个 token 渲染成文本后的非空白字符数（`▁` 视为空白）。
    char_counts: Vec<usize>,
}

fn is_latin_piece(p: &str) -> bool {
    let s = p.replace('\u{2581}', "");
    !s.is_empty() && s.chars().all(|c| c.is_ascii_alphabetic())
}

impl Tokens {
    pub fn load(path: &str) -> Result<Self> {
        // tokens.txt 是模型目录的必需文件：读不到说明部署不完整，
        // 归 Model 让宿主去提示重新部署，而不是让用户「换个文件」。
        let text = std::fs::read_to_string(path)
            .map_err(|e| error::model(format!("tokens 读不到 {path}: {e}")))?;
        let mut pairs: Vec<(usize, String)> = Vec::new();
        for line in text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let (piece, idx) = line
                .rsplit_once(' ')
                .ok_or_else(|| error::model(format!("tokens 行格式异常: {line:?}")))?;
            let id = idx
                .trim()
                .parse::<usize>()
                .map_err(|e| error::model(format!("tokens 行 id 不是整数: {line:?}: {e}")))?;
            pairs.push((id, piece.to_string()));
        }
        pairs.sort_by_key(|(i, _)| *i);
        let mut pieces = Vec::with_capacity(pairs.len());
        for (i, (idx, piece)) in pairs.into_iter().enumerate() {
            if idx != i {
                return Err(error::model(format!(
                    "tokens.txt 的 id 不连续: 第 {i} 个是 {idx}"
                )));
            }
            pieces.push(piece);
        }
        if pieces.is_empty() {
            return Err(error::model(format!("tokens.txt 为空: {path}")));
        }
        let special = pieces
            .iter()
            .enumerate()
            .filter(|(i, p)| *i != 0 && p.starts_with('<'))
            .map(|(i, _)| i)
            .collect();
        let latin = pieces
            .iter()
            .enumerate()
            .filter(|(_, p)| is_latin_piece(p))
            .map(|(i, _)| i as i32)
            .collect();
        let char_counts = pieces
            .iter()
            .map(|p| {
                p.chars()
                    .filter(|&c| c != '\u{2581}' && !c.is_whitespace())
                    .count()
            })
            .collect();
        Ok(Self {
            pieces,
            special,
            latin,
            char_counts,
        })
    }

    pub fn latin_ids(&self) -> Vec<i32> {
        self.latin.clone()
    }

    pub fn special_ids(&self) -> &[usize] {
        &self.special
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    pub fn piece(&self, id: i32) -> Option<&str> {
        self.pieces.get(id as usize).map(|s| s.as_str())
    }

    /// 单个 token 曲目的非空白字符数（与 `ids_to_text` 后的计数一致）。
    pub fn char_count(&self, id: i32) -> usize {
        self.char_counts.get(id as usize).copied().unwrap_or(0)
    }

    pub fn ids_to_text(&self, ids: &[i32]) -> String {
        self.ids_to_text_iter(ids.iter().copied())
    }

    /// 不先收集 `Vec<i32>`，直接从迭代器拼文本。
    /// `strip_cjk_spaces` 的多轮结果与单轮等价：只有空格被删除，而删除后两侧
    /// 已经是 CJK，不会让其它空格新获得 CJK 邻居；这里一次扫描完成，避免每轮
    /// `Vec<char>` + `String` 分配。
    pub(crate) fn ids_to_text_iter<I: Iterator<Item = i32>>(&self, ids: I) -> String {
        let mut raw = String::new();
        for id in ids {
            if let Some(p) = self.piece(id) {
                for c in p.chars() {
                    raw.push(if c == '\u{2581}' { ' ' } else { c });
                }
            }
        }
        let mut out = String::with_capacity(raw.len());
        let mut chars = raw.chars().peekable();
        let mut prev: Option<char> = None;
        while let Some(c) = chars.next() {
            if c == ' ' {
                let next = chars.peek().copied();
                if matches!((prev, next), (Some(p), Some(n)) if is_cjk_char(p) && is_cjk_char(n)) {
                    prev = Some(c);
                    continue;
                }
            }
            out.push(c);
            prev = Some(c);
        }
        let trimmed = out.trim();
        if trimmed.len() == out.len() {
            out
        } else {
            trimmed.to_string()
        }
    }
}

fn is_cjk_char(c: char) -> bool {
    let o = c as u32;
    (0x4E00..=0x9FFF).contains(&o)
        || (0x3400..=0x4DBF).contains(&o)
        || (0xF900..=0xFAFF).contains(&o)
}

#[cfg(test)]
fn strip_cjk_spaces(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    for (i, &c) in chars.iter().enumerate() {
        if c == ' ' {
            let prev = i.checked_sub(1).and_then(|j| chars.get(j)).copied();
            let next = chars.get(i + 1).copied();
            if let (Some(p), Some(n)) = (prev, next) {
                if is_cjk_char(p) && is_cjk_char(n) {
                    continue;
                }
            }
        }
        out.push(c);
    }
    out
}

#[derive(Debug, Clone, Copy)]
pub struct DecodedToken {
    pub id: i32,
    pub frame: usize,
}

impl Tokens {
    /// 与 `ids_to_text` 等价，但直接消费 token 切片，省去中间 `Vec<i32>`。
    pub fn decoded_to_text(&self, tokens: &[DecodedToken]) -> String {
        self.ids_to_text_iter(tokens.iter().map(|t| t.id))
    }
}

pub struct Transducer {
    dec: Session,
    join: Session,
    pub tokens: Tokens,
    context_size: usize,
    vocab: usize,
    dec_dim: usize,
    /// 1 = 禁止作为正文输出（blank 之外的 <sos/eos>/<unk>）
    ban: Vec<bool>,
    /// stateless decoder 只依赖最后 context_size 个 token：
    /// 相同输入必然相同输出，缓存命中即免一次 ORT 调用（数值逐位一致）。
    /// 上限 4096 条（≈8MB），满了整体清空，结果不受影响。
    dec_cache: HashMap<Vec<i64>, Vec<f32>>,
    /// joiner 批处理时 decoder 状态要复制 n 份；复用同一块缓冲，避免每次分配。
    dec_scratch: Vec<f32>,
    /// 自适应 joiner 批（--abatch）：发射后下一批 n = clamp(2*有效行, 1, cap)，
    /// 全 blank 批则翻倍到 cap。DQL per-tensor scale 随批内容微变（tanh 饱和，实际
    /// ≤1 ULP），非严格逐位，采纳前过 L1 token 比对。
    abatch: bool,
}

impl Transducer {
    pub fn new(dec: Session, join: Session, tokens_path: &str) -> Result<Self> {
        let (context_size, vocab) = {
            let md = dec.metadata().map_err(oe).context("decoder metadata")?;
            let c = md.custom("context_size").unwrap_or_else(|| "2".into());
            let v = md.custom("vocab_size").unwrap_or_else(|| "5000".into());
            let c = c.parse::<usize>().map_err(|e| {
                error::model(format!("decoder 元数据 context_size 不是整数: {c:?}: {e}"))
            })?;
            let v = v.parse::<usize>().map_err(|e| {
                error::model(format!("decoder 元数据 vocab_size 不是整数: {v:?}: {e}"))
            })?;
            (c, v)
        };
        let tokens = Tokens::load(tokens_path)?;
        let mut dec_dim = 512usize;
        if let ValueType::Tensor { shape, .. } = dec.outputs()[0].dtype() {
            if let Some(d) = shape.last().filter(|d| **d > 0) {
                dec_dim = *d as usize;
            }
        }
        if let ValueType::Tensor { shape, .. } = join.outputs()[0].dtype() {
            if let Some(d) = shape.last().filter(|d| **d > 0) {
                if *d as usize != tokens.len() {
                    return Err(error::model(format!(
                        "词表不匹配: joiner 输出 {d} 维, tokens.txt {} 行 ({tokens_path})",
                        tokens.len()
                    )));
                }
            }
        }
        if vocab != tokens.len() {
            return Err(error::model(format!(
                "词表不匹配: decoder 元数据 vocab_size={vocab}, tokens.txt {} 行",
                tokens.len()
            )));
        }
        let mut ban = vec![false; tokens.len()];
        for &i in tokens.special_ids() {
            if i != 0 {
                ban[i] = true;
            }
        }
        Ok(Self {
            dec,
            join,
            tokens,
            context_size,
            vocab,
            dec_dim,
            ban,
            dec_cache: HashMap::new(),
            dec_scratch: Vec::new(),
            abatch: false,
        })
    }

    /// 开关自适应 joiner 批（见字段注释）。
    pub fn set_adaptive_batch(&mut self, on: bool) {
        self.abatch = on;
    }

    pub fn vocab(&self) -> usize {
        self.vocab
    }

    pub fn latin_ids(&self) -> Vec<i32> {
        self.tokens.latin_ids()
    }

    pub fn ban_mask(&self) -> &[bool] {
        &self.ban
    }

    pub fn tokens_ref(&self) -> &Tokens {
        &self.tokens
    }
    pub fn dec_dim(&self) -> usize {
        self.dec_dim
    }
    pub fn context_size(&self) -> usize {
        self.context_size
    }

    pub(crate) fn decoder_out(&mut self, y: &[i64]) -> Result<Vec<f32>> {
        if let Some(v) = self.dec_cache.get(y) {
            return Ok(v.clone());
        }
        let input = TensorRef::from_array_view(([1i64, y.len() as i64], y)).map_err(oe)?;
        let outputs = self
            .dec
            .run(ort::inputs!["y" => input])
            .map_err(oe)
            .context("decoder run")?;
        let (_, data) = outputs[0].try_extract_tensor::<f32>().map_err(oe)?;
        let out = data.to_vec();
        if self.dec_cache.len() >= 4096 {
            self.dec_cache.clear();
        }
        self.dec_cache.insert(y.to_vec(), out.clone());
        Ok(out)
    }

    /// 批量 joiner：一次 ORT 调用算 `n` 帧（共用同一个 decoder 状态）。
    /// 输入零拷贝借给 ORT，decoder 状态复制缓冲复用；返回 n × vocab 的 logits。
    pub(crate) fn joiner_logits_batch(
        &mut self,
        frames: &[f32],
        n: usize,
        dec: &[f32],
    ) -> Result<Vec<f32>> {
        let enc_t = TensorRef::from_array_view(([n as i64, (frames.len() / n) as i64], frames))
            .map_err(oe)?;
        self.dec_scratch.clear();
        self.dec_scratch.reserve(n * dec.len());
        for _ in 0..n {
            self.dec_scratch.extend_from_slice(dec);
        }
        let dec_t =
            TensorRef::from_array_view(([n as i64, dec.len() as i64], self.dec_scratch.as_slice()))
                .map_err(oe)?;
        let outputs = self
            .join
            .run(ort::inputs!["encoder_out" => enc_t, "decoder_out" => dec_t])
            .map_err(oe)
            .context("joiner batch run")?;
        let (_, data) = outputs[0].try_extract_tensor::<f32>().map_err(oe)?;
        Ok(data.to_vec())
    }

    /// 纯音频 greedy（lam=0）或音频+上下文联合打分（lam>0）。
    ///
    /// 联合打分在 softmax 之前并入：score(k) = log P_am(k) + lam * (log P_ctx(k|hist) - base)
    /// 逐帧改变 argmax，不是首遍识别后的文本重写。
    // 参数是解码超参的扁平展开（enc/frames/enc_dim + ctx/lam/topk/blank_bonus），
    // 拆成结构体会牵动 CLI 与 JNI 两侧调用方；此处局部豁免而非 crate 级放宽。
    #[allow(clippy::too_many_arguments)]
    pub fn greedy(
        &mut self,
        enc: &[f32],
        frames: usize,
        enc_dim: usize,
        ctx: Option<&crate::ctx::CtxNgram>,
        lam: f32,
        topk: usize,
        blank_bonus: f32,
    ) -> Result<Vec<DecodedToken>> {
        if enc.len() != frames * enc_dim {
            return Err(error::model(format!(
                "encoder 输出长度 {} 与 {}×{} 不符",
                enc.len(),
                frames,
                enc_dim
            )));
        }
        let use_ctx = ctx.is_some() && lam > 0.0;
        let mut hyp: Vec<i64> = vec![0; self.context_size];
        let mut dec = self.decoder_out(&hyp)?;
        let mut out = Vec::new();
        let mut lp = vec![0.0f32; self.vocab];
        let mut cand: Vec<(f32, i32)> = Vec::with_capacity(topk + 1);
        let mut hist: Vec<i32> = Vec::with_capacity(1024);

        // 批量推进：先按当前 decoder 状态一次算 BATCH 帧的 logits，
        // 遇到第一次非 blank 发射就作废剩余结果、更新状态后重算。
        // 连续 blank 帧（语音间停、长尾）能省掉大部分 ORT 调用。
        // 自适应批（abatch）：下一批行数 = 2×上一批有效行（发射在行 j → 有效行 j+1），
        // 全 blank 批则翻倍，上限 cap。发射越密批越小，减少作废行的计算。
        const BATCH: usize = 8;
        let cap = BATCH;
        let mut next_n = BATCH;
        let mut t = 0usize;
        let mut batch: Vec<f32> = Vec::new();
        let mut batch_start = 0usize;
        let mut batch_n = 0usize;
        let mut batch_pos = 0usize;

        while t < frames {
            if batch_pos >= batch_n {
                // 上一批全部为 blank 且未作废（batch_n>0）→ 翻倍；发射作废时已设好 next_n
                if self.abatch && batch_n > 0 {
                    next_n = (batch_n * 2).clamp(1, cap);
                }
                batch_start = t;
                batch_n = if self.abatch {
                    next_n.min(frames - t)
                } else {
                    BATCH.min(frames - t)
                };
                batch = self.joiner_logits_batch(
                    &enc[t * enc_dim..(t + batch_n) * enc_dim],
                    batch_n,
                    &dec,
                )?;
                batch_pos = 0;
            }
            let off = batch_pos * self.vocab;
            let row = &batch[off..off + self.vocab];
            // 纯音频只需要 argmax：log_softmax 是单调变换，不影响比较结果。
            // 上下文路径才需要真正的对数概率。
            if use_ctx {
                lp.copy_from_slice(row);
                log_softmax_into_inplace(&mut lp);
            }
            batch_pos += 1;
            let frame_idx = batch_start + batch_pos - 1;
            t = frame_idx + 1;

            let best = if !use_ctx {
                let mut best = 0i32;
                let mut best_score = f32::NEG_INFINITY;
                for (id, &score) in row.iter().enumerate() {
                    if self.ban[id] {
                        continue;
                    }
                    if score > best_score {
                        best_score = score;
                        best = id as i32;
                    }
                }
                best
            } else {
                let ctx = ctx.unwrap();
                // top-k（不含 blank）：保持降序的小数组，避免对 5000 维全排序
                cand.clear();
                for (id, &score) in lp.iter().enumerate() {
                    if id == 0 || self.ban[id] {
                        continue;
                    }
                    if cand.len() < topk {
                        cand.push((score, id as i32));
                        cand.sort_by(|a, b| {
                            b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
                        });
                    } else if let Some(last) = cand.last() {
                        if score > last.0 {
                            let n = cand.len() - 1;
                            cand[n] = (score, id as i32);
                            cand.sort_by(|a, b| {
                                b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
                            });
                        }
                    }
                }
                if cand.is_empty() {
                    cand.push((0.0, 0));
                }

                hist.clear();
                hist.extend(hyp.iter().map(|&v| v as i32));

                // 中心化：减去候选集上下文分的均值，避免整体抬高/压低与 blank 的竞争
                let mut sum = 0.0f32;
                for &(_, id) in cand.iter() {
                    let (v, _) = ctx.score(&hist, id);
                    sum += v;
                }
                let base = sum / cand.len() as f32;

                let mut best = 0i32;
                let mut best_score = lp[0] + blank_bonus;
                for &(_, id) in cand.iter() {
                    let (v, _) = ctx.score(&hist, id);
                    let s = lp[id as usize] + lam * (v - base);
                    if s > best_score {
                        best_score = s;
                        best = id;
                    }
                }
                best
            };

            if best != 0 {
                hyp.push(best as i64);
                let y = &hyp[hyp.len() - self.context_size..];
                dec = self.decoder_out(y)?;
                out.push(DecodedToken {
                    id: best,
                    frame: frame_idx,
                });
                // decoder 状态变了，剩余批次全部作废
                batch_n = 0;
                batch_pos = 0;
                if self.abatch {
                    next_n = ((frame_idx - batch_start + 1) * 2).clamp(1, cap);
                }
            }
        }
        Ok(out)
    }
}

fn log_softmax_into_inplace(x: &mut [f32]) {
    let mut max = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        let e = (*v - max).exp();
        *v = e;
        sum += e;
    }
    let log_sum = sum.ln();
    for v in x.iter_mut() {
        *v = v.ln() - log_sum;
    }
}

/// 跨块保留的 greedy 解码状态（流式用）。
/// 纯音频路径：只做 argmax，不算 log_softmax（单调变换，不改变比较）。
pub struct GreedyState {
    hyp: Vec<i64>,
    dec: Vec<f32>,
    pub tokens: Vec<DecodedToken>,
    /// 连续 blank 帧计数，供端点判定
    pub blank_run: usize,
    /// joiner 一次算多少帧；高端机可放大，低端机缩小
    batch: usize,
    /// 自适应批的下一批行数（Transducer.abatch 时生效）
    next_n: usize,
}

impl GreedyState {
    pub fn new(tr: &mut Transducer) -> Result<Self> {
        let hyp = vec![0i64; tr.context_size];
        let dec = tr.decoder_out(&hyp)?;
        Ok(Self {
            hyp,
            dec,
            tokens: Vec::new(),
            blank_run: 0,
            batch: 8,
            next_n: 8,
        })
    }

    pub fn set_joiner_batch(&mut self, n: usize) {
        self.batch = n.clamp(1, 32);
        self.next_n = self.batch;
    }

    pub fn reset(&mut self, tr: &mut Transducer) -> Result<()> {
        self.hyp.clear();
        self.hyp.resize(tr.context_size, 0);
        self.dec = tr.decoder_out(&self.hyp)?;
        self.tokens.clear();
        self.blank_run = 0;
        self.next_n = self.batch;
        Ok(())
    }

    /// 把 enc 里 `[from, to)` 这些帧解出来，追加到 `tokens`。
    /// `from`/`to` 是 `enc` 内的相对帧下标；`frame_base` 是本批第 0 帧的绝对帧号，
    /// 写进 token 的 `frame` 用的是绝对值，这样缓冲区回收后时间戳仍然单调。
    pub fn advance(
        &mut self,
        tr: &mut Transducer,
        enc: &[f32],
        enc_dim: usize,
        from: usize,
        to: usize,
        frame_base: usize,
    ) -> Result<()> {
        // joiner 小批量：连续 blank 帧一次算完；一旦发射 token，
        // decoder 状态变了，剩余批次作废并用新状态重算。
        // 自适应批（tr.abatch）：下一批 = 2×本批有效行（发射在行 j → 有效行 j+1；
        // 全 blank 则本批全有效），上限 batch。发射越密批越小，减少作废行的计算。
        let batch_size = self.batch;
        let vocab = tr.vocab();
        let mut t = from;
        while t < to {
            let n = if tr.abatch {
                self.next_n.min(batch_size).min(to - t)
            } else {
                batch_size.min(to - t)
            };
            let batch = &enc[t * enc_dim..(t + n) * enc_dim];
            let logits = tr.joiner_logits_batch(batch, n, &self.dec)?;
            let mut consumed = n;
            for j in 0..n {
                let off = j * vocab;
                let row = &logits[off..off + vocab];
                let mut best = 0i32;
                let mut best_score = f32::NEG_INFINITY;
                for (id, &score) in row.iter().enumerate() {
                    if tr.ban_mask()[id] {
                        continue;
                    }
                    if score > best_score {
                        best_score = score;
                        best = id as i32;
                    }
                }
                if best == 0 {
                    self.blank_run += 1;
                } else {
                    self.blank_run = 0;
                    self.hyp.push(best as i64);
                    let y = &self.hyp[self.hyp.len() - tr.context_size..];
                    self.dec = tr.decoder_out(y)?;
                    self.tokens.push(DecodedToken {
                        id: best,
                        frame: frame_base + t + j,
                    });
                    consumed = j + 1;
                    break;
                }
            }
            if tr.abatch {
                self.next_n = (consumed * 2).clamp(1, batch_size);
            }
            t += consumed;
        }
        Ok(())
    }
}

pub fn model_file(dir: &Path, stem: &str, exts: &[&str]) -> Result<std::path::PathBuf> {
    let exact = dir.join(format!("{stem}.onnx"));
    if exact.exists() {
        return Ok(exact);
    }
    let mut best: Option<std::path::PathBuf> = None;
    // 目录读不了与下面「目录里找不到 onnx」是同一类事故（模型不可用），
    // 统一归 Model，宿主只需一个「重新部署模型」的提示。
    for entry in std::fs::read_dir(dir)
        .map_err(|e| error::model(format!("模型目录不可读 {}: {e}", dir.display())))?
    {
        let path = entry?.path();
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        if !name.starts_with(stem) || !name.ends_with(".onnx") {
            continue;
        }
        if !exts.is_empty() && !exts.iter().any(|e| name.contains(e)) {
            continue;
        }
        best = Some(match best {
            None => path,
            Some(prev) => {
                if name.len() < prev.file_name().unwrap().len() {
                    path
                } else {
                    prev
                }
            }
        });
    }
    best.ok_or_else(|| error::model(format!("找不到 {stem}*.onnx in {}", dir.display())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::{XasrError, CODE_MODEL};

    #[test]
    fn ids_to_text_fast_path_matches_legacy_multi_pass() {
        let pieces: Vec<String> = vec![
            "▁".into(),
            "中".into(),
            "文".into(),
            "a".into(),
            "▁a".into(),
            " ".into(),
            "。".into(),
            "▁▁".into(),
            "x".into(),
        ];
        let char_counts = pieces
            .iter()
            .map(|p| {
                p.chars()
                    .filter(|&c| c != '\u{2581}' && !c.is_whitespace())
                    .count()
            })
            .collect();
        let tokens = Tokens {
            pieces,
            special: Vec::new(),
            latin: Vec::new(),
            char_counts,
        };
        let mut checked = 0;
        // 穷举长度 ≤ 3 的组合，覆盖 ▁/CJK/ASCII/多空格/标点边界。
        for len in 0..=3 {
            let combos = (tokens.len()).pow(len as u32);
            for mut n in 0..combos {
                let mut ids = Vec::with_capacity(len);
                for _ in 0..len {
                    ids.push((n % tokens.len()) as i32);
                    n /= tokens.len();
                }
                let mut legacy = String::new();
                for &id in &ids {
                    if let Some(p) = tokens.piece(id) {
                        legacy.push_str(p);
                    }
                }
                legacy = legacy.replace('\u{2581}', " ");
                for _ in 0..3 {
                    legacy = strip_cjk_spaces(&legacy);
                }
                let legacy = legacy.trim().to_string();
                let fast = tokens.ids_to_text(&ids);
                assert_eq!(fast, legacy, "ids={ids:?}");
                let counted: usize = ids.iter().map(|&id| tokens.char_count(id)).sum();
                let actual = fast.chars().filter(|c| !c.is_whitespace()).count();
                assert_eq!(counted, actual, "char_count mismatch ids={ids:?}");
                checked += 1;
            }
        }
        assert!(checked > 500);
    }

    #[test]
    fn tokens_load_bad_id_is_model_error() {
        let path = std::env::temp_dir().join(format!("xasr_tokens_bad_{}.txt", std::process::id()));
        std::fs::write(&path, "a 0\nb x\n").unwrap();
        let res = Tokens::load(path.to_str().unwrap());
        let _ = std::fs::remove_file(&path);
        let err = match res {
            Ok(_) => panic!("id 不是整数的 tokens.txt 应被拒绝"),
            Err(e) => e,
        };
        assert_eq!(XasrError::code_of(&err), CODE_MODEL, "err={err:#}");
    }
}

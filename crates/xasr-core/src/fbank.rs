//! Kaldi 风格 80 维 log-mel，逐位对齐 `xasr_joint_decode.py::KaldiFbank`。
// 本模块的循环下标刻意与 kaldi 参考实现同构（逐位对齐优先于写法）：改成迭代器会改变
// 浮点累加顺序，因此只在 fbank 模块范围内豁免 `needless_range_loop`，不影响其它模块。
#![allow(clippy::needless_range_loop)]
//! 参数：16k / 25ms 窗 / 10ms 移 / povey 窗 ^0.85 / 帧内预加重 0.97 / 去直流 /
//! high_freq=-400 / snip_edges=false / 边界 reflect 填充。

use realfft::num_complex::Complex;
use realfft::{RealFftPlanner, RealToComplex};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct FbankConfig {
    pub sample_rate: usize,
    pub num_bins: usize,
    pub frame_length_ms: f64,
    pub frame_shift_ms: f64,
    pub low_freq: f64,
    pub high_freq: f64,
    pub preemph: f64,
    pub snip_edges: bool,
}

impl Default for FbankConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16000,
            num_bins: 80,
            frame_length_ms: 25.0,
            frame_shift_ms: 10.0,
            low_freq: 20.0,
            high_freq: -400.0,
            preemph: 0.97,
            snip_edges: false,
        }
    }
}

pub struct KaldiFbank {
    pub config: FbankConfig,
    frame_length: usize,
    frame_shift: usize,
    padded: usize,
    window: Vec<f64>,
    mel: Vec<f64>,
    /// 每个 mel bin 的非零权重区间 [start, end)。三角滤波器在 FFT bin 轴上
    /// 是连续支撑，区间外权重恒为 0 —— 跳过这些项不改变 f64 累加结果（逐位一致），
    /// 但把每帧 80×257 的稠密乘加降到实际非零项数。
    mel_ranges: Vec<(usize, usize)>,
    r2c: Arc<dyn RealToComplex<f64>>,
}

/// 流式 fbank 可复用的临时缓冲，避免每 130ms 推进都重新分配
/// time / FFT 输入输出 / power / 单帧输出。
pub(crate) struct FbankScratch {
    time: Vec<f64>,
    spec_in: Vec<f64>,
    spec_out: Vec<Complex<f64>>,
    power: Vec<f64>,
    frame_out: Vec<f32>,
}

fn hz2mel(f: f64) -> f64 {
    1127.0 * (f.max(1e-6) / 700.0 + 1.0).ln()
}

/// numpy `mode="reflect"` 语义：两侧都不重复边缘样本。
fn reflect_index(i: isize, len: usize) -> usize {
    if i < 0 {
        (-i) as usize
    } else if i as usize >= len {
        2 * len - 2 - i as usize
    } else {
        i as usize
    }
}

impl KaldiFbank {
    pub fn new(config: FbankConfig) -> Self {
        let frame_length =
            (config.sample_rate as f64 * config.frame_length_ms / 1000.0).round() as usize;
        let frame_shift =
            (config.sample_rate as f64 * config.frame_shift_ms / 1000.0).round() as usize;
        let padded = (frame_length - 1).next_power_of_two();
        let n = frame_length as f64;
        let window: Vec<f64> = (0..frame_length)
            .map(|i| {
                let w = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (n - 1.0)).cos();
                w.powf(0.85)
            })
            .collect();
        let mel = Self::mel_matrix(&config, padded);
        let num_fft_bins = padded / 2 + 1;
        let mel_ranges: Vec<(usize, usize)> = (0..config.num_bins)
            .map(|m| {
                let row = &mel[m * num_fft_bins..(m + 1) * num_fft_bins];
                let start = row.iter().position(|&v| v != 0.0).unwrap_or(num_fft_bins);
                let end = row
                    .iter()
                    .rposition(|&v| v != 0.0)
                    .map(|i| i + 1)
                    .unwrap_or(start);
                (start, end)
            })
            .collect();
        let r2c = RealFftPlanner::<f64>::new().plan_fft_forward(padded);
        Self {
            config,
            frame_length,
            frame_shift,
            padded,
            window,
            mel,
            mel_ranges,
            r2c,
        }
    }

    fn mel_matrix(config: &FbankConfig, padded: usize) -> Vec<f64> {
        let nyquist = 0.5 * config.sample_rate as f64;
        let high = if config.high_freq < 0.0 {
            nyquist + config.high_freq
        } else {
            config.high_freq
        };
        let num_fft_bins = padded / 2 + 1;
        let lo = hz2mel(config.low_freq);
        let hi = hz2mel(high);
        let step = (hi - lo) / (config.num_bins as f64 + 1.0);
        let centers: Vec<f64> = (0..config.num_bins + 2)
            .map(|i| lo + i as f64 * step)
            .collect();
        let mut mat = vec![0.0f64; config.num_bins * num_fft_bins];
        for m in 0..config.num_bins {
            let (left, center, right) = (centers[m], centers[m + 1], centers[m + 2]);
            for b in 0..num_fft_bins {
                let freq = b as f64 * config.sample_rate as f64 / padded as f64;
                let mel = hz2mel(freq);
                let v = if left < mel && mel <= center {
                    (mel - left) / (center - left)
                } else if center < mel && mel < right {
                    (right - mel) / (right - center)
                } else {
                    0.0
                };
                mat[m * num_fft_bins + b] = v;
            }
        }
        mat
    }

    pub fn num_frames(&self, n_samples: usize) -> usize {
        if self.config.snip_edges {
            if n_samples < self.frame_length {
                0
            } else {
                (n_samples - self.frame_length) / self.frame_shift + 1
            }
        } else {
            (n_samples + self.frame_shift / 2) / self.frame_shift
        }
    }

    /// 第 0 帧窗口相对 0 的起点。snip_edges=false 时是
    /// `frame_shift/2 - frame_length/2`（默认 80-200 = -120），与 Kaldi 参考实现一致。
    fn frame_offset(&self) -> isize {
        self.frame_shift as isize / 2 - self.frame_length as isize / 2
    }

    /// 单帧预处理 + FFT + log-mel。`compute` 与流式 `compute_range` 共用，
    /// 保证取窗之后的计算逐位同序，不再出现两条路径各自漂移。
    fn frame_logmel(
        &self,
        time: &mut [f64],
        spec_in: &mut [f64],
        spec_out: &mut [Complex<f64>],
        power: &mut [f64],
        out: &mut [f32],
    ) {
        let num_bins = self.config.num_bins;
        let num_fft_bins = self.padded / 2 + 1;
        let eps = f32::EPSILON as f64;
        let mean = time.iter().sum::<f64>() / self.frame_length as f64;
        for v in time.iter_mut() {
            *v -= mean;
        }
        if self.config.preemph != 0.0 {
            let mut prev = time[0];
            time[0] -= self.config.preemph * time[0];
            for k in 1..self.frame_length {
                let cur = time[k];
                time[k] = cur - self.config.preemph * prev;
                prev = cur;
            }
        }
        for k in 0..self.frame_length {
            time[k] *= self.window[k];
        }
        spec_in.iter_mut().for_each(|v| *v = 0.0);
        spec_in[..self.frame_length].copy_from_slice(time);
        self.r2c.process(spec_in, spec_out).expect("rfft");
        for (b, c) in spec_out.iter().enumerate() {
            power[b] = c.re * c.re + c.im * c.im;
        }
        for m in 0..num_bins {
            let (b0, b1) = self.mel_ranges[m];
            let row = &self.mel[m * num_fft_bins..(m + 1) * num_fft_bins];
            let mut acc = 0.0f64;
            for b in b0..b1 {
                acc += row[b] * power[b];
            }
            out[m] = acc.max(eps).ln() as f32;
        }
    }

    pub(crate) fn make_scratch(&self) -> FbankScratch {
        FbankScratch {
            time: vec![0.0f64; self.frame_length],
            spec_in: self.r2c.make_input_vec(),
            spec_out: self.r2c.make_output_vec(),
            power: vec![0.0f64; self.padded / 2 + 1],
            frame_out: vec![0.0f32; self.config.num_bins],
        }
    }

    /// 流式用：在 `samples`（对应绝对样本起点 `base`）上计算绝对帧号
    /// `[from_frame, to_frame)` 的特征，返回 (首个完整帧号, 帧数, 特征)。
    ///
    /// 取窗与整段 `compute()` 完全一致：默认 `[i*160-120, i*160+280)`。
    /// 只有当右边界落在已喂入样本内才计算（右侧 reflect 由调用方补静音兜住）；
    /// 左边界只有在 `base == 0`（音频真正开头）时允许按 reflect 取值，
    /// 这样流式从第 0 帧起就与整段逐位一致。
    pub fn compute_range(
        &self,
        samples: &[f32],
        base: isize,
        from_frame: usize,
        to_frame: usize,
    ) -> (usize, usize, Vec<f32>) {
        let mut scratch = self.make_scratch();
        let mut out = Vec::new();
        let (first_done, count) =
            self.compute_range_into(samples, base, from_frame, to_frame, &mut scratch, &mut out);
        (first_done, count, out)
    }

    /// 复用 `scratch` 并把特征直接追加到 `out`，供流式会话避免逐块分配与二次拷贝。
    pub(crate) fn compute_range_into(
        &self,
        samples: &[f32],
        base: isize,
        from_frame: usize,
        to_frame: usize,
        scratch: &mut FbankScratch,
        out: &mut Vec<f32>,
    ) -> (usize, usize) {
        let offset = self.frame_offset();
        let len = samples.len() as isize;
        let mut first_done = from_frame;
        let mut count = 0usize;
        debug_assert_eq!(scratch.time.len(), self.frame_length);
        debug_assert_eq!(scratch.power.len(), self.padded / 2 + 1);
        debug_assert_eq!(scratch.frame_out.len(), self.config.num_bins);

        for frame in from_frame..to_frame {
            let w0 = frame as isize * self.frame_shift as isize + offset;
            let w1 = w0 + self.frame_length as isize;
            // 右边界必须已喂入；左边界仅音频最开头允许 reflect（与 compute 的 get 同语义）。
            let left_ok = w0 >= base || (base == 0 && w0 < 0 && -w0 < len);
            let right_ok = w1 <= base + len;
            if !left_ok || !right_ok {
                if count == 0 {
                    first_done = frame + 1;
                }
                continue;
            }
            for k in 0..self.frame_length {
                let a = w0 + k as isize;
                let idx = if a < 0 {
                    (-a) as usize // reflect：仅 base==0 的首帧会走到
                } else {
                    (a - base) as usize
                };
                scratch.time[k] = samples[idx] as f64;
            }
            self.frame_logmel(
                &mut scratch.time,
                &mut scratch.spec_in,
                &mut scratch.spec_out,
                &mut scratch.power,
                &mut scratch.frame_out,
            );
            out.extend_from_slice(&scratch.frame_out);
            count += 1;
        }
        (first_done, count)
    }

    /// 返回 (帧数, 帧数 × num_bins 的 f32 特征)。
    pub fn compute(&self, wave: &[f32]) -> (usize, Vec<f32>) {
        let n = self.num_frames(wave.len());
        let num_bins = self.config.num_bins;
        let num_fft_bins = self.padded / 2 + 1;
        let first = self.frame_offset();
        let need_left = (-first).max(0) as usize;

        let src_len = wave.len();
        let get = |idx: usize| -> f64 {
            // idx 是 padded 缓冲的下标
            let i = idx as isize - need_left as isize;
            let s = if i < 0 || i as usize >= src_len {
                reflect_index(i, src_len)
            } else {
                i as usize
            };
            wave[s] as f64
        };

        let mut out = vec![0.0f32; n * num_bins];
        let mut time = vec![0.0f64; self.frame_length];
        let mut spec_in = self.r2c.make_input_vec();
        let mut spec_out = self.r2c.make_output_vec();
        let mut power = vec![0.0f64; num_fft_bins];

        for frame in 0..n {
            let start = frame * self.frame_shift;
            for k in 0..self.frame_length {
                time[k] = get(start + k);
            }
            let bias = frame * num_bins;
            self.frame_logmel(
                &mut time,
                &mut spec_in,
                &mut spec_out,
                &mut power,
                &mut out[bias..bias + num_bins],
            );
        }
        (n, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_wave(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let t = i as f32 / 16000.0;
                (2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.4
                    + (2.0 * std::f32::consts::PI * 1330.0 * t + 0.3).sin() * 0.15
                    + ((i * 7919 % 1000) as f32 / 1000.0 - 0.5) * 0.02
            })
            .collect()
    }

    #[test]
    fn compute_range_matches_compute_including_first_reflect_frame() {
        let fb = KaldiFbank::new(FbankConfig::default());
        let wave = test_wave(16000 * 2 + 4321);
        let (n, full) = fb.compute(&wave);
        let (first, count, got) = fb.compute_range(&wave, 0, 0, n);
        assert_eq!(first, 0);
        assert!(count > 0);
        // 尾部右边界越界的帧留给后续输入/补静音，其余（含第 0 帧 reflect）必须逐位相等。
        assert!(count >= n - 3, "count={count} n={n}");
        for r in 0..count {
            for j in 0..80 {
                assert_eq!(got[r * 80 + j], full[r * 80 + j], "frame {r} bin {j}");
            }
        }
    }

    #[test]
    fn streaming_fbank_recycling_matches_whole() {
        let fb = KaldiFbank::new(FbankConfig::default());
        let wave = test_wave(16000 * 3 + 777);
        let (nf, full) = fb.compute(&wave);

        // 复刻 StreamSession::advance 的滚动窗口/回收逻辑（纯 fbank，不依赖 ORT）。
        let mut samples: Vec<f32> = Vec::new();
        let mut sample_base = 0usize;
        let mut samples_total = 0usize;
        let mut fbank_frames = 0usize;
        let mut feat: Vec<f32> = Vec::new();
        let chunks = [100usize, 180, 500, 1300, 2080, 2080, 999, 1, 3333];
        let mut pos = 0usize;
        let mut ci = 0usize;
        while pos < wave.len() {
            let len = chunks[ci % chunks.len()];
            ci += 1;
            let end = (pos + len).min(wave.len());
            samples.extend_from_slice(&wave[pos..end]);
            samples_total += end - pos;
            pos = end;
            let max_frame = fb.num_frames(samples_total);
            if max_frame > fbank_frames {
                let (first_ok, count, f) =
                    fb.compute_range(&samples, sample_base as isize, fbank_frames, max_frame);
                if count > 0 {
                    assert_eq!(first_ok, fbank_frames);
                    feat.extend_from_slice(&f);
                    fbank_frames += count;
                }
            }
            let keep_from = fbank_frames.saturating_mul(160).saturating_sub(200);
            if keep_from > sample_base {
                let drop = keep_from - sample_base;
                if drop <= samples.len() {
                    samples.drain(..drop);
                    sample_base = keep_from;
                }
            }
        }
        let rows = feat.len() / 80;
        assert_eq!(rows, fbank_frames);
        assert!(rows <= nf);
        for r in 0..rows {
            for j in 0..80 {
                assert_eq!(feat[r * 80 + j], full[r * 80 + j], "frame {r} bin {j}");
            }
        }
    }
}

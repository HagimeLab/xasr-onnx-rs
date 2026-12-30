//! Zipformer2 流式 encoder：T=29 / shift=16 / 115 个状态张量。
//! 关键约束（来自 2026-11-14 实测）：pl 必须自己维护、每步 += decode_chunk_len，
//! 不能用模型返回的 new_processed_lens 递推（它只 +8，会让时间轴错位一半）。

use anyhow::{Context, Result};
use ort::session::{Session, SessionInputValue};
use ort::value::{TensorRef, ValueType};

/// ORT 运行时错误（builder 配置、推理调用失败）→ `XasrError::Runtime`。
///
/// 以前这里用 `anyhow!(e.to_string())`，把 `ort::Error` 的结构（错误码、是哪个
/// API 失败的）全压成文本，宿主只能看字符串。现在保留分类，文本只用于日志。
pub fn oe<E: std::fmt::Display>(e: E) -> anyhow::Error {
    crate::error::runtime(e)
}

/// 模型加载错误（文件缺失、算子域未注册、图不合法）→ `XasrError::Model`。
/// 与 [`oe`] 分开，是因为这两种事故宿主处置不同：模型问题要引导重新部署，
/// 运行时异常才值得重试。
pub fn oe_model<E: std::fmt::Display>(e: E) -> anyhow::Error {
    crate::error::model(e)
}

pub fn open_session(
    env: &ort::environment::Environment,
    path: &str,
    threads: usize,
) -> Result<Session> {
    open_session_ep(env, path, threads, EpKind::Cpu)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpKind {
    Cpu,
    Xnnpack,
    Nnapi,
    NnapiNoCpu,
}

pub fn open_session_ep(
    env: &ort::environment::Environment,
    path: &str,
    threads: usize,
    ep: EpKind,
) -> Result<Session> {
    open_session_tuned_pool(env, path, threads, ep, true, false)
}

/// 同 [`open_session_ep`]，可选用环境全局线程池。
pub fn open_session_ep_pool(
    env: &ort::environment::Environment,
    path: &str,
    threads: usize,
    ep: EpKind,
    env_pool: bool,
) -> Result<Session> {
    open_session_tuned_pool(env, path, threads, ep, true, env_pool)
}

/// 带逐算子 profiling 的会话（CPU EP）：跑完后调 StreamingEncoder::end_profiling
/// 落盘 chrome-trace JSON。仅用于内核方向取证，生产路径不开。
pub fn open_session_profiled(
    env: &ort::environment::Environment,
    path: &str,
    threads: usize,
    profile_prefix: &str,
) -> Result<Session> {
    let mut builder = Session::builder(env)
        .map_err(oe)?
        .with_intra_threads(threads)
        .map_err(oe)?
        .with_inter_threads(1)
        .map_err(oe)?
        .with_intra_op_spinning(true)
        .map_err(oe)?
        .with_inter_op_spinning(true)
        .map_err(oe)?
        .with_profiling(profile_prefix)
        .map_err(oe)?
        // 融合模型用到 com.xasr 自定义算子域，profiling 会话同样要注册，否则加载失败。
        .with_operators(crate::xasr_op_domain().map_err(oe)?)
        .map_err(oe)?;
    builder.commit_from_file(path).map_err(oe_model)
}

/// 带设备档位的会话：低端机可关掉线程自旋，少抢 CPU；高端机保持自旋降延迟。
/// `threads == 0` 表示自适应（见 [`crate::device::auto_threads`]）。
/// `env_pool == true` 时会话用环境全局线程池（`session.use_env_pool`），
/// 需要环境在 build 时已挂 `with_global_thread_pool`；此时会话自身的
/// intra 线程数被忽略。多个会话共用一个池，避免多池交替旋转争核。
pub fn open_session_tuned(
    env: &ort::environment::Environment,
    path: &str,
    threads: usize,
    ep: EpKind,
    spin: bool,
) -> Result<Session> {
    open_session_tuned_pool(env, path, threads, ep, spin, false)
}

/// 同 [`open_session_tuned`]，可选用环境全局线程池。
pub fn open_session_tuned_pool(
    env: &ort::environment::Environment,
    path: &str,
    threads: usize,
    ep: EpKind,
    spin: bool,
    env_pool: bool,
) -> Result<Session> {
    let threads = if threads == 0 {
        crate::device::auto_threads()
    } else {
        threads
    };
    let mut builder = Session::builder(env).map_err(oe)?;
    if env_pool {
        builder = builder
            .with_config_entry("session.use_env_pool", "1")
            .map_err(oe)?;
    }
    builder = builder
        .with_intra_threads(threads)
        .map_err(oe)?
        .with_inter_threads(1)
        .map_err(oe)?
        .with_intra_op_spinning(spin)
        .map_err(oe)?
        .with_inter_op_spinning(spin)
        .map_err(oe)?
        // 注册 com.xasr 自定义算子域（SwooshR 融合核）。基线模型不引用该域，
        // 注册无副作用；融合模型（enc_fused）的 SwooshR 节点由此核执行。
        .with_operators(crate::xasr_op_domain().map_err(oe)?)
        .map_err(oe)?;
    match ep {
        EpKind::Cpu => {}
        EpKind::Xnnpack => {
            let n = std::num::NonZeroUsize::new(threads.max(1)).unwrap();
            builder = builder
                .with_execution_providers([ort::ep::XNNPACK::default()
                    .with_intra_op_num_threads(n)
                    .build()])
                .map_err(oe)?;
        }
        EpKind::Nnapi => {
            builder = builder
                .with_execution_providers([ort::ep::NNAPI::default().build()])
                .map_err(oe)?;
        }
        EpKind::NnapiNoCpu => {
            builder = builder
                .with_execution_providers([ort::ep::NNAPI::default()
                    .with_disable_cpu(true)
                    .build()])
                .map_err(oe)?;
        }
    }
    let session = builder.commit_from_file(path).map_err(oe_model)?;
    Ok(session)
}

struct StateSlot {
    input: String,
    shape: Vec<i64>,
    data: Vec<f32>,
}

pub struct StreamingEncoder {
    session: Session,
    window: usize,
    shift: usize,
    enc_dim: usize,
    slots: Vec<StateSlot>,
    /// 输出下标 -> 状态槽位；None 表示 encoder_out / new_processed_lens
    out_map: Vec<Option<usize>>,
}

impl StreamingEncoder {
    /// 每步推进的 encoder 帧数（= 模型 metadata 的 `decode_chunk_len`，1 帧 10ms）。
    /// 整段识别时，尾巴不足一个 chunk 会被 encoder 直接吞掉，调用方要据此补静音。
    pub fn chunk_frames(&self) -> usize {
        self.shift
    }

    /// 一个 chunk 对应的 16 kHz 采样点数（1 帧 10ms = 160 样本；1920 模型 = 61440 = 3.84s）。
    /// 供调用方给整段识别补尾：这是实测够用的最小量，补到边界再加一个会过补、
    /// 尾部多吐字。
    pub fn chunk_samples(&self) -> usize {
        self.shift * 160
    }

    pub fn new(session: Session) -> Result<Self> {
        let (window, shift) = {
            let md = session.metadata().map_err(oe).context("encoder metadata")?;
            let w = md.custom("T").unwrap_or_else(|| "29".into());
            let s = md.custom("decode_chunk_len").unwrap_or_else(|| "16".into());
            let w = w.parse::<usize>().map_err(|e| {
                crate::error::model(format!("encoder 元数据 T 不是整数: {w:?}: {e}"))
            })?;
            let s = s.parse::<usize>().map_err(|e| {
                crate::error::model(format!(
                    "encoder 元数据 decode_chunk_len 不是整数: {s:?}: {e}"
                ))
            })?;
            (w, s)
        };

        let mut slots = Vec::new();
        for outlet in session.inputs() {
            let name = outlet.name().to_string();
            if name == "x" || name == "processed_lens" {
                continue;
            }
            let shape = match outlet.dtype() {
                ValueType::Tensor { shape, .. } => shape,
                _ => return Err(oe_model(format!("encoder 输入 {name} 不是 tensor"))),
            };
            let shape: Vec<i64> = shape.iter().map(|d| if *d < 0 { 1 } else { *d }).collect();
            let len: i64 = shape.iter().product();
            slots.push(StateSlot {
                input: name,
                shape,
                data: vec![0.0; len as usize],
            });
        }
        if slots.is_empty() {
            return Err(oe_model(
                "encoder 没有状态输入，模型可能不是 streaming 导出",
            ));
        }

        let mut enc_dim = 512usize;
        let mut out_map = Vec::new();
        for outlet in session.outputs() {
            let name = outlet.name();
            if name == "encoder_out" {
                if let ValueType::Tensor { shape, .. } = outlet.dtype() {
                    if let Some(d) = shape.last().filter(|d| **d > 0) {
                        enc_dim = *d as usize;
                    }
                }
                out_map.push(None);
            } else {
                let input = name.strip_prefix("new_").unwrap_or(name);
                out_map.push(slots.iter().position(|s| s.input == input));
            }
        }
        Ok(Self {
            session,
            window,
            shift,
            enc_dim,
            slots,
            out_map,
        })
    }

    pub fn window(&self) -> usize {
        self.window
    }
    pub fn shift(&self) -> usize {
        self.shift
    }
    pub fn enc_dim(&self) -> usize {
        self.enc_dim
    }

    /// 结束 profiling，返回落盘的 JSON 文件名（须 open_session_profiled 打开）。
    pub fn end_profiling(&mut self) -> Result<String> {
        self.session.end_profiling().map_err(oe)
    }

    pub fn reset(&mut self) {
        for s in &mut self.slots {
            s.data.fill(0.0);
        }
    }

    pub fn run_chunk(&mut self, feat: &[f32], pl: usize) -> Result<Vec<f32>> {
        // 输入用 TensorRef 借给 ORT：x 和 115 个状态张量都不再每块 clone 一份。
        // feeds 必须在 run 返回后丢掉，才能安全地回填状态。
        let outputs = {
            let pl_buf = [pl as i64];
            let x_shape = [1i64, self.window as i64, 80i64];
            let mut feeds: Vec<(std::borrow::Cow<'_, str>, SessionInputValue<'_>)> =
                Vec::with_capacity(self.slots.len() + 2);
            feeds.push((
                "x".into(),
                TensorRef::from_array_view((x_shape, feat))
                    .map_err(oe)?
                    .into(),
            ));
            feeds.push((
                "processed_lens".into(),
                TensorRef::from_array_view(([1i64], &pl_buf[..]))
                    .map_err(oe)?
                    .into(),
            ));
            for slot in &self.slots {
                feeds.push((
                    slot.input.as_str().into(),
                    TensorRef::from_array_view((slot.shape.as_slice(), slot.data.as_slice()))
                        .map_err(oe)?
                        .into(),
                ));
            }
            self.session.run(feeds).map_err(oe).context("encoder run")?
        };

        let (shape, data) = outputs[0].try_extract_tensor::<f32>().map_err(oe)?;
        let dims: Vec<i64> = shape.iter().copied().collect();
        if dims.len() != 3 || dims[0] != 1 || dims[2] as usize != self.enc_dim {
            return Err(oe_model(format!("encoder_out 形状异常: {dims:?}")));
        }
        let enc = data.to_vec();

        // 输出状态原地回填；形状/长度不变时不再分配新的 Vec。
        for (i, (_name, value)) in outputs.iter().enumerate().skip(1) {
            let Some(Some(idx)) = self.out_map.get(i) else {
                continue;
            };
            let (shape, data) = value.try_extract_tensor::<f32>().map_err(oe)?;
            let slot = &mut self.slots[*idx];
            if slot.data.len() == data.len() {
                slot.data.copy_from_slice(data);
            } else {
                slot.data.clear();
                slot.data.extend_from_slice(data);
            }
            if slot.shape.len() != shape.len()
                || slot.shape.iter().zip(shape.iter()).any(|(a, b)| a != b)
            {
                slot.shape = shape.iter().copied().collect();
            }
        }
        Ok(enc)
    }

    /// 整段编码：返回 (帧数, frames × enc_dim)。
    pub fn encode(&mut self, frames: usize, feat: &[f32]) -> Result<(usize, Vec<f32>)> {
        self.reset();
        let mut all = Vec::new();
        let mut out_frames = 0usize;
        let mut pl = 0usize;
        while pl + self.window <= frames {
            let chunk = &feat[pl * 80..(pl + self.window) * 80];
            let enc = self.run_chunk(chunk, pl)?;
            let nf = enc.len() / self.enc_dim;
            all.extend_from_slice(&enc);
            out_frames += nf;
            pl += self.shift;
        }
        Ok((out_frames, all))
    }
}

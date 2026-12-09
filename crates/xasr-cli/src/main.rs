use anyhow::{bail, Context, Result};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;
use xasr_core::encoder::StreamingEncoder;
use xasr_core::fbank::{FbankConfig, KaldiFbank};
use xasr_core::srt::{to_srt, tokens_to_cues, Token};
use xasr_core::transducer::{model_file, Transducer};
use xasr_core::wav::read_wav_16k_mono;

const FRAME_SEC: f64 = 0.04;

struct Args {
    cmd: String,
    models: PathBuf,
    wav: PathBuf,
    /// None = 未指定，按 resolve_ort 的候选顺序自动查找
    ort: Option<PathBuf>,
    threads: usize,
    txt: Option<PathBuf>,
    srt: Option<PathBuf>,
    dump_fbank: Option<PathBuf>,
    dump_enc: Option<PathBuf>,
    dump_tokens: Option<PathBuf>,
    limit_seconds: Option<f64>,
    tail_pad: f64,
    /// 关掉 decode 的自动补尾（补到 chunk 边界 + 1 个 chunk）。
    /// 只在线性对拍 / 复现旧基线时用；正常情况下别关。
    no_auto_pad: bool,
    ep: String,
    ctx: Option<PathBuf>,
    lam: f32,
    topk: usize,
    blank_bonus: f32,
    chunk_ms: u32,
    quiet: bool,
    profile: Option<String>,
    /// None = 未传（等同 off，且不打印拓扑）；Some("auto"|"off"|"6-11")
    pin: Option<xasr_core::device::PinSpec>,
    /// joiner 会话线程数（默认 1；MLAS 的 B 打包串行、只有计算并行，收益需实测）
    join_threads: usize,
    /// 自适应 joiner 批：发射后下一批 n = clamp(2*(j+1), 1, cap)，全 blank 则翻倍到 cap。
    /// DQL per-tensor scale 会随批内容微变，非严格逐位，采纳前过 L1。
    abatch: bool,
    /// encoder/joiner/decoder 共用环境全局线程池（池大小 = 线程数）。
    /// 避免 track 交错管线里多池交替旋转争核（joiner jt4 在 track 上反而慢的根因假设）。
    env_pool: bool,
}

const USAGE: &str = "\
xasr-cli — X-ASR（Zipformer-Transducer）端侧离线语音识别 / 字幕

用法:
  xasr-cli <decode|stream|track|firstpkt> --models <dir> --wav <16k mono wav> [选项]

子命令:
  decode    整段识别：fbank → encoder → greedy → 文本 / SRT
  stream   模拟流式喂音频（0.13s 一片），用于观察中间结果
  track     整轨字幕：切句 + 进度回调，与 Android JNI 的 buildTrackCb 同一条路径
  firstpkt  首包延迟：按 0.13s 逐片喂，报「首字上屏」与「首句定稿」时刻

必填:
  --models <dir>        模型目录，需含 encoder.onnx / decoder.onnx / joiner.onnx / tokens.txt
  --wav <file>          16 kHz 单声道 PCM wav（其他格式先 ffmpeg 转换）

运行时:
  --ort <path>          ONNX Runtime 动态库（文件或所在目录）。省略时按顺序查找：
                        1) 环境变量 ORT_DYLIB_PATH
                        2) 可执行文件同目录及其 lib/ 子目录
                        3) 模型目录、当前目录
                        4) 系统库路径（Linux/macOS）
                        5) 交给系统加载器（PATH / ldconfig）
  --ep <kind>           执行后端：cpu（默认）| xnnpack | nnapi | nnapi-nocpu
  --threads <N|auto>    ORT 线程数，默认 4；auto = 在线核/2，夹在 3..6
  --join-threads <N>    joiner 会话线程数，默认 1；离线 decode 用 4 更快，
                        App 的 track 交错路径请保持 1

输出:
  --txt <out>           文本；track 子命令输出 JSON 分句
  --srt <out>           decode 输出 SRT 字幕
  --quiet               不打印统计，只写结果文件

调优 / 诊断:
  --tail-pad <sec>      decode 默认补一个 decode_chunk_len 当右上下文，这里只加
                        额外余量（取较大值）；正常不需要
  --no-auto-pad         关掉 decode 的自动补尾（复现旧基线 / 排查用）
  --limit-seconds <s>   只处理前 N 秒
  --chunk-ms <ms>       stream 的喂片长度，默认 130
  --ctx <file> --lam <x> --topk <k>   上下文 n-gram 联合解码（默认关闭）
  --pin <auto|off|cpus> 大核亲和（Linux/Android），默认 off
  --profile <prefix>    仅 decode：导出 chrome-trace（需官方全量 ORT）
  --dump-fbank/--dump-enc/--dump-tokens <file>   回归比对用的中间结果
  --abatch / --env-pool 实验开关，默认关

示例:
  xasr-cli track  --models models/xasr-3840ms-int8-combo --wav 60s.wav --txt out.json
  xasr-cli decode --models models/xasr-3840ms-int8-combo --wav 60s.wav --srt out.srt
  xasr-cli decode --models models/xasr-3840ms-int8-combo --wav a.wav --ort /opt/onnxruntime/lib

其他:
  -h, --help     显示本帮助
  -V, --version  显示版本
";

fn usage() -> ! {
    eprint!("{USAGE}");
    std::process::exit(2)
}

fn help() -> ! {
    print!("{USAGE}");
    std::process::exit(0)
}

/// ONNX Runtime 动态库的候选文件名（按平台）。
fn ort_dylib_names() -> Vec<String> {
    let base = format!(
        "{}onnxruntime{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    if cfg!(windows) {
        vec![base]
    } else {
        // 部分发行包只带带版本号的 soname
        vec![base.clone(), format!("{base}.1"), format!("{base}.1.27")]
    }
}

fn pick_in_dir(dir: &Path) -> Option<PathBuf> {
    for name in ort_dylib_names() {
        let cand = dir.join(&name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

/// 解析 ONNX Runtime 路径：显式参数 > 环境变量 > 程序/模型/系统常见位置。
///
/// 返回 `None` 表示交给系统加载器（PATH、ldconfig 等），此时若仍失败会在初始化阶段报错。
fn resolve_ort(explicit: Option<&Path>, models: &Path) -> Option<PathBuf> {
    if let Some(p) = explicit {
        if p.is_dir() {
            if let Some(found) = pick_in_dir(p) {
                return Some(found);
            }
        } else {
            return Some(p.to_path_buf());
        }
    }

    if let Ok(v) = std::env::var("ORT_DYLIB_PATH") {
        if !v.is_empty() {
            let p = PathBuf::from(v);
            if p.is_dir() {
                if let Some(found) = pick_in_dir(&p) {
                    return Some(found);
                }
            } else if p.is_file() {
                return Some(p);
            }
        }
    }

    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(d) = exe.parent() {
            dirs.push(d.to_path_buf());
            dirs.push(d.join("lib"));
        }
    }
    dirs.push(models.to_path_buf());
    dirs.push(models.join("lib"));
    if let Ok(cwd) = std::env::current_dir() {
        dirs.push(cwd.clone());
        dirs.push(cwd.join("lib"));
    }

    #[cfg(target_os = "linux")]
    for d in [
        "/usr/lib",
        "/usr/local/lib",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib/aarch64-linux-gnu",
        "/opt/onnxruntime/lib",
    ] {
        dirs.push(PathBuf::from(d));
    }
    #[cfg(target_os = "macos")]
    for d in [
        "/opt/homebrew/lib",
        "/usr/local/lib",
        "/opt/onnxruntime/lib",
    ] {
        dirs.push(PathBuf::from(d));
    }

    for d in dirs {
        if let Some(found) = pick_in_dir(&d) {
            return Some(found);
        }
    }
    None
}

/// `--ort` 明确指了路径却加载不了时，给出可执行的排查提示。
fn ort_error_hint(path: &Path) -> String {
    format!(
        "无法加载 ONNX Runtime：{}\n\
         排查：\n\
         1) 确认是这个平台的动态库（Windows 为 onnxruntime.dll，Linux 为 libonnxruntime.so，\
         macOS 为 libonnxruntime.dylib）；\n\
         2) 版本需 1.27 及以上（本框架按 ORT 1.27 API 编译）；\n\
         3) 只支持 64 位；Android 请用 arm64-v8a 包；\n\
         4) 也可以设置环境变量 ORT_DYLIB_PATH 指向该库，或用 --ort 指定所在目录。",
        path.display()
    )
}

fn parse_args() -> Args {
    let mut it = std::env::args().skip(1);
    let cmd = match it.next().as_deref() {
        Some(c @ ("decode" | "stream" | "track" | "firstpkt")) => c.to_string(),
        Some("-h" | "--help" | "help") => help(),
        Some("-V" | "--version") => {
            println!("xasr-cli {}", env!("CARGO_PKG_VERSION"));
            std::process::exit(0)
        }
        _ => usage(),
    };
    let mut models = None;
    let mut wav = None;
    let mut ort = None;
    let mut threads = 4usize;
    let mut txt = None;
    let mut srt = None;
    let mut dump_fbank = None;
    let mut dump_enc = None;
    let mut dump_tokens = None;
    let mut limit_seconds = None;
    let mut tail_pad = 0.0f64;
    let mut no_auto_pad = false;
    let mut ep = String::from("cpu");
    let mut ctx = None;
    let mut lam = 0.0f32;
    let mut topk = 3usize;
    let mut blank_bonus = 0.0f32;
    let mut chunk_ms = 130u32;
    let mut quiet = false;
    let mut profile = None;
    let mut pin = None;
    let mut join_threads = 1usize;
    let mut abatch = false;
    let mut env_pool = false;
    while let Some(a) = it.next() {
        let val = |it: &mut std::iter::Skip<std::env::Args>| it.next().unwrap_or_else(|| usage());
        match a.as_str() {
            "--models" => models = Some(PathBuf::from(val(&mut it))),
            "--wav" => wav = Some(PathBuf::from(val(&mut it))),
            "--ort" => ort = Some(PathBuf::from(val(&mut it))),
            "--threads" => {
                let s = val(&mut it);
                threads = if s.eq_ignore_ascii_case("auto") {
                    0
                } else {
                    s.parse().unwrap_or(4)
                };
            }
            "--txt" => txt = Some(PathBuf::from(val(&mut it))),
            "--srt" => srt = Some(PathBuf::from(val(&mut it))),
            "--dump-fbank" => dump_fbank = Some(PathBuf::from(val(&mut it))),
            "--dump-enc" => dump_enc = Some(PathBuf::from(val(&mut it))),
            "--dump-tokens" => dump_tokens = Some(PathBuf::from(val(&mut it))),
            "--limit-seconds" => limit_seconds = val(&mut it).parse().ok(),
            "--tail-pad" => tail_pad = val(&mut it).parse().unwrap_or(0.0),
            "--no-auto-pad" => no_auto_pad = true,
            "--ep" => ep = val(&mut it),
            "--ctx" => ctx = Some(PathBuf::from(val(&mut it))),
            "--lam" => lam = val(&mut it).parse().unwrap_or(0.0),
            "--topk" => topk = val(&mut it).parse().unwrap_or(3),
            "--blank-bonus" => blank_bonus = val(&mut it).parse().unwrap_or(0.0),
            "--chunk-ms" => chunk_ms = val(&mut it).parse().unwrap_or(130),
            "--quiet" => quiet = true,
            "--profile" => profile = Some(val(&mut it)),
            "--pin" => {
                let s = val(&mut it);
                match xasr_core::device::PinSpec::parse(&s) {
                    Ok(p) => pin = Some(p),
                    Err(e) => {
                        eprintln!("{e}");
                        usage();
                    }
                }
            }
            "--join-threads" => join_threads = val(&mut it).parse().unwrap_or(1).max(1),
            "--abatch" => abatch = true,
            "--env-pool" => env_pool = true,
            other => {
                eprintln!("未知参数: {other}");
                usage()
            }
        }
    }
    Args {
        cmd,
        models: models.unwrap_or_else(|| usage()),
        wav: wav.unwrap_or_else(|| usage()),
        ort,
        threads,
        txt,
        srt,
        dump_fbank,
        dump_enc,
        dump_tokens,
        limit_seconds,
        tail_pad,
        no_auto_pad,
        ep,
        ctx,
        lam,
        topk,
        blank_bonus,
        chunk_ms,
        quiet,
        profile,
        pin,
        join_threads,
        abatch,
        env_pool,
    }
}

fn write_bin(path: &Path, magic: &[u8; 4], frames: usize, dim: usize, data: &[f32]) -> Result<()> {
    let mut f =
        std::fs::File::create(path).with_context(|| format!("create {}", path.display()))?;
    f.write_all(magic)?;
    f.write_all(&(frames as u32).to_le_bytes())?;
    f.write_all(&(dim as u32).to_le_bytes())?;
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    f.write_all(&bytes)?;
    Ok(())
}

fn peak_rss_mb() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in s.lines() {
        if let Some(v) = line.strip_prefix("VmHWM:") {
            let kb: u64 = v.split_whitespace().next()?.parse().ok()?;
            return Some(kb / 1024);
        }
    }
    None
}

/// 按需装配环境：可选的全局线程池 + 构建。
fn build_env(
    eb: ort::environment::EnvironmentBuilder,
    threads_eff: usize,
    env_pool: bool,
) -> Result<ort::environment::Environment> {
    let eb = if env_pool {
        let gtp = ort::environment::GlobalThreadPoolOptions::default()
            .with_intra_threads(threads_eff)
            .map_err(|e| anyhow::anyhow!("全局线程池配置失败: {e}"))?;
        // 自旋保持 ORT 默认（开）：共享池内 encoder/joiner 相位交替，
        // 热线程直接复用，无双池争核；关自旋会拖慢 encoder 的细粒度并行段（实测 +8%）。
        eb.with_global_thread_pool(gtp)
    } else {
        eb
    };
    eb.build()
        .map_err(|e| anyhow::anyhow!("ONNX Runtime 初始化失败: {e}"))
}

fn main() -> Result<()> {
    let args = parse_args();
    if args.threads == 0 {
        eprintln!(
            "threads: auto -> {} (online cores = {})",
            xasr_core::device::auto_threads(),
            xasr_core::device::online_cores()
        );
    }
    let t0 = Instant::now();

    // 先确认模型文件齐全，再碰运行时：缺东西时报错更直白。
    let enc_path = model_file(&args.models, "encoder", &["int8"])?;
    let dec_path = model_file(&args.models, "decoder", &[])?;
    let join_path = model_file(&args.models, "joiner", &["int8"])?;
    let tokens_path = args.models.join("tokens.txt");
    if !tokens_path.exists() {
        bail!(
            "模型目录缺少 tokens.txt：{}\n\
             用 scripts/fetch_model.ps1（或 .sh）下载生产模型包，\
             或用 --models 指向含 encoder.onnx / decoder.onnx / joiner.onnx / tokens.txt 的目录",
            tokens_path.display()
        );
    }

    let threads_eff = if args.threads == 0 {
        xasr_core::device::auto_threads()
    } else {
        args.threads
    };

    let ort_path = resolve_ort(args.ort.as_deref(), &args.models);
    let env = match &ort_path {
        Some(p) => build_env(
            ort::init_from(p).map_err(|_| anyhow::anyhow!(ort_error_hint(p)))?,
            threads_eff,
            args.env_pool,
        )?,
        None => {
            // 没找到库文件：交给系统加载器（PATH / ldconfig）。这里静默掉 ort 内部的 panic 输出，
            // 换成带排查步骤的错误，避免使用者看到一串 Rust panic。
            let prev = std::panic::take_hook();
            std::panic::set_hook(Box::new(|_| {}));
            let attempt = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                build_env(ort::init(), threads_eff, args.env_pool)
            }));
            std::panic::set_hook(prev);
            match attempt {
                Ok(r) => r?,
                Err(_) => bail!("{}", ort_error_hint(Path::new("(未找到)"))),
            }
        }
    };

    // 大核亲和：Encoder 档要在建 encoder 会话之前钉住调用线程（ORT 工作线程继承亲和），
    // 建完即恢复；Self 档/Encoder 档之后再钉一次调用线程，让 fbank/decoder/joiner
    // （都跑在调用线程上）落在大核。详见 device.rs 模块注释。
    let pin_plan = match &args.pin {
        None => xasr_core::device::PinPlan::None,
        Some(spec) => {
            let topo = xasr_core::device::topology();
            let plan = xasr_core::device::pin_plan(spec, threads_eff, &topo);
            eprintln!("cpu         {topo}");
            eprintln!("pin         {plan:?}");
            plan
        }
    };
    let _enc_pin_guard = match &pin_plan {
        xasr_core::device::PinPlan::Encoder(cpus) => Some(
            xasr_core::device::pin_current_to(cpus)
                .with_context(|| format!("钉线程到 {cpus:?} 失败"))?,
        ),
        _ => None,
    };

    let ep_kind = match args.ep.as_str() {
        "cpu" => xasr_core::encoder::EpKind::Cpu,
        "xnnpack" => xasr_core::encoder::EpKind::Xnnpack,
        "nnapi" => xasr_core::encoder::EpKind::Nnapi,
        "nnapi-nocpu" => xasr_core::encoder::EpKind::NnapiNoCpu,
        other => bail!("未知 --ep: {other}"),
    };
    let enc_session = match (&args.profile, args.cmd.as_str()) {
        (Some(p), "decode") => xasr_core::encoder::open_session_profiled(
            &env,
            enc_path.to_str().unwrap(),
            args.threads,
            p,
        )?,
        (Some(_), _) => bail!("--profile 只支持 decode 子命令"),
        _ => {
            if args.env_pool {
                xasr_core::encoder::open_session_ep_pool(
                    &env,
                    enc_path.to_str().unwrap(),
                    args.threads,
                    ep_kind,
                    true,
                )?
            } else {
                xasr_core::encoder::open_session_ep(
                    &env,
                    enc_path.to_str().unwrap(),
                    args.threads,
                    ep_kind,
                )?
            }
        }
    };
    let dec_session = if args.env_pool {
        xasr_core::encoder::open_session_ep_pool(
            &env,
            dec_path.to_str().unwrap(),
            1,
            ep_kind,
            true,
        )?
    } else {
        xasr_core::encoder::open_session_ep(&env, dec_path.to_str().unwrap(), 1, ep_kind)?
    };
    let join_session = if args.env_pool {
        xasr_core::encoder::open_session_ep_pool(
            &env,
            join_path.to_str().unwrap(),
            args.join_threads,
            ep_kind,
            true,
        )?
    } else {
        xasr_core::encoder::open_session_ep(
            &env,
            join_path.to_str().unwrap(),
            args.join_threads,
            ep_kind,
        )?
    };
    // encoder 会话已建好，ORT 工作线程亲和已继承，恢复调用线程原亲和。
    drop(_enc_pin_guard);
    let _self_pin_guard = match pin_plan.cpus() {
        Some(cpus) => Some(
            xasr_core::device::pin_current_to(cpus)
                .with_context(|| format!("钉调用线程到 {cpus:?} 失败"))?,
        ),
        None => None,
    };
    if args.pin.is_some() {
        let mut threads = xasr_core::device::thread_affinity_summary();
        threads.sort();
        for (name, cpus) in threads {
            eprintln!("thread      {name:<24} cpus={cpus:?}");
        }
    }
    let mut encoder = StreamingEncoder::new(enc_session)?;
    let mut transducer = Transducer::new(dec_session, join_session, tokens_path.to_str().unwrap())?;
    if args.abatch {
        transducer.set_adaptive_batch(true);
    }
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if args.cmd == "stream" {
        let audio = read_wav_16k_mono(args.wav.to_str().unwrap())?;
        let mut samples = audio.samples;
        if let Some(limit) = args.limit_seconds {
            let n = (limit * 16000.0) as usize;
            if samples.len() > n {
                samples.truncate(n);
            }
        }
        let audio_sec = samples.len() as f64 / 16000.0;
        let chunk = (args.chunk_ms as usize * 16).max(160);
        let mut sess = xasr_core::stream::StreamSession::new(encoder, transducer)?;
        let t1 = Instant::now();
        let mut last = String::new();
        let mut updates = 0usize;
        let mut pos = 0usize;
        while pos < samples.len() {
            let end = (pos + chunk).min(samples.len());
            let text = sess.feed(&samples[pos..end])?;
            if text != last {
                updates += 1;
                last = text;
            }
            pos = end;
        }
        let final_text = sess.finish()?;
        let stream_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Some(p) = &args.txt {
            std::fs::write(p, &final_text).with_context(|| format!("write {}", p.display()))?;
        }
        if !args.quiet {
            println!("cmd         stream (chunk {} ms)", args.chunk_ms);
            println!("models      {}", args.models.display());
            println!("audio       {:.2}s", audio_sec);
            println!(
                "timing      load={:.0}ms stream={:.0}ms total={:.0}ms",
                load_ms, stream_ms, total_ms
            );
            println!("rtf         stream={:.3}", (stream_ms / 1000.0) / audio_sec);
            println!("updates     {}", updates);
            println!("tokens      {}", sess.all_tokens().len());
            println!("text        {final_text}");
        }
        return Ok(());
    }

    if args.cmd == "firstpkt" {
        // 首包延迟：按 build_track_cb 同款 0.13s 喂片，报两个口径——
        // first_text = 第一个非空中间结果（首字上屏，冷启动含模型加载）；
        // first_seg  = 第一句被端点切句定稿（首行字幕落定）。
        let audio = read_wav_16k_mono(args.wav.to_str().unwrap())?;
        let mut samples = audio.samples;
        if let Some(limit) = args.limit_seconds {
            let n = (limit * 16000.0) as usize;
            if samples.len() > n {
                samples.truncate(n);
            }
        }
        let audio_sec = samples.len() as f64 / 16000.0;
        let mut sess = xasr_core::stream::StreamSession::new(encoder, transducer)?;
        let t1 = Instant::now();
        let mut pos = 0usize;
        let mut first_text: Option<(f64, String)> = None;
        let mut first_line: Option<(f64, String)> = None;
        let mut first_seg: Option<(f64, String)> = None;
        let mut last_utt = 0usize;
        let mut last_text = String::new();
        const FEED: usize = 2080; // 130 ms，与 build_track_cb 一致
        while pos < samples.len() {
            let end = (pos + FEED).min(samples.len());
            let text = sess.feed(&samples[pos..end])?;
            pos = end;
            let ms = t1.elapsed().as_secs_f64() * 1000.0;
            if first_text.is_none() && !text.trim().is_empty() {
                first_text = Some((ms, text.clone()));
            }
            let utt = sess.utterance_start();
            // 首行口径与 track 一致：累计满 18 个非空白字符即可切一行上屏。
            let chars = text.chars().filter(|c| !c.is_whitespace()).count();
            if first_line.is_none() && !text.trim().is_empty() && (chars >= 18 || utt > last_utt) {
                first_line = Some((ms, text.clone()));
            }
            if first_seg.is_none() && utt > last_utt && !last_text.trim().is_empty() {
                first_seg = Some((ms, last_text.clone()));
            }
            last_utt = utt;
            last_text = text;
        }
        let tail = sess.finish()?;
        let ms = t1.elapsed().as_secs_f64() * 1000.0;
        if first_seg.is_none() {
            if !tail.trim().is_empty() {
                first_seg = Some((ms, tail.clone()));
            } else if !last_text.trim().is_empty() {
                first_seg = Some((ms, last_text.clone()));
            }
        }
        if !args.quiet {
            println!("cmd         firstpkt (feed {:.0} ms)", FEED as f64 / 16.0);
            println!("audio       {:.2}s", audio_sec);
            println!("load        {:.0}ms", load_ms);
            match &first_text {
                Some((ms, t)) => {
                    println!("first_text  {:.0}ms warm / {:.0}ms cold", ms, load_ms + ms);
                    println!("first_text# {t}");
                }
                None => println!("first_text  none"),
            }
            match &first_line {
                Some((ms, t)) => {
                    println!("first_line  {:.0}ms warm / {:.0}ms cold", ms, load_ms + ms);
                    println!("first_line# {t}");
                }
                None => println!("first_line  none"),
            }
            match &first_seg {
                Some((ms, t)) => {
                    println!("first_seg   {:.0}ms warm / {:.0}ms cold", ms, load_ms + ms);
                    println!("first_seg#  {t}");
                }
                None => println!("first_seg   none"),
            }
        }
        return Ok(());
    }

    if args.cmd == "track" {
        // 与 GIme TrackBuilder 完全同路径：StreamSession::build_track_cb
        let audio = read_wav_16k_mono(args.wav.to_str().unwrap())?;
        let mut samples = audio.samples;
        if let Some(limit) = args.limit_seconds {
            let n = (limit * 16000.0) as usize;
            if samples.len() > n {
                samples.truncate(n);
            }
        }
        let audio_sec = samples.len() as f64 / 16000.0;
        if args.tail_pad > 0.0 {
            samples.resize(samples.len() + (args.tail_pad * 16000.0) as usize, 0.0);
        }
        let mut sess = xasr_core::stream::StreamSession::new(encoder, transducer)?;
        let t1 = Instant::now();
        let segs = sess.build_track_cb(&samples, 18, |_, _| true)?;
        let track_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut json = String::from("[");
        for (i, (s0, s1, t)) in segs.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            json.push_str(&format!(
                "{{\"s\":{:.2},\"e\":{:.2},\"t\":{}}}",
                s0,
                s1,
                serde_json::json!(t)
            ));
        }
        json.push(']');
        if let Some(p) = &args.txt {
            std::fs::write(p, &json).with_context(|| format!("write {}", p.display()))?;
        }
        if !args.quiet {
            println!("cmd         track (build_track_cb, max_chars=18)");
            println!("audio       {:.2}s", audio_sec);
            println!(
                "timing      load={:.0}ms track={:.0}ms total={:.0}ms",
                load_ms, track_ms, total_ms
            );
            println!("rtf         track={:.3}", (track_ms / 1000.0) / audio_sec);
            println!("segs        {}", segs.len());
            if let Some((s0, s1, t)) = segs.last() {
                println!("tail        [{s0:.2}-{s1:.2}] {t}");
            }
        }
        return Ok(());
    }

    let audio = read_wav_16k_mono(args.wav.to_str().unwrap())?;
    let mut samples = audio.samples;
    if let Some(limit) = args.limit_seconds {
        let n = (limit * 16000.0) as usize;
        if samples.len() > n {
            samples.truncate(n);
        }
    }
    let audio_sec = samples.len() as f64 / 16000.0;

    // decode 的补尾：`Encoder::encode` 的循环是 `pl + window <= frames`，凑不满一个
    // window 的尾帧会被直接丢弃，短句的尾字整段消失。
    //
    // 默认补「一个 chunk」（1920 模型 = 3.84s）。2026-12-09 AISHELL 同集 100 条实测
    // （1519 字参考）：
    //   不补         CER 47.47%，全对 1/100   —— 3–5s 短句基本残废
    //   固定 2.1s    CER 11.59%，全对 37/100  —— 旧默认，仍吞尾字
    //   一个 chunk   CER  3.88%，全对 61/100  —— 与固定 4.0s（3.82%/62）等效
    //   「到边界+一个chunk」（3.84–7.68s）CER 4.15%/59，且 4 例尾部多吐 1 字
    // 即：补够一个 chunk 就够，再多会过补给模型回声（尾部幻听），所以不做边界对齐。
    let auto_pad = if args.no_auto_pad {
        0
    } else {
        encoder.chunk_samples()
    };
    let user_pad = (args.tail_pad.max(0.0) * 16000.0) as usize;
    let pad = auto_pad.max(user_pad);
    if pad > 0 {
        samples.resize(samples.len() + pad, 0.0);
    }

    let t1 = Instant::now();
    let fbank = KaldiFbank::new(FbankConfig::default());
    let (n_frames, feat) = fbank.compute(&samples);
    let fbank_ms = t1.elapsed().as_secs_f64() * 1000.0;
    if let Some(p) = &args.dump_fbank {
        write_bin(p, b"XFB1", n_frames, 80, &feat)?;
    }

    let t2 = Instant::now();
    let (enc_frames, enc) = encoder.encode(n_frames, &feat)?;
    let enc_ms = t2.elapsed().as_secs_f64() * 1000.0;
    if let Some(p) = &args.dump_enc {
        write_bin(p, b"XEN1", enc_frames, encoder.enc_dim(), &enc)?;
    }

    let ctx_model = match (&args.ctx, args.lam > 0.0) {
        (Some(p), true) => Some(
            xasr_core::ctx::CtxNgram::load(p, &transducer.latin_ids(), 0.0)
                .with_context(|| format!("load ctx {}", p.display()))?,
        ),
        _ => None,
    };
    let t3 = Instant::now();
    let ids = transducer.greedy(
        &enc,
        enc_frames,
        encoder.enc_dim(),
        ctx_model.as_ref(),
        args.lam,
        args.topk,
        args.blank_bonus,
    )?;
    let decode_ms = t3.elapsed().as_secs_f64() * 1000.0;

    if args.profile.is_some() {
        let f = encoder.end_profiling()?;
        println!("profile     {f}");
    }

    let text = transducer
        .tokens
        .ids_to_text(&ids.iter().map(|t| t.id).collect::<Vec<_>>());
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if let Some(p) = &args.txt {
        std::fs::write(p, &text).with_context(|| format!("write {}", p.display()))?;
    }
    if let Some(p) = &args.dump_tokens {
        let payload = serde_json::json!({
            "ids": ids.iter().map(|t| t.id).collect::<Vec<_>>(),
            "frames": ids.iter().map(|t| t.frame).collect::<Vec<_>>(),
            "text": text,
            "enc_frames": enc_frames,
            "fbank_frames": n_frames,
        });
        std::fs::write(p, serde_json::to_vec_pretty(&payload)?)
            .with_context(|| format!("write {}", p.display()))?;
    }

    let mut tokens = Vec::with_capacity(ids.len());
    for (i, t) in ids.iter().enumerate() {
        let start = t.frame as f64 * FRAME_SEC;
        let end = ids
            .get(i + 1)
            .map(|n| n.frame as f64 * FRAME_SEC)
            .unwrap_or(start + 0.4)
            .max(start + 0.08);
        if let Some(p) = transducer.tokens.piece(t.id) {
            tokens.push(Token {
                text: p.replace('\u{2581}', " "),
                start,
                end,
            });
        }
    }
    let cues = tokens_to_cues(&tokens);
    let mut cues = cues;
    for c in &mut cues {
        c.end = c.end.min(audio_sec);
        if c.end <= c.start {
            c.start = (c.end - 0.30).max(0.0);
        }
    }
    cues.retain(|c| c.end > c.start);
    if let Some(p) = &args.srt {
        std::fs::write(p, to_srt(&cues)).with_context(|| format!("write {}", p.display()))?;
    }

    if !args.quiet {
        println!("models      {}", args.models.display());
        println!("ep          {}", args.ep);
        match &ort_path {
            Some(p) => println!("ort         {}", p.display()),
            None => println!("ort         system loader"),
        }
        if let Some(p) = &args.ctx {
            println!(
                "ctx         {} (lam={} topk={})",
                p.display(),
                args.lam,
                args.topk
            );
        }
        println!(
            "audio       {:.2}s  fbank_frames={}  enc_frames={}",
            audio_sec, n_frames, enc_frames
        );
        println!(
            "timing      load={:.0}ms fbank={:.0}ms encode={:.0}ms decode={:.0}ms total={:.0}ms",
            load_ms, fbank_ms, enc_ms, decode_ms, total_ms
        );
        println!(
            "rtf         enc={:.3} total={:.3}",
            (enc_ms / 1000.0) / audio_sec,
            (total_ms / 1000.0) / audio_sec
        );
        println!("tokens      {}", ids.len());
        println!("text        {text}");
        if let Some(mb) = peak_rss_mb() {
            println!("rss         {mb} MB (peak)");
        }
        if let Some(p) = &args.srt {
            println!("srt         {} cues -> {}", cues.len(), p.display());
        }
    }
    Ok(())
}

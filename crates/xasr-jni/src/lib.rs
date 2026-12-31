//! JNI 桥：Java 侧 `native` 方法 → Rust。
//!
//! **包名不写死在源码里**：导出符号由 `build.rs` 按构建时的环境变量生成
//!
//! - `XASR_JNI_PACKAGE`（默认 `com.fan.shuatiku`）
//! - `XASR_JNI_CLASS`（默认 `XasrNative`）
//!
//! 所以接自己的 App 时不用改 Rust 代码，构建前设好这两个变量即可：
//!
//! ```powershell
//! $env:XASR_JNI_PACKAGE = "com.example.asr"; $env:XASR_JNI_CLASS = "NativeAsr"
//! pwsh scripts/build_android.ps1 -Out app/src/main/jniLibs/arm64-v8a
//! ```
//!
//! Java 侧契约（方法名固定，类名/包名可换）：
//! ```java
//! static native long create(String modelDir, String ortLibPath, int threads, int batch, boolean spin);
//! static native String feed(long handle, float[] pcm);   // 返回当前整句累积文本
//! static native String feedBuffer(long handle, ByteBuffer pcm); // direct buffer 零拷贝版
//! static native String finish(long handle);
//! static native void reset(long handle);
//! static native void destroy(long handle);
//! static native int  lastErrorCode();   // 最近一次调用的错误码
//! ```
//!
//! `feedBuffer` / `buildTrackBuffer` / `buildTrackCbBuffer` 接收 direct `ByteBuffer`
//! （或其 `slice()` / `duplicate()` 视图）：Java 侧用
//! `ByteBuffer.allocateDirect(n * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()`
//! 填好后传原 ByteBuffer（需要传子区间时先 `slice()` 再传）；JNI 只读取 direct
//! buffer 的地址和容量，不读取 Java 侧 position/limit。相比现有 `float[]` 接口
//! 不再把整段 PCM 拷进 Rust 堆，1 小时音频可省约 230 MB 原生内存。
//! 旧的 `float[]` 接口保留兼容。
//!
//! 错误码（只增不改，按值 switch）：`0` 成功、`1` 模型、`2` 音频格式、
//! `3` ORT 运行时、`4` 调用方取消、`5` IO、`9` 未分类。
//! 返回空串 / `0` / `[]` 时先读 `lastErrorCode()` 再决定处置——不要匹配错误文本。
//!
//! 下面的 `imp_*` 是实现体；对外的 `Java_<pkg>_<Class>_<method>` 壳子由
//! `build.rs` 生成后 `include!` 进来（见文件末尾）。
//!
//! 设计要点：
//! - handle 是 `Box::into_raw` 的裸指针，Java 侧必须配对调用 destroy
//! - handle **非线程安全**：每个方法都直接 `&mut *handle` 取独占引用，无锁；同一 handle 的
//!   任意两个调用必须串行，destroy 必须在该 handle 的所有调用（含 ProgressCb 回调）返回之后
//! - ProgressCb 在调用线程的 JNI 栈内同步回调，回调里不能重入本模块任何 handle 方法
//! - feed 返回 String，避免每次回调整句拼接
//! - ORT 用 load-dynamic，路径由 Java 传（GIme 的 applicationInfo.nativeLibraryDir）
//! - 大核亲和（见 xasr_core::device 模块注释）：真机实测无收益，默认关，
//!   Java 可调 `setPinAffinity(true)` 开启（用于其它机型验证）。

use jni::objects::{JByteBuffer, JClass, JFloatArray, JObject, JString, JValue};
use jni::sys::{jboolean, jint, jlong, jstring};
use jni::JNIEnv;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::Once;
use std::time::Instant;

use xasr_core::device::{self, PinPlan};
use xasr_core::encoder::{open_session_tuned, EpKind, StreamingEncoder};
use xasr_core::error::XasrError;
use xasr_core::stream::StreamSession;
use xasr_core::transducer::{model_file, Transducer};

static ORT_INIT: Once = Once::new();
static ORT_ENV: once_cell::sync::OnceCell<ort::environment::Environment> =
    once_cell::sync::OnceCell::new();

/// 大核亲和总开关（默认关）。2026-11-24 真机 A/B（M600 Pro，4T/2T 各 8 对，见 ROADMAP）：
/// Self/Encoder 两档收益均在 -0.3%~-0.9%（噪声内），按「无收益不进生产」默认关闭；
/// 其他机型（如 4×A78 大核的 8 核机）可由 Java 调 setPinAffinity(true) 开启验证。
/// 只影响之后创建的会话；对已创建的会话，识别期间的调用线程钉核也按创建时算好的计划执行。
static PIN_ENABLED: AtomicBool = AtomicBool::new(false);
/// create 时算好的识别期调用线程钉核目标；None = 不钉。
static SELF_PIN: once_cell::sync::OnceCell<Option<Vec<usize>>> = once_cell::sync::OnceCell::new();

/// 最近一次调用的错误码（0 = 成功）。Java 侧用 `lastErrorCode()` 取，
/// 避免解析返回字符串来判定故障类型。
static LAST_ERR: AtomicI32 = AtomicI32::new(0);

/// 记录失败并返回码；成功路径统一 `clear_err()`。
fn note_err(e: &anyhow::Error) -> i32 {
    let code = XasrError::classify(e).code();
    LAST_ERR.store(code, Ordering::Relaxed);
    code
}

fn clear_err() {
    LAST_ERR.store(0, Ordering::Relaxed);
}

/// 校验 direct buffer 地址/容量并换算成 f32 指针 + 样本数（纯函数，便于宿主单测）。
fn validate_direct_pcm(ptr: *const u8, cap: usize) -> Result<(*const f32, usize), String> {
    if ptr.is_null() {
        return Err("direct buffer 地址为空".into());
    }
    if !cap.is_multiple_of(std::mem::size_of::<f32>()) {
        return Err(format!("direct buffer 字节数 {cap} 不是 4 的倍数"));
    }
    if !(ptr as usize).is_multiple_of(std::mem::align_of::<f32>()) {
        return Err("direct buffer 未按 f32 对齐".into());
    }
    Ok((ptr as *const f32, cap / std::mem::size_of::<f32>()))
}

/// 将 Java direct ByteBuffer（或其 slice/duplicate 视图）映射为 f32 指针 + 样本数。
/// 零拷贝；调用方必须保证 buffer 在本次 JNI 调用期间保持存活且为 nativeOrder。
fn direct_pcm_parts(env: &JNIEnv, buf: &JByteBuffer) -> Result<(*const f32, usize), String> {
    let ptr = env
        .get_direct_buffer_address(buf)
        .map_err(|e| format!("direct buffer: {e}"))?;
    let cap = env
        .get_direct_buffer_capacity(buf)
        .map_err(|e| format!("direct buffer capacity: {e}"))?;
    validate_direct_pcm(ptr, cap)
}

fn segments_json(segs: &[(f32, f32, String)]) -> String {
    let mut out = String::from("[");
    for (i, (s0, s1, t)) in segs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"s\":{:.2},\"e\":{:.2},\"t\":\"{}\"}}",
            s0,
            s1,
            json_escape(t)
        ));
    }
    out.push(']');
    out
}

fn feed_pcm(env: &mut JNIEnv, session: &mut Session, pcm: &[f32]) -> jstring {
    let _pin = self_pin_guard();
    match session.sess.feed(pcm) {
        Ok(text) => {
            clear_err();
            jstr(env, text)
        }
        Err(e) => {
            log_err(&format!("feed failed: {e}"));
            note_err(&e);
            jstr(env, String::new())
        }
    }
}

fn run_build_track_cb<'local>(
    env: &mut JNIEnv<'local>,
    session: &mut Session,
    pcm: &[f32],
    max_chars: jint,
    cb: JObject<'local>,
) -> jstring {
    let n = if max_chars <= 0 {
        18
    } else {
        max_chars as usize
    };
    let _pin = self_pin_guard();
    let cb_ref = env.new_global_ref(&cb).ok();
    let res = session.sess.build_track_cb(pcm, n, |done, total| {
        if let Some(g) = &cb_ref {
            let keep = env
                .call_method(
                    g.as_obj(),
                    "onProgress",
                    "(II)Z",
                    &[JValue::Int(done as jint), JValue::Int(total as jint)],
                )
                .ok()
                .and_then(|v| v.z().ok())
                .unwrap_or(true);
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
                return true;
            }
            keep
        } else {
            true
        }
    });
    match res {
        Ok(segs) => {
            clear_err();
            jstr(env, segments_json(&segs))
        }
        Err(e) => {
            if e.downcast_ref::<xasr_core::stream::TrackCanceled>()
                .is_some()
            {
                // 取消不是故障：码要给调用方，但日志不记 error。
                LAST_ERR.store(xasr_core::error::CODE_CANCELED, Ordering::Relaxed);
                return jstr(env, "[]".into());
            }
            log_err(&format!("buildTrackCb failed: {e}"));
            note_err(&e);
            jstr(env, "[]".into())
        }
    }
}

fn run_build_track(
    env: &mut JNIEnv,
    session: &mut Session,
    pcm: &[f32],
    max_chars: jint,
) -> jstring {
    let n = if max_chars <= 0 {
        18
    } else {
        max_chars as usize
    };
    let _pin = self_pin_guard();
    match session.sess.build_track(pcm, n) {
        Ok(segs) => {
            clear_err();
            jstr(env, segments_json(&segs))
        }
        Err(e) => {
            log_err(&format!("buildTrack failed: {e}"));
            note_err(&e);
            jstr(env, "[]".into())
        }
    }
}

/// 识别期间把调用线程钉到大核（fbank / decoder / joiner 都跑在调用线程上）。
/// 未启用、无可钉对象或系统不支持时返回 None（不报错，识别照常进行）。
fn self_pin_guard() -> Option<device::AffinityGuard> {
    if !PIN_ENABLED.load(Ordering::Relaxed) {
        return None;
    }
    let cpus = SELF_PIN.get()?.as_ref()?;
    device::pin_current_to(cpus).ok()
}

struct Session {
    sess: StreamSession,
    /// 旧 `feed(float[])` 接口的复用缓冲，避免每 130ms 分片都分配一次 Vec。
    feed_buf: Vec<f32>,
}

/// 初始化 ORT 环境（幂等）。
/// `lib` 可以是绝对路径，也可以是 "libonnxruntime.so" 这样的库名 ——
/// 后者走 dlopen 的 soname 解析，兼容 APK 的 extractNativeLibs=false。
fn ensure_env(lib: &str) -> Result<&'static ort::environment::Environment, String> {
    if let Some(e) = ORT_ENV.get() {
        return Ok(e);
    }
    let mut err: Option<String> = None;
    ORT_INIT.call_once(|| match ort::init_from(lib).map(|b| b.build()) {
        Ok(Ok(e)) => {
            let _ = ORT_ENV.set(e);
        }
        Ok(Err(e)) => err = Some(format!("{e}")),
        Err(e) => err = Some(format!("{e}")),
    });
    if let Some(e) = err {
        return Err(e);
    }
    ORT_ENV.get().ok_or_else(|| "ORT env missing".to_string())
}

fn jstr(env: &mut JNIEnv, s: String) -> jstring {
    match env.new_string(s) {
        Ok(v) => v.into_raw(),
        Err(_) => std::ptr::null_mut(),
    }
}

/// 初始化 ORT（进程内只做一次）。
pub(crate) extern "system" fn imp_init_ort(
    mut env: JNIEnv,
    _class: JClass,
    lib_path: JString,
) -> jstring {
    let path: String = match env.get_string(&lib_path) {
        Ok(v) => v.into(),
        Err(e) => {
            LAST_ERR.store(xasr_core::error::CODE_OTHER, Ordering::Relaxed);
            return jstr(&mut env, format!("ERR get_string: {e}"));
        }
    };
    match ensure_env(&path) {
        Ok(_) => {
            clear_err();
            jstr(&mut env, "ok".into())
        }
        Err(e) => {
            // ORT 动态库加载/环境构建失败，属运行时资源问题。
            LAST_ERR.store(xasr_core::error::CODE_RUNTIME, Ordering::Relaxed);
            jstr(&mut env, format!("ERR {e}"))
        }
    }
}

pub(crate) extern "system" fn imp_create(
    mut env: JNIEnv,
    _class: JClass,
    model_dir: JString,
    ort_lib: JString,
    threads: jint,
    batch: jint,
    spin: jboolean,
) -> jlong {
    let dir: String = match env.get_string(&model_dir) {
        Ok(v) => v.into(),
        Err(_) => {
            LAST_ERR.store(xasr_core::error::CODE_OTHER, Ordering::Relaxed);
            return 0;
        }
    };
    let lib: String = match env.get_string(&ort_lib) {
        Ok(v) => v.into(),
        Err(_) => {
            LAST_ERR.store(xasr_core::error::CODE_OTHER, Ordering::Relaxed);
            return 0;
        }
    };

    let env_ref = match ensure_env(&lib) {
        Ok(e) => e,
        Err(e) => {
            log_err(&format!("ORT init failed: {e}"));
            LAST_ERR.store(xasr_core::error::CODE_RUNTIME, Ordering::Relaxed);
            return 0;
        }
    };

    let dir_path = std::path::Path::new(&dir);
    // threads <= 0 表示自适应：按在线核数/2（3..=6），低端 8 核机落 4。
    let n = if threads <= 0 {
        xasr_core::device::auto_threads()
    } else {
        threads as usize
    };
    let join_batch = batch.clamp(1, 32) as usize;
    let spin_on = spin != 0;

    // 大核亲和：Encoder 档在建 encoder 会话前钉住调用线程，ORT 工作线程继承亲和。
    // App 的 cpuset 通常只有 cpu0-7（M600 Pro 上大核只剩 6、7），此时落 Self 档。
    let pin_plan = if PIN_ENABLED.load(Ordering::Relaxed) {
        let topo = device::topology();
        let plan = device::pin_plan(&device::PinSpec::Auto, n, &topo);
        log_info(&format!(
            "cpu {topo} threads={n} pin={plan:?} cpuset_ok={}",
            device::current_affinity().is_ok()
        ));
        plan
    } else {
        PinPlan::None
    };
    let _enc_pin = match &pin_plan {
        PinPlan::Encoder(cpus) => match device::pin_current_to(cpus) {
            Ok(g) => Some(g),
            Err(e) => {
                log_err(&format!("pin encoder threads to {cpus:?} failed: {e}"));
                None
            }
        },
        _ => None,
    };
    let create_t0 = Instant::now();
    let result = (|| -> anyhow::Result<(Session, f64, f64, f64)> {
        let enc = model_file(dir_path, "encoder", &["int8"])?;
        let dec = model_file(dir_path, "decoder", &[])?;
        let join = model_file(dir_path, "joiner", &["int8"])?;
        let tokens = dir_path.join("tokens.txt");
        let t = Instant::now();
        let enc_s = open_session_tuned(env_ref, enc.to_str().unwrap(), n, EpKind::Cpu, spin_on)?;
        let enc_ms = t.elapsed().as_secs_f64() * 1000.0;
        let t = Instant::now();
        let dec_s = open_session_tuned(env_ref, dec.to_str().unwrap(), 1, EpKind::Cpu, spin_on)?;
        let dec_ms = t.elapsed().as_secs_f64() * 1000.0;
        // joiner 会话线程：保持 1。真机实测（M600 Pro，2026-11-24，见 ROADMAP 决策记录）：
        // joiner 多线程只在离线 decode 口径（先编后解）有益（jt4 −44%），而 App 走 track
        // 交错管线，jt4 整体 +10%（两池交替争核）、jt2 中性。待 App 内 L3 验证后再考虑 jt2。
        let t = Instant::now();
        let join_s = open_session_tuned(env_ref, join.to_str().unwrap(), 1, EpKind::Cpu, spin_on)?;
        let join_ms = t.elapsed().as_secs_f64() * 1000.0;
        let encoder = StreamingEncoder::new(enc_s)?;
        let transducer = Transducer::new(dec_s, join_s, tokens.to_str().unwrap())?;
        let mut stream = StreamSession::new(encoder, transducer)?;
        stream.set_joiner_batch(join_batch);
        Ok((
            Session {
                sess: stream,
                feed_buf: Vec::new(),
            },
            enc_ms,
            dec_ms,
            join_ms,
        ))
    })();
    // encoder 会话已建好，工作线程亲和已继承；恢复调用线程原亲和。
    drop(_enc_pin);
    let _ = SELF_PIN.set(pin_plan.cpus().map(|c| c.to_vec()));

    match result {
        Ok((s, enc_ms, dec_ms, join_ms)) => {
            log_info(&format!(
                "create ok threads={n} batch={join_batch} spin={spin_on} enc={enc_ms:.0}ms dec={dec_ms:.0}ms join={join_ms:.0}ms total={:.0}ms",
                create_t0.elapsed().as_secs_f64() * 1000.0
            ));
            clear_err();
            Box::into_raw(Box::new(s)) as jlong
        }
        Err(e) => {
            log_err(&format!("create failed: {e}"));
            note_err(&e);
            0
        }
    }
}

pub(crate) extern "system" fn imp_feed(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    pcm: JFloatArray,
) -> jstring {
    if handle == 0 {
        return jstr(&mut env, String::new());
    }
    let session = unsafe { &mut *(handle as *mut Session) };

    let len = match env.get_array_length(&pcm) {
        Ok(n) => n as usize,
        Err(_) => return jstr(&mut env, String::new()),
    };
    session.feed_buf.resize(len, 0.0);
    if env
        .get_float_array_region(&pcm, 0, &mut session.feed_buf)
        .is_err()
    {
        return jstr(&mut env, String::new());
    }

    let _pin = self_pin_guard();
    match session.sess.feed(&session.feed_buf) {
        Ok(text) => {
            clear_err();
            jstr(&mut env, text)
        }
        Err(e) => {
            log_err(&format!("feed failed: {e}"));
            note_err(&e);
            jstr(&mut env, String::new())
        }
    }
}

/// `feed` 的 direct-buffer 零拷贝版：从 Java direct ByteBuffer/FloatBuffer 直接读取 f32。
pub(crate) extern "system" fn imp_feed_buffer(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    pcm_buf: JByteBuffer,
) -> jstring {
    if handle == 0 {
        return jstr(&mut env, String::new());
    }
    let (ptr, n) = match direct_pcm_parts(&env, &pcm_buf) {
        Ok(v) => v,
        Err(e) => {
            log_err(&format!("feedBuffer: {e}"));
            LAST_ERR.store(xasr_core::error::CODE_AUDIO, Ordering::Relaxed);
            return jstr(&mut env, String::new());
        }
    };
    // SAFETY: direct buffer 由调用参数保持存活，容量已校验为 4 字节对齐。
    let pcm = unsafe { std::slice::from_raw_parts(ptr, n) };
    let session = unsafe { &mut *(handle as *mut Session) };
    feed_pcm(&mut env, session, pcm)
}

/// 开关大核亲和（默认关）。须在 create 之前调用；返回之前的值。
pub(crate) extern "system" fn imp_set_pin_affinity(
    _env: JNIEnv,
    _class: JClass,
    on: jboolean,
) -> jboolean {
    PIN_ENABLED.swap(on != 0, Ordering::Relaxed) as jboolean
}

pub(crate) extern "system" fn imp_finish(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
) -> jstring {
    if handle == 0 {
        return jstr(&mut env, String::new());
    }
    let session = unsafe { &mut *(handle as *mut Session) };
    let _pin = self_pin_guard();
    match session.sess.finish() {
        Ok(text) => {
            clear_err();
            jstr(&mut env, text)
        }
        Err(e) => {
            log_err(&format!("finish failed: {e}"));
            note_err(&e);
            jstr(&mut env, String::new())
        }
    }
}

/// 同上，但每推进约 2 秒音频调用一次 `cb.onProgress(done, total)`（前台进度条用）。
/// 回调返回 false 表示取消，立即停止识别。
pub(crate) extern "system" fn imp_build_track_cb<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass,
    handle: jlong,
    pcm: JFloatArray,
    max_chars: jint,
    cb: JObject<'local>,
) -> jstring {
    if handle == 0 {
        return jstr(&mut env, "[]".into());
    }
    let len = match env.get_array_length(&pcm) {
        Ok(n) => n as usize,
        Err(_) => return jstr(&mut env, "[]".into()),
    };
    let mut buf = vec![0.0f32; len];
    if env.get_float_array_region(&pcm, 0, &mut buf).is_err() {
        return jstr(&mut env, "[]".into());
    }
    let session = unsafe { &mut *(handle as *mut Session) };
    run_build_track_cb(&mut env, session, &buf, max_chars, cb)
}

/// `buildTrackCb` 的 direct-buffer 零拷贝版（整段 PCM 不再拷进 Rust 堆）。
pub(crate) extern "system" fn imp_build_track_cb_buffer<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass,
    handle: jlong,
    pcm_buf: JByteBuffer,
    max_chars: jint,
    cb: JObject<'local>,
) -> jstring {
    if handle == 0 {
        return jstr(&mut env, "[]".into());
    }
    let (ptr, n) = match direct_pcm_parts(&env, &pcm_buf) {
        Ok(v) => v,
        Err(e) => {
            log_err(&format!("buildTrackCbBuffer: {e}"));
            LAST_ERR.store(xasr_core::error::CODE_AUDIO, Ordering::Relaxed);
            return jstr(&mut env, "[]".into());
        }
    };
    // SAFETY: direct buffer 由调用参数保持存活，容量已校验。
    let pcm = unsafe { std::slice::from_raw_parts(ptr, n) };
    let session = unsafe { &mut *(handle as *mut Session) };
    run_build_track_cb(&mut env, session, pcm, max_chars, cb)
}

/// 整段批量生成字幕轨（离线用，对应 GIme 的 TrackBuilder）。
/// 返回 JSON: [{"s":秒,"e":秒,"t":文本}, ...]
pub(crate) extern "system" fn imp_build_track(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    pcm: JFloatArray,
    max_chars: jint,
) -> jstring {
    if handle == 0 {
        return jstr(&mut env, "[]".into());
    }
    let len = match env.get_array_length(&pcm) {
        Ok(n) => n as usize,
        Err(_) => return jstr(&mut env, "[]".into()),
    };
    let mut buf = vec![0.0f32; len];
    if env.get_float_array_region(&pcm, 0, &mut buf).is_err() {
        return jstr(&mut env, "[]".into());
    }
    let session = unsafe { &mut *(handle as *mut Session) };
    run_build_track(&mut env, session, &buf, max_chars)
}

/// `buildTrack` 的 direct-buffer 零拷贝版。
pub(crate) extern "system" fn imp_build_track_buffer(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    pcm_buf: JByteBuffer,
    max_chars: jint,
) -> jstring {
    if handle == 0 {
        return jstr(&mut env, "[]".into());
    }
    let (ptr, n) = match direct_pcm_parts(&env, &pcm_buf) {
        Ok(v) => v,
        Err(e) => {
            log_err(&format!("buildTrackBuffer: {e}"));
            LAST_ERR.store(xasr_core::error::CODE_AUDIO, Ordering::Relaxed);
            return jstr(&mut env, "[]".into());
        }
    };
    // SAFETY: direct buffer 由调用参数保持存活，容量已校验。
    let pcm = unsafe { std::slice::from_raw_parts(ptr, n) };
    let session = unsafe { &mut *(handle as *mut Session) };
    run_build_track(&mut env, session, pcm, max_chars)
}

fn json_escape(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push(' '),
            c => o.push(c),
        }
    }
    o
}

/// 字幕换行：只推进当前句起点，保留 encoder/decoder 状态。
pub(crate) extern "system" fn imp_cut(_env: JNIEnv, _class: JClass, handle: jlong) {
    if handle == 0 {
        return;
    }
    let session = unsafe { &mut *(handle as *mut Session) };
    session.sess.mark_utterance();
}

pub(crate) extern "system" fn imp_reset(_env: JNIEnv, _class: JClass, handle: jlong) {
    if handle == 0 {
        return;
    }
    let session = unsafe { &mut *(handle as *mut Session) };
    match session.sess.reset() {
        Ok(_) => clear_err(),
        Err(e) => {
            log_err(&format!("reset failed: {e}"));
            note_err(&e);
        }
    }
}

pub(crate) extern "system" fn imp_destroy(_env: JNIEnv, _class: JClass, handle: jlong) {
    if handle == 0 {
        return;
    }
    unsafe {
        drop(Box::from_raw(handle as *mut Session));
    }
}

/// 最近一次调用的错误码（0 = 成功）。与返回值配套使用：
/// 返回空串/0/[] 时先读这个，再决定是提示换文件、重试还是静默。
pub(crate) extern "system" fn imp_last_error_code(_env: JNIEnv, _class: JClass) -> jint {
    LAST_ERR.load(Ordering::Relaxed)
}

fn log_err(msg: &str) {
    log_write(6, msg);
}

fn log_info(msg: &str) {
    log_write(4, msg);
}

fn log_write(prio: i32, msg: &str) {
    let _ = (prio, msg);
    #[cfg(target_os = "android")]
    {
        use std::ffi::CString;
        if let Ok(c) = CString::new(msg) {
            extern "C" {
                fn __android_log_write(prio: i32, tag: *const u8, text: *const u8) -> i32;
            }
            static TAG: &[u8] = b"XASR_JNI\0";
            unsafe {
                __android_log_write(prio, TAG.as_ptr(), c.as_ptr().cast());
            }
        }
    }
}

// 由 build.rs 生成：Java_<XASR_JNI_PACKAGE>_<XASR_JNI_CLASS>_*，内部转调 imp_*
include!(concat!(env!("OUT_DIR"), "/jni_exports.rs"));

#[cfg(test)]
mod error_code_tests {
    use super::*;

    #[test]
    fn note_and_clear_roundtrip() {
        clear_err();
        assert_eq!(LAST_ERR.load(Ordering::Relaxed), xasr_core::error::CODE_OK);

        let e = xasr_core::error::model("模型缺失");
        assert_eq!(note_err(&e), xasr_core::error::CODE_MODEL);
        assert_eq!(
            LAST_ERR.load(Ordering::Relaxed),
            xasr_core::error::CODE_MODEL
        );

        let c = anyhow::Error::new(xasr_core::stream::TrackCanceled);
        assert_eq!(note_err(&c), xasr_core::error::CODE_CANCELED);

        clear_err();
        assert_eq!(LAST_ERR.load(Ordering::Relaxed), xasr_core::error::CODE_OK);
    }

    #[test]
    fn validate_direct_pcm_cases() {
        let samples = [0.0f32; 4];
        let ptr = samples.as_ptr() as *const u8;
        let (p, n) = validate_direct_pcm(ptr, samples.len() * 4).unwrap();
        assert_eq!(p, samples.as_ptr());
        assert_eq!(n, samples.len());

        assert!(validate_direct_pcm(std::ptr::null(), 16).is_err());
        assert!(validate_direct_pcm(ptr, 15).is_err());
        // 偏移 1 字节破坏 f32 对齐。
        assert!(validate_direct_pcm(unsafe { ptr.add(1) }, 16).is_err());
    }
}

package com.fan.shuatiku;

import android.content.Context;
import java.nio.ByteBuffer;

/**
 * X-ASR 端侧推理框架（Rust）的 JNI 桥，对应 crates/xasr-jni。
 *
 * <p><b>包名/类名可改</b>：原生符号在编译 .so 时按环境变量 {@code XASR_JNI_PACKAGE} /
 * {@code XASR_JNI_CLASS} 生成（默认即 {@code com.fan.shuatiku.XasrNative}）。
 * 换包名时：改本文件首行 {@code package} 与类名，再设同名变量重编 .so 即可。
 *
 * <p><b>句柄与线程模型（与 Rust 侧一致，请务必遵守）</b>
 * <ul>
 *   <li>{@code long handle} 是 Rust {@code Box::into_raw} 出来的裸指针，每个原生方法都直接
 *       {@code &mut *handle} 取独占引用，<b>没有任何锁保护</b>。</li>
 *   <li>因此<b>同一个 handle 不是线程安全的</b>：{@link #feed}、{@link #feedBuffer}、
 *       {@link #finish}、{@link #buildTrack}、{@link #buildTrackBuffer}、
 *       {@link #buildTrackCb}、{@link #buildTrackCbBuffer}、{@link #cut}、
 *       {@link #reset}、{@link #destroy} 之间必须串行——同一时刻只允许一个线程调用其中一个。</li>
 *   <li>典型用法是一条识别线程串行跑 {@code feed}/{@code buildTrackCb}，UI 线程只读回调进度；
 *       <b>不要</b>在识别进行中从别的线程调 {@link #destroy}（原生侧仍在用该指针，会 use-after-free）。</li>
 *   <li>取消请走 {@link ProgressCb#onProgress} 返回 {@code false}（原生侧抛
 *       {@code TrackCanceled} 后安全收尾并返回 {@code "[]"}），而不是 destroy。</li>
 *   <li>{@link #destroy} 只能在该 handle 的所有调用都返回之后调用，且每个 handle 只能销毁一次；
 *       销毁后再用同一个 handle 调任何方法都是未定义行为（原生侧不做存活校验）。</li>
 *   <li>多个 handle 之间互不影响（各自的 encoder/decoder 会话与状态独立），可以一 handle 一线程并行，
 *       但每个 handle 仍遵守上面的串行约束。</li>
 * </ul>
 *
 * <p>所有方法都是同步阻塞的，调用方必须放到后台线程（录音采集线程除外，feed 很快）。
 * 句柄语义：{@link #create} 返回非 0 即成功，必须配对 {@link #destroy}。
 * 同一个句柄可以连续跑多段音频，{@link #buildTrack} 每次开头自动 reset。
 *
 * <p>不想手工配对 destroy 时，可用 {@link Session}（{@link AutoCloseable}）配合
 * try-with-resources；静态 API 保持不变。
 */
public final class XasrNative {

    private static volatile boolean sLoaded = false;
    /** 最近一次加载失败原因，仅供诊断；不参与「是否已加载」的判定，失败后仍允许重试。 */
    private static volatile String sLoadError = null;

    private XasrNative() { }

    /**
     * 加载 libxasr_jni.so 与 ORT。成功返回 null，失败返回原因。
     *
     * <p><b>可重试</b>：只有成功时才置 {@code sLoaded = true}；失败只记录原因并返回，
     * 后续调用会重新尝试（适用于「先启动、后补 .so / 修权限 / 换 nativeLibraryDir」的场景）。
     * 注意 ORT 环境在原生侧是进程级 {@code Once}，若 .so 已加载但 ORT 初始化失败，
     * 进程内重试仍会失败——这种情况需要重启进程。
     */
    public static synchronized String ensureLoaded(Context ctx) {
        if (sLoaded) return null;
        try {
            System.loadLibrary("xasr_jni");
        } catch (Throwable t) {
            sLoadError = "加载 libxasr_jni 失败: " + t;
            return sLoadError;
        }
        try {
            String r = initOrt(ortLibPath(ctx));
            if (r == null || !"ok".equals(r)) {
                sLoadError = "ORT 初始化失败: " + r;
                return sLoadError;
            }
        } catch (Throwable t) {
            sLoadError = "ORT 初始化异常: " + t;
            return sLoadError;
        }
        sLoaded = true;
        sLoadError = null;
        return null;
    }

    public static boolean available() {
        return sLoaded;
    }

    /** 最近一次 {@link #ensureLoaded} 的失败原因；成功或从未加载过时为 null。 */
    public static String lastLoadError() {
        return sLoadError;
    }

    /**
     * ORT 的绝对路径。extractNativeLibs=false 时 nativeLibraryDir 可能是空目录，
     * 这种情况退回库名，交给动态加载器从 APK 里解析。
     */
    public static String ortLibPath(Context ctx) {
        String abs = ctx.getApplicationInfo().nativeLibraryDir + "/libonnxruntime.so";
        return new java.io.File(abs).isFile() ? abs : "libonnxruntime.so";
    }

    /**
     * 建会话。返回 0 表示失败（原因见 logcat tag {@code xasr-jni}），失败时不要调 destroy。
     *
     * <p>返回的 handle <b>非线程安全</b>：任意两个使用同一 handle 的调用不可并发，
     * 具体边界见类注释。可以在任意线程创建，但后续调用要自己保证串行。
     *
     * @param modelDir 含 encoder.onnx / decoder.onnx / joiner.onnx / tokens.txt 的目录
     * @param ortLib   {@link #ortLibPath}
     * @param threads  &lt;=0 表示自适应（在线核数/2，夹在 3..6）
     * @param batch    joiner 批大小，建议 8
     * @param spin     自旋等待，端侧建议 true
     */
    public static native long create(String modelDir, String ortLib, int threads, int batch, boolean spin);

    /** 流式喂 PCM（16kHz 单声道 float[-1,1]），返回当前整句文本。同一 handle 需串行调用。 */
    public static native String feed(long handle, float[] pcm);

    /**
     * {@link #feed} 的 direct-buffer 零拷贝版，避免把 PCM 拷进 Java 堆/原生堆。
     *
     * <p>{@code pcm} 必须是 direct {@link ByteBuffer}（或它的 slice/duplicate），按 native order
     * 存放 float32 PCM，字节容量为 4 的倍数。JNI 只读 direct buffer 的地址与容量，忽略 Java
     * position/limit；传子区间请先 {@code slice()}。调用期间 buffer 必须保持可达且不被修改。
     */
    public static native String feedBuffer(long handle, ByteBuffer pcm);

    /** 收尾，吐出最后一句。同一 handle 需串行调用。 */
    public static native String finish(long handle);

    /** 整段生成字幕轨，返回 JSON: [{"s":秒,"e":秒,"t":文本}, ...] */
    public static native String buildTrack(long handle, float[] pcm, int maxChars);

    /** {@link #buildTrack} 的 direct-buffer 零拷贝版，调用约束见 {@link #feedBuffer}。 */
    public static native String buildTrackBuffer(long handle, ByteBuffer pcm, int maxChars);

    /** 进度回调：每推进约 2 秒音频调一次；返回 false 立即中止识别（取消用）。 */
    public interface ProgressCb {
        boolean onProgress(int done, int total);
    }

    /**
     * 同 buildTrack，但按实际解码进度回调，用于前台进度条。
     *
     * <p><b>回调约定</b>
     * <ul>
     *   <li>回调在<b>调用 buildTrackCb 的那个线程</b>上同步执行（JNI 调用栈内），不是单独线程；
     *       实现里不要做重活，也不要阻塞（否则只影响识别进度，不会破坏状态）。</li>
     *   <li><b>禁止在回调里再调用本类的任何 handle 方法</b>（feed / finish / cut / reset /
     *       destroy / 再一次 buildTrackCb 都不行）：此时原生侧正持有该 handle 的 {@code &mut}，
     *       重入会构造第二个可变引用，属未定义行为。</li>
     *   <li>取消：返回 {@code false}，原生侧会在下一个检查点停止，返回 {@code "[]"}，
     *       handle 仍可继续使用（状态已复位）。抛异常会被原生侧吞掉并当作「继续」。</li>
     * </ul>
     */
    public static native String buildTrackCb(long handle, float[] pcm, int maxChars, ProgressCb cb);

    /** {@link #buildTrackCb} 的 direct-buffer 零拷贝版，调用约束见 {@link #feedBuffer}。 */
    public static native String buildTrackCbBuffer(long handle, ByteBuffer pcm, int maxChars, ProgressCb cb);

    /** 字幕换行：推进当前句起点，保留 encoder/decoder 状态。 */
    public static native void cut(long handle);

    /** 开关大核亲和（默认关；在 create 之前调用才生效）。返回上一状态。 */
    public static native boolean setPinAffinity(boolean on);

    public static native void reset(long handle);

    /**
     * 释放会话。必须在该 handle 的所有调用返回后调用，且只调用一次；
     * 销毁后再用该 handle 是未定义行为。{@code handle == 0} 时空操作。
     */
    public static native void destroy(long handle);

    private static native String initOrt(String ortLibPath);

    /**
     * 轻量 RAII 封装：{@code try (XasrNative.Session s = XasrNative.Session.create(...)) { ... }}
     * 保证 {@link #destroy} 一定被调用，避免漏销毁导致常驻内存泄漏。
     *
     * <p>同样继承「单 handle 串行」约束：一个 Session 不要跨线程并发使用；
     * {@link #close()} 需在所有识别调用返回后执行（try-with-resources 的语义天然满足）。
     */
    public static final class Session implements AutoCloseable {
        private long handle;

        private Session(long handle) {
            this.handle = handle;
        }

        /** 建会话；加载或创建失败抛 {@link IllegalStateException}（消息含原因）。 */
        public static Session create(Context ctx, String modelDir, int threads, int batch, boolean spin) {
            String err = ensureLoaded(ctx);
            if (err != null) throw new IllegalStateException(err);
            long h = XasrNative.create(modelDir, ortLibPath(ctx), threads, batch, spin);
            if (h == 0) throw new IllegalStateException("create 失败，详见 logcat tag xasr-jni");
            return new Session(h);
        }

        /** 原生句柄（传给静态 API 用），已关闭时为 0。 */
        public synchronized long handle() {
            return handle;
        }

        public String feed(float[] pcm) {
            return XasrNative.feed(open(), pcm);
        }

        public String feed(ByteBuffer pcm) {
            return XasrNative.feedBuffer(open(), pcm);
        }

        public String finish() {
            return XasrNative.finish(open());
        }

        public String buildTrack(float[] pcm, int maxChars) {
            return XasrNative.buildTrack(open(), pcm, maxChars);
        }

        public String buildTrack(ByteBuffer pcm, int maxChars) {
            return XasrNative.buildTrackBuffer(open(), pcm, maxChars);
        }

        public String buildTrackCb(float[] pcm, int maxChars, ProgressCb cb) {
            return XasrNative.buildTrackCb(open(), pcm, maxChars, cb);
        }

        public String buildTrackCb(ByteBuffer pcm, int maxChars, ProgressCb cb) {
            return XasrNative.buildTrackCbBuffer(open(), pcm, maxChars, cb);
        }

        public void cut() {
            XasrNative.cut(open());
        }

        public void reset() {
            XasrNative.reset(open());
        }

        private synchronized long open() {
            if (handle == 0) throw new IllegalStateException("session 已关闭");
            return handle;
        }

        @Override
        public synchronized void close() {
            if (handle != 0) {
                XasrNative.destroy(handle);
                handle = 0;
            }
        }
    }
}

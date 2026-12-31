//! 生成 JNI 导出符号：包名/类名来自构建环境，源码里不再硬绑某个 App。
//!
//! 环境变量（都可选，缺省沿用历史上 GIme 的契约）：
//! - `XASR_JNI_PACKAGE`  Java 包名，默认 `com.fan.shuatiku`
//! - `XASR_JNI_CLASS`    Java 类名，默认 `XasrNative`
//!
//! 例：
//!   $env:XASR_JNI_PACKAGE = "com.example.asr"; $env:XASR_JNI_CLASS = "NativeAsr"
//!   cargo build -p xasr-jni --release --target aarch64-linux-android
//!
//! 生成物是 `$OUT_DIR/jni_exports.rs`，由 lib.rs `include!` 进来，每个符号只是
//! 一层转发壳，真正的实现在 lib.rs 的 `imp_*`。改包名不需要再改源码。

use std::env;
use std::fs;
use std::path::PathBuf;

/// JNI 符号转义：`.` → `_`，`_` → `_1`，`$` → `_00024`，其余非 ASCII 报错。
fn mangle(part: &str, what: &str) -> String {
    let mut out = String::with_capacity(part.len() + 8);
    for ch in part.chars() {
        match ch {
            'a'..='z' | 'A'..='Z' | '0'..='9' => out.push(ch),
            '.' => out.push('_'),
            '_' => out.push_str("_1"),
            '$' => out.push_str("_00024"),
            _ => panic!(
                "{what} 含 JNI 无法安全转义的字符 {ch:?}：只支持 ASCII 标识符（字母/数字/_/$/点）"
            ),
        }
    }
    out
}

fn check_ident(s: &str, what: &str) {
    if s.is_empty() {
        panic!("{what} 不能为空");
    }
    let first = s.chars().next().unwrap();
    if !(first.is_ascii_alphabetic() || first == '_' || first == '$') {
        panic!("{what} 必须以字母、_ 或 $ 开头：{s:?}");
    }
    if !s
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
    {
        panic!("{what} 只能包含 ASCII 字母/数字/_/$：{s:?}");
    }
}

fn check_package(pkg: &str) {
    for seg in pkg.split('.') {
        check_ident(seg, "XASR_JNI_PACKAGE 的段名");
    }
    if pkg.split('.').count() < 2 {
        panic!("XASR_JNI_PACKAGE 至少要有两段（如 com.example）：{pkg:?}");
    }
}

/// Java 方法名 → Rust 实现名（`buildTrackCb` → `build_track_cb`）。
fn to_snake(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 4);
    for (i, ch) in name.chars().enumerate() {
        if ch.is_ascii_uppercase() {
            if i > 0 {
                out.push('_');
            }
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push(ch);
        }
    }
    out
}

/// 一个导出：Java 方法名 + 参数 (名, 完整类型路径) + 返回类型
struct Export {
    name: &'static str,
    params: &'static [(&'static str, &'static str)],
    ret: &'static str,
}

const EXPORTS: &[Export] = &[
    Export {
        name: "initOrt",
        params: &[("lib_path", "objects::JString<'local>")],
        ret: "sys::jstring",
    },
    Export {
        name: "create",
        params: &[
            ("model_dir", "objects::JString<'local>"),
            ("ort_lib", "objects::JString<'local>"),
            ("threads", "sys::jint"),
            ("batch", "sys::jint"),
            ("spin", "sys::jboolean"),
        ],
        ret: "sys::jlong",
    },
    Export {
        name: "feed",
        params: &[
            ("handle", "sys::jlong"),
            ("pcm", "objects::JFloatArray<'local>"),
        ],
        ret: "sys::jstring",
    },
    Export {
        name: "feedBuffer",
        params: &[
            ("handle", "sys::jlong"),
            ("pcm_buf", "objects::JByteBuffer<'local>"),
        ],
        ret: "sys::jstring",
    },
    Export {
        name: "setPinAffinity",
        params: &[("on", "sys::jboolean")],
        ret: "sys::jboolean",
    },
    Export {
        name: "finish",
        params: &[("handle", "sys::jlong")],
        ret: "sys::jstring",
    },
    Export {
        name: "buildTrackCb",
        params: &[
            ("handle", "sys::jlong"),
            ("pcm", "objects::JFloatArray<'local>"),
            ("max_chars", "sys::jint"),
            ("cb", "objects::JObject<'local>"),
        ],
        ret: "sys::jstring",
    },
    Export {
        name: "buildTrackCbBuffer",
        params: &[
            ("handle", "sys::jlong"),
            ("pcm_buf", "objects::JByteBuffer<'local>"),
            ("max_chars", "sys::jint"),
            ("cb", "objects::JObject<'local>"),
        ],
        ret: "sys::jstring",
    },
    Export {
        name: "buildTrack",
        params: &[
            ("handle", "sys::jlong"),
            ("pcm", "objects::JFloatArray<'local>"),
            ("max_chars", "sys::jint"),
        ],
        ret: "sys::jstring",
    },
    Export {
        name: "buildTrackBuffer",
        params: &[
            ("handle", "sys::jlong"),
            ("pcm_buf", "objects::JByteBuffer<'local>"),
            ("max_chars", "sys::jint"),
        ],
        ret: "sys::jstring",
    },
    Export {
        name: "cut",
        params: &[("handle", "sys::jlong")],
        ret: "()",
    },
    Export {
        name: "reset",
        params: &[("handle", "sys::jlong")],
        ret: "()",
    },
    Export {
        name: "destroy",
        params: &[("handle", "sys::jlong")],
        ret: "()",
    },
    // 最近一次调用失败的错误码（0 = 上次成功）。只增不改，调用方按值 switch。
    Export {
        name: "lastErrorCode",
        params: &[],
        ret: "sys::jint",
    },
];

fn main() {
    println!("cargo:rerun-if-env-changed=XASR_JNI_PACKAGE");
    println!("cargo:rerun-if-env-changed=XASR_JNI_CLASS");
    println!("cargo:rerun-if-changed=build.rs");

    let pkg = env::var("XASR_JNI_PACKAGE").unwrap_or_else(|_| "com.fan.shuatiku".to_string());
    let class = env::var("XASR_JNI_CLASS").unwrap_or_else(|_| "XasrNative".to_string());
    check_package(&pkg);
    check_ident(&class, "XASR_JNI_CLASS");

    let prefix = format!("Java_{}_{}", mangle(&pkg, "XASR_JNI_PACKAGE"), class);
    let mut out = String::new();
    out.push_str(
        "// @generated by crates/xasr-jni/build.rs —— 改包名请设 XASR_JNI_PACKAGE/XASR_JNI_CLASS，不要手改本文件\n",
    );
    out.push_str(&format!(
        "// package = {pkg}, class = {class}, exports = {}\n\n",
        EXPORTS.len()
    ));

    for e in EXPORTS {
        let symbol = format!("{}_{}", prefix, e.name);
        let mut sig = String::new();
        if e.params.is_empty() {
            sig.push_str(
                "    _env: ::jni::JNIEnv<'local>,\n    _class: ::jni::objects::JClass<'local>,\n",
            );
        } else {
            sig.push_str(
                "    env: ::jni::JNIEnv<'local>,\n    class: ::jni::objects::JClass<'local>,\n",
            );
            for (pname, pty) in e.params {
                sig.push_str(&format!("    {pname}: ::jni::{pty},\n"));
            }
        }
        let call_args = if e.params.is_empty() {
            "_env, _class".to_string()
        } else {
            let names: Vec<String> = e.params.iter().map(|(p, _)| (*p).to_string()).collect();
            format!("env, class, {}", names.join(", "))
        };
        let ret_ty = if e.ret == "()" {
            String::new()
        } else {
            format!(" -> ::jni::{}", e.ret)
        };
        out.push_str(&format!(
            "#[no_mangle]\npub extern \"system\" fn {symbol}<'local>(\n{sig}){ret_ty} {{\n    crate::imp_{imp}({call_args})\n}}\n\n",
            imp = to_snake(e.name)
        ));
    }

    let dest = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR")).join("jni_exports.rs");
    fs::write(&dest, out).expect("写 jni_exports.rs");
}

//! 自定义算子域的最小集成测试。
//!
//! 用 110 B 的测试图验证 `xasr_op_domain()` 注册的算子能被 ORT 解析、加载、执行，
//! 并用「未注册域必须失败」做对照，确保测试本身有辨别力。
//!
//! 这一层 CI 原本覆盖不到：纯单测不加载 ORT，而融合模型 155 MB 不适合进仓库。
//! 测试图由 `tests/data/gen_dummy_graphs.py` 生成，改算子签名时重跑该脚本。
//!
//! 没有 ORT 动态库时（未设 `ORT_DYLIB_PATH`）测试自跳过并打印原因，
//! 这样 `cargo test --workspace` 在没装 ORT 的开发机上不会误红。

use ort::session::SessionInputValue;
use ort::value::TensorRef;
use std::sync::{Mutex, OnceLock};
use xasr_core::encoder::{open_session_ep, EpKind};

/// ORT 环境与 domain 注册表是进程级的：两个测试并行各自 build Environment /
/// 注册 `com.xasr` 时，偶发 `domain is already exist`。共享同一个 Environment，
/// 并用锁把会话创建/执行串行化，避免测试自身竞态。
static ENV: OnceLock<Option<ort::environment::Environment>> = OnceLock::new();
static ORT_TEST_LOCK: Mutex<()> = Mutex::new(());

fn ort_env() -> Option<&'static ort::environment::Environment> {
    ENV.get_or_init(|| {
        let p = std::env::var("ORT_DYLIB_PATH").ok()?;
        ort::init_from(&p).ok()?.build().ok()
    })
    .as_ref()
}

fn data(name: &str) -> String {
    format!("{}/tests/data/{}", env!("CARGO_MANIFEST_DIR"), name)
}

fn run_swoosh(
    env: &ort::environment::Environment,
    graph: &str,
    x: &[f32],
) -> anyhow::Result<Vec<f32>> {
    let mut session = open_session_ep(env, &data(graph), 1, EpKind::Cpu)?;
    let feeds: Vec<(std::borrow::Cow<'_, str>, SessionInputValue<'_>)> = vec![(
        "x".into(),
        TensorRef::from_array_view(([x.len() as i64], x))?.into(),
    )];
    let outs = session.run(feeds)?;
    let (shape, data) = outs[0].try_extract_tensor::<f32>()?;
    anyhow::ensure!(
        shape.iter().copied().collect::<Vec<_>>() == vec![x.len() as i64],
        "输出形状应为 [{n}]，实际 {shape:?}",
        n = x.len()
    );
    Ok(data.to_vec())
}

#[test]
fn registered_custom_op_loads_and_matches_scalar_reference() {
    let Some(env) = ort_env() else {
        eprintln!("skip: ORT_DYLIB_PATH 未设置（CI 若无 ORT 任务属预期）");
        return;
    };
    let _guard = ORT_TEST_LOCK.lock().unwrap();
    let x = [0.0f32, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 0.25, -0.125, 3.0];
    let got = run_swoosh(env, "swoosh_r.onnx", &x)
        .expect("引用 com.xasr::SwooshR 的图应能加载执行——失败通常意味着算子域没注册");

    // 与 Rust 侧标量/NEON 参考实现逐点比对：图里没带属性，两侧都走默认参数。
    let mut want = vec![0.0f32; x.len()];
    xasr_core::swoosh::swoosh_r(&x, &mut want, &xasr_core::swoosh::SwooshParams::default());
    for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            (a - b).abs() <= 1e-5,
            "第 {i} 点不一致：kernel={a} 参考={b}"
        );
    }
    assert!(got.iter().all(|v| v.is_finite()));
}

#[test]
fn unregistered_domain_must_fail() {
    let Some(env) = ort_env() else {
        eprintln!("skip: ORT_DYLIB_PATH 未设置");
        return;
    };
    let _guard = ORT_TEST_LOCK.lock().unwrap();
    // 对照组：同节点换到未注册域。若这条也成功，说明上面的「注册成功」
    // 只是因为 ORT 忽略了域，测试就没有辨别力。
    let r = run_swoosh(env, "unknown_domain.onnx", &[1.0f32; 4]);
    assert!(
        r.is_err(),
        "未注册域 com.other 的图不该加载成功，实际输出 {r:?}"
    );
}

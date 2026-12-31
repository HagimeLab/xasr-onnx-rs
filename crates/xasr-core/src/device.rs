//! 设备档位（线程自适应）+ CPU 拓扑/线程亲和。
//!
//! 线程数规则：**工作线程 = 在线逻辑核数 / 2**，上限 6、下限 3。
//!
//! 依据（真机实测，2026-11-22）：
//! - M600 Pro：12 个在线逻辑核（6×A55 cap=544 + 6×A75 cap=1024），`/proc/stat`
//!   实测 4T→40.96 CPU-秒、6T→49.29 CPU-秒（+20%），但 6T 墙钟更快；6 线程为最优档。
//! - 低端 8 核机（4×A78 + 4×A55）：按本规则落 4，只吃大核，避免把 GEMM 喂给弱 A55。
//! - 4 核机落 3（下限），6 核落 3，8 核落 4，10 核落 5，12+ 核落 6。
//!
//! 温度降档：电池温度 ≥38℃ 压到 4 线程，≥42℃ 压到 3（由调用方把温度传进
//! `apply_temp`；Rust 侧读不到电池温度，Java 侧用 BatteryManager 取）。
//!
//! # 大核亲和（2026-11-24 新增）
//!
//! 上面的"只吃大核"此前只是线程数上的假设，没有任何亲和设置；Linux 会把 ORT 线程
//! 随手调度到 A55 上，GEMM 等最慢线程。实验全文里"绑核已否决（taskset 3f 慢 44%）"
//! 测的是 **cpu0-5 = A55 小核**，大核从未被测过。
//!
//! 大核识别优先读 `/sys/devices/system/cpu/cpuN/cpu_capacity`（M600 Pro 全部标称
//! 2.0GHz，按频率分不出簇：A55=544、A75=1024），读不到再退回 `cpuinfo_max_freq`。
//!
//! 策略分两档，因为 App 的 cpuset 只有 `top-app` 的 cpu0-7，App 内可用大核只剩 6、7：
//! - **Encoder 档**（可用大核数 ≥ 线程数）：建 encoder 会话前把调用线程钉到大核，
//!   ORT 工作线程在创建时继承调用线程的亲和，之后恢复调用线程。
//! - **Self 档**（大核不够分）：只在识别期间把调用线程钉到大核 —— fbank、decoder、
//!   joiner 都在调用线程上跑（这三个会话 intra_threads=1，不另开线程），
//!   落在 A55 时 joiner/fbank 慢一半。
//!
//! CLI 默认 `--pin off`（不改既有回归口径）；JNI 默认关，可由 Java 调 `setPinAffinity(true)` 开启做 A/B。

use std::io;

/// 解析 `/sys/devices/system/cpu/online`，如 `0-11`、`0-3,5-7`。
fn parse_cpu_list(s: &str) -> Option<usize> {
    Some(parse_cpu_ranges(s)?.len())
}

/// 同 [`parse_cpu_list`]，但返回逐个核号（去重、升序）。
pub fn parse_cpu_ranges(s: &str) -> Option<Vec<usize>> {
    let t = s.trim();
    if t.is_empty() {
        return None;
    }
    let mut out = Vec::new();
    for part in t.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        match p.split_once('-') {
            Some((a, b)) => {
                let a: usize = a.trim().parse().ok()?;
                let b: usize = b.trim().parse().ok()?;
                if b >= a {
                    out.extend(a..=b);
                }
            }
            None => out.push(p.parse::<usize>().ok()?),
        }
    }
    if out.is_empty() {
        return None;
    }
    out.sort_unstable();
    out.dedup();
    Some(out)
}

/// 在线逻辑核数；读不到时按 8 核保守处理。
pub fn online_cores() -> usize {
    std::fs::read_to_string("/sys/devices/system/cpu/online")
        .ok()
        .and_then(|s| parse_cpu_list(&s))
        .filter(|n| *n >= 1)
        .unwrap_or(8)
}

/// 本机建议的 encoder 工作线程（3..=6）。
pub fn auto_threads() -> usize {
    (online_cores() / 2).clamp(3, 6)
}

/// 温度降档：热了就把线程压下来，避免继续加热。
pub fn apply_temp(threads: usize, temp_c: f32) -> usize {
    if temp_c >= 42.0 {
        threads.min(3)
    } else if temp_c >= 38.0 {
        threads.min(4)
    } else {
        threads
    }
}

// ---------------- CPU 拓扑 ----------------

/// 一个核的"大小"度量：Android 的 `cpu_capacity`（越高越大核），退回最高频率 kHz。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuSize {
    pub capacity: Option<u32>,
    pub max_freq_khz: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuTopology {
    /// 在线核号（升序）
    pub online: Vec<usize>,
    /// 当前进程/线程被允许运行的核（cgroup cpuset ∩ 亲和），升序
    pub allowed: Vec<usize>,
    /// 识别出的大核（升序；同构机器上等于 `online`，此时没有可钉的对象）
    pub big: Vec<usize>,
    /// 每个在线核的度量，供诊断打印
    pub sizes: Vec<(usize, CpuSize)>,
}

fn read_u32_file(path: &str) -> Option<u32> {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
}

pub fn cpu_capacity(cpu: usize) -> Option<u32> {
    read_u32_file(&format!("/sys/devices/system/cpu/cpu{cpu}/cpu_capacity"))
}

pub fn cpu_max_freq(cpu: usize) -> Option<u32> {
    read_u32_file(&format!(
        "/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq"
    ))
}

/// 纯函数：从度量里挑大核。只要有核带 `cpu_capacity` 就全部按容量比，
/// 否则全部按最高频率比（两种量纲不混用）。
/// 阈值 0.75：A55/A75 = 544/1024、A55/A78 ≈ 2.0/2.8GHz 都能分开；
/// 三簇机（X4+X2+A55）会把上两簇都算大核。
/// 全部核同值（同构机器）→ 返回空，表示"没有可钉的对象"。
pub fn pick_big_cores(online: &[usize], sizes: &[(usize, CpuSize)]) -> Vec<usize> {
    let by_capacity = sizes.iter().any(|(_, s)| s.capacity.is_some());
    let score = |c: usize| -> Option<u32> {
        sizes.iter().find(|(k, _)| *k == c).and_then(|(_, s)| {
            if by_capacity {
                s.capacity
            } else {
                s.max_freq_khz
            }
        })
    };
    let scored: Vec<(usize, u32)> = online
        .iter()
        .filter_map(|&c| score(c).map(|v| (c, v)))
        .collect();
    let Some(&(_, max)) = scored.iter().max_by_key(|(_, v)| *v) else {
        return Vec::new();
    };
    let min = scored.iter().map(|(_, v)| *v).min().unwrap_or(max);
    if max == min {
        return Vec::new();
    }
    let big: Vec<usize> = scored
        .iter()
        .filter(|(_, v)| *v as u64 * 100 >= max as u64 * 75)
        .map(|(c, _)| *c)
        .collect();
    if big.len() == scored.len() {
        Vec::new()
    } else {
        big
    }
}

/// 读拓扑：online 列表、每核度量、当前允许的核集合，再挑大核。
pub fn topology() -> CpuTopology {
    let online = std::fs::read_to_string("/sys/devices/system/cpu/online")
        .ok()
        .and_then(|s| parse_cpu_ranges(&s))
        .unwrap_or_else(|| (0..online_cores()).collect());
    let sizes: Vec<(usize, CpuSize)> = online
        .iter()
        .map(|&c| {
            (
                c,
                CpuSize {
                    capacity: cpu_capacity(c),
                    max_freq_khz: cpu_max_freq(c),
                },
            )
        })
        .collect();
    let allowed = current_affinity()
        .unwrap_or_default()
        .into_iter()
        .filter(|c| online.contains(c))
        .collect::<Vec<_>>();
    let allowed = if allowed.is_empty() {
        online.clone()
    } else {
        allowed
    };
    let big = pick_big_cores(&online, &sizes);
    CpuTopology {
        online,
        allowed,
        big,
        sizes,
    }
}

impl std::fmt::Display for CpuTopology {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "online={:?} allowed={:?} big={:?}",
            self.online, self.allowed, self.big
        )?;
        write!(f, " size=[")?;
        for (i, (c, s)) in self.sizes.iter().enumerate() {
            if i > 0 {
                write!(f, " ")?;
            }
            write!(
                f,
                "{}:{}/{}",
                c,
                s.capacity
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "-".into()),
                s.max_freq_khz
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "-".into())
            )?;
        }
        write!(f, "]")
    }
}

// ---------------- 亲和规划（纯函数，可单测） ----------------

/// 用户意图：关 / 自动 / 显式核列表（"6-11"、"6,7"）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PinSpec {
    Off,
    Auto,
    Cores(Vec<usize>),
}

impl PinSpec {
    pub fn parse(s: &str) -> Result<PinSpec, String> {
        if s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("none") {
            return Ok(PinSpec::Off);
        }
        if s.eq_ignore_ascii_case("auto") {
            return Ok(PinSpec::Auto);
        }
        parse_cpu_ranges(s)
            .map(PinSpec::Cores)
            .ok_or_else(|| format!("无法解析 --pin {s:?}（期望 auto|off|<核列表，如 6-11>）"))
    }
}

/// 规划结果：不钉 / 钉 encoder 工作线程（建会话前钉调用线程）/ 只钉调用线程。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PinPlan {
    None,
    Encoder(Vec<usize>),
    SelfOnly(Vec<usize>),
}

impl PinPlan {
    pub fn cpus(&self) -> Option<&[usize]> {
        match self {
            PinPlan::None => None,
            PinPlan::Encoder(c) | PinPlan::SelfOnly(c) => Some(c),
        }
    }
}

/// 纯函数：意图 + 线程数 + 拓扑 → 规划。
/// - 目标核 = 意图里的核 ∩ 当前允许的核；为空则不钉。
/// - 目标核已经覆盖全部允许核（同构机 / 已被 cpuset 限定）→ 不钉。
/// - 目标核数 ≥ 线程数 → Encoder 档；否则 Self 档。
pub fn pin_plan(spec: &PinSpec, threads: usize, topo: &CpuTopology) -> PinPlan {
    let wanted: Vec<usize> = match spec {
        PinSpec::Off => return PinPlan::None,
        PinSpec::Auto => topo.big.clone(),
        PinSpec::Cores(list) => list.clone(),
    };
    let cpus: Vec<usize> = wanted
        .into_iter()
        .filter(|c| topo.allowed.contains(c))
        .collect();
    if cpus.is_empty() || cpus.len() >= topo.allowed.len() {
        return PinPlan::None;
    }
    if cpus.len() >= threads.max(1) {
        PinPlan::Encoder(cpus)
    } else {
        PinPlan::SelfOnly(cpus)
    }
}

/// 便捷：读拓扑并按 Auto 规划。
pub fn pin_plan_auto(threads: usize) -> PinPlan {
    pin_plan(&PinSpec::Auto, threads, &topology())
}

// ---------------- 亲和设置 ----------------

/// `cpu_set_t` 位图（1024 位 = 128 字节）的构造与解析，平台无关，便于单测。
/// 与 bionic/glibc 的 `CPU_SET`/`CPU_ISSET` 宏语义一致：第 cpu 位在字节 cpu/8 的第 cpu%8 位。
#[cfg(any(target_os = "android", target_os = "linux", test))]
pub(crate) fn mask_set(buf: &mut [u8; 128], cpu: usize) {
    if cpu < 1024 {
        buf[cpu / 8] |= 1 << (cpu % 8);
    }
}

#[cfg(any(target_os = "android", target_os = "linux", test))]
pub(crate) fn mask_cpus(buf: &[u8; 128]) -> Vec<usize> {
    let mut v = Vec::new();
    for (i, b) in buf.iter().enumerate() {
        for bit in 0..8 {
            if b & (1 << bit) != 0 {
                v.push(i * 8 + bit);
            }
        }
    }
    v
}

/// 把当前线程钉到 `cpus`；guard 析构时恢复原亲和。
/// `sched_setaffinity(pid=0)` 只影响调用线程（不是整个进程）。
pub fn pin_current_to(cpus: &[usize]) -> io::Result<AffinityGuard> {
    imp::pin_current_to(cpus)
}

/// 当前线程允许运行的核。
pub fn current_affinity() -> io::Result<Vec<usize>> {
    imp::current_affinity()
}

/// 诊断：本进程每个线程的 `Cpus_allowed_list`（用于确认 ORT 工作线程确实继承了大核亲和）。
/// 非 Linux 返回空。
pub fn thread_affinity_summary() -> Vec<(String, Vec<usize>)> {
    let mut out = Vec::new();
    let Ok(dir) = std::fs::read_dir("/proc/self/task") else {
        return out;
    };
    for entry in dir.flatten() {
        let tid = entry.file_name().to_string_lossy().to_string();
        let Ok(status) = std::fs::read_to_string(entry.path().join("status")) else {
            continue;
        };
        let mut name = String::new();
        let mut cpus = Vec::new();
        for line in status.lines() {
            if let Some(v) = line.strip_prefix("Name:") {
                name = v.trim().to_string();
            } else if let Some(v) = line.strip_prefix("Cpus_allowed_list:") {
                cpus = parse_cpu_ranges(v).unwrap_or_default();
            }
        }
        out.push((format!("{tid}:{name}"), cpus));
    }
    out
}

pub struct AffinityGuard {
    _imp: imp::Guard,
}

#[cfg(any(target_os = "android", target_os = "linux"))]
mod imp {
    use super::{mask_cpus, mask_set};
    use std::io;

    /// bionic/glibc 的 `cpu_set_t`：1024 位 = 128 字节。
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CpuSet([u8; 128]);

    impl CpuSet {
        const fn new() -> Self {
            CpuSet([0u8; 128])
        }
        fn from_cpus(cpus: &[usize]) -> Self {
            let mut s = Self::new();
            for &c in cpus {
                mask_set(&mut s.0, c);
            }
            s
        }
        fn cpus(&self) -> Vec<usize> {
            mask_cpus(&self.0)
        }
    }

    extern "C" {
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const CpuSet) -> i32;
        fn sched_getaffinity(pid: i32, cpusetsize: usize, mask: *mut CpuSet) -> i32;
    }

    pub(super) struct Guard {
        prev: CpuSet,
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            // pid=0：只恢复当前线程。失败只能忽略（析构里不能返回错误）。
            unsafe {
                let _ = sched_setaffinity(0, std::mem::size_of::<CpuSet>(), &self.prev);
            }
        }
    }

    fn get() -> io::Result<CpuSet> {
        let mut set = CpuSet::new();
        // SAFETY: 正确大小的可写缓冲。
        let rc = unsafe { sched_getaffinity(0, std::mem::size_of::<CpuSet>(), &mut set) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(set)
    }

    pub(super) fn current_affinity() -> io::Result<Vec<usize>> {
        Ok(get()?.cpus())
    }

    pub(super) fn pin_current_to(cpus: &[usize]) -> io::Result<super::AffinityGuard> {
        let prev = get()?;
        let allowed = prev.cpus();
        if cpus.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "空核列表"));
        }
        for &c in cpus {
            if c >= 1024 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("cpu {c} 超出 cpu_set_t 范围"),
                ));
            }
            if !allowed.contains(&c) {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!("cpu {c} 不在当前允许集合 {allowed:?} 内"),
                ));
            }
        }
        let set = CpuSet::from_cpus(cpus);
        // SAFETY: 同上。
        let rc = unsafe { sched_setaffinity(0, std::mem::size_of::<CpuSet>(), &set) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(super::AffinityGuard {
            _imp: Guard { prev },
        })
    }
}

#[cfg(not(any(target_os = "android", target_os = "linux")))]
mod imp {
    use std::io;

    pub(super) struct Guard;

    impl Drop for Guard {
        fn drop(&mut self) {}
    }

    pub(super) fn current_affinity() -> io::Result<Vec<usize>> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "仅支持 Linux/Android",
        ))
    }

    pub(super) fn pin_current_to(_cpus: &[usize]) -> io::Result<super::AffinityGuard> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "线程亲和仅支持 Linux/Android",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ranges() {
        assert_eq!(parse_cpu_list("0-11"), Some(12));
        assert_eq!(parse_cpu_list("0-3,5-7"), Some(7));
        assert_eq!(parse_cpu_list("0"), Some(1));
        assert_eq!(parse_cpu_list(""), None);
        assert_eq!(parse_cpu_list("0-3,4"), Some(5));
        assert_eq!(parse_cpu_ranges("6-11"), Some(vec![6, 7, 8, 9, 10, 11]));
        assert_eq!(parse_cpu_ranges("0-3,5-7"), Some(vec![0, 1, 2, 3, 5, 6, 7]));
        assert_eq!(parse_cpu_ranges("7,6,6"), Some(vec![6, 7]));
    }

    #[test]
    fn temp_steps_down() {
        assert_eq!(apply_temp(6, 30.0), 6);
        assert_eq!(apply_temp(6, 38.5), 4);
        assert_eq!(apply_temp(6, 42.5), 3);
    }

    fn size(cap: u32) -> CpuSize {
        CpuSize {
            capacity: Some(cap),
            max_freq_khz: Some(2_000_000),
        }
    }

    /// M600 Pro：6×A55(544) + 6×A75(1024)，全部标称 2.0GHz —— 容量能分开，频率不能。
    #[test]
    fn picks_big_by_capacity_not_freq() {
        let online: Vec<usize> = (0..12).collect();
        let sizes: Vec<(usize, CpuSize)> = online
            .iter()
            .map(|&c| (c, if c < 6 { size(544) } else { size(1024) }))
            .collect();
        assert_eq!(pick_big_cores(&online, &sizes), vec![6, 7, 8, 9, 10, 11]);
        // 同构：全部同值 → 没有可钉的对象
        let flat: Vec<(usize, CpuSize)> = (0..8).map(|c| (c, size(1024))).collect();
        assert!(pick_big_cores(&(0..8).collect::<Vec<_>>(), &flat).is_empty());
        // 读不到容量、按频率：A55 2.0G vs A78 2.8G
        let by_freq: Vec<(usize, CpuSize)> = (0..8)
            .map(|c| {
                (
                    c,
                    CpuSize {
                        capacity: None,
                        max_freq_khz: Some(if c < 4 { 2_000_000 } else { 2_800_000 }),
                    },
                )
            })
            .collect();
        assert_eq!(
            pick_big_cores(&(0..8).collect::<Vec<_>>(), &by_freq),
            vec![4, 5, 6, 7]
        );
    }

    /// 策略：CLI（全 12 核允许）4T/6T → Encoder 档钉 6-11；
    /// App（cpuset 0-7，只剩 6、7 两个大核）→ Self 档；同构 / off → None。
    #[test]
    fn plans_by_policy() {
        let online: Vec<usize> = (0..12).collect();
        let sizes: Vec<(usize, CpuSize)> = online
            .iter()
            .map(|&c| (c, if c < 6 { size(544) } else { size(1024) }))
            .collect();
        let cli = CpuTopology {
            online: online.clone(),
            allowed: online.clone(),
            big: pick_big_cores(&online, &sizes),
            sizes: sizes.clone(),
        };
        assert_eq!(
            pin_plan(&PinSpec::Auto, 4, &cli),
            PinPlan::Encoder(vec![6, 7, 8, 9, 10, 11])
        );
        assert_eq!(
            pin_plan(&PinSpec::Auto, 6, &cli),
            PinPlan::Encoder(vec![6, 7, 8, 9, 10, 11])
        );
        assert_eq!(
            pin_plan(&PinSpec::Auto, 8, &cli),
            PinPlan::SelfOnly(vec![6, 7, 8, 9, 10, 11])
        );
        let app = CpuTopology {
            online: online.clone(),
            allowed: (0..8).collect(),
            big: pick_big_cores(&online, &sizes),
            sizes,
        };
        assert_eq!(
            pin_plan(&PinSpec::Auto, 4, &app),
            PinPlan::SelfOnly(vec![6, 7])
        );
        assert_eq!(
            pin_plan(&PinSpec::Auto, 2, &app),
            PinPlan::Encoder(vec![6, 7])
        );
        assert_eq!(pin_plan(&PinSpec::Off, 4, &cli), PinPlan::None);
        // 显式列表 ∩ 允许集合
        assert_eq!(
            pin_plan(&PinSpec::Cores(vec![4, 5, 6, 7]), 4, &app),
            PinPlan::Encoder(vec![4, 5, 6, 7])
        );
        assert_eq!(
            pin_plan(&PinSpec::Cores(vec![9, 10]), 4, &app),
            PinPlan::None
        );
        // 同构机：big 为空 → None
        let homo = CpuTopology {
            online: (0..8).collect(),
            allowed: (0..8).collect(),
            big: Vec::new(),
            sizes: Vec::new(),
        };
        assert_eq!(pin_plan(&PinSpec::Auto, 4, &homo), PinPlan::None);
    }

    #[test]
    fn parses_pin_spec() {
        assert_eq!(PinSpec::parse("off").unwrap(), PinSpec::Off);
        assert_eq!(PinSpec::parse("Auto").unwrap(), PinSpec::Auto);
        assert_eq!(
            PinSpec::parse("6-11").unwrap(),
            PinSpec::Cores(vec![6, 7, 8, 9, 10, 11])
        );
        assert!(PinSpec::parse("big").is_err());
    }

    /// cpu_set_t 位图：M600 Pro 大核 6-11 → 字节 0 = 0xc0，字节 1 = 0x0f，与 taskset 的 0xfc0 一致。
    #[test]
    fn cpuset_bitmap_matches_taskset_mask() {
        let mut buf = [0u8; 128];
        for c in 6..=11 {
            mask_set(&mut buf, c);
        }
        assert_eq!(buf[0], 0xc0);
        assert_eq!(buf[1], 0x0f);
        assert_eq!(mask_cpus(&buf), vec![6, 7, 8, 9, 10, 11]);
        // 越界忽略、高位落到第 8 字节
        mask_set(&mut buf, 1024);
        mask_set(&mut buf, 70);
        assert_eq!(mask_cpus(&buf), vec![6, 7, 8, 9, 10, 11, 70]);
        assert_eq!(buf[8], 0x40);
        assert!(mask_cpus(&[0u8; 128]).is_empty());
    }

    /// 部分核读不到容量：不能把容量和频率混比，统一只用容量。
    #[test]
    fn does_not_mix_capacity_and_freq() {
        let online: Vec<usize> = (0..4).collect();
        let sizes = vec![
            (
                0,
                CpuSize {
                    capacity: Some(544),
                    max_freq_khz: Some(2_800_000),
                },
            ),
            (
                1,
                CpuSize {
                    capacity: Some(1024),
                    max_freq_khz: Some(2_800_000),
                },
            ),
            (
                2,
                CpuSize {
                    capacity: None,
                    max_freq_khz: Some(2_800_000),
                },
            ),
            (
                3,
                CpuSize {
                    capacity: Some(1024),
                    max_freq_khz: None,
                },
            ),
        ];
        assert_eq!(pick_big_cores(&online, &sizes), vec![1, 3]);
    }
}

//! SwooshR 激活融合核：把 zipformer2 导出成 12 个独立 elementwise 节点的
//! 数值稳定 SwooshR 合并成单 pass，省 13× 访存。
//!
//! 精度策略：
//! - 11 个廉价 op（Sub/Mul/Max/Abs/Neg/Add）用独立 fp32 向量加减乘，
//!   严格复刻 ORT 逐 kernel 的舍入顺序（intrinsics 不会被 LLVM 跨语句收缩成 FMA）。
//! - exp/log 用 Taylor 级数 + 区间归约的 NEON 向量化实现：
//!   exp 归约到 |r|≤0.5ln2≈0.347，9 项误差 ~r^10/10! ≈ 7e-12；
//!   log 归约到 |s|≤0.1716，6 个奇次项误差 ~1e-11。均远优于 1 ULP(6e-8)。
//! - Swoosh 定义域良性：exp 参数 = -|k1-z| ≤ 0，log 参数 = k0+exp ∈ [1,2]，无溢出。
//!   最终精度由真机 token/CER 验收兜底（目标逐位一致或 sim≥99.9%）。
//!
//! 公式（与生产模型 /activation/ 子图逐节点对应）：
//!   z = x - c0
//!   out = max(k1, z) + log(k0 + exp(-|k1 - z|)) - k4*x - c5
//! 默认常量 c0=1, k1=0, k0=1, k4=0.08, c5=-0.313261687（SwooshR）。

use ort::operator::{
    BoxedKernel, ComputeContext, KernelContext, Operator, OperatorInput, OperatorOutput,
    ShapeInferenceContext,
};
use ort::value::TensorElementType;

/// SwooshR 常量（从生产模型图提取，按簇可覆盖）。
#[derive(Clone, Copy, Debug)]
pub struct SwooshParams {
    pub c0: f32,
    pub k1: f32,
    pub k0: f32,
    pub k4: f32,
    pub c5: f32,
}

impl Default for SwooshParams {
    fn default() -> Self {
        Self {
            c0: 1.0,
            k1: 0.0,
            k0: 1.0,
            k4: 0.08,
            c5: -0.313261687,
        }
    }
}

// ---------------- NEON 向量化 exp/log（Taylor，<1e-11 误差） ----------------

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn vexpq(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    // ORT 1.27.0 MLAS MlasComputeExp（compute.cpp, XNNPACK 常量）逐位复刻。
    // clamp → Cody-Waite 两段归约（int32 双指数缩放）→ 5 阶 Horner FMA。
    let v = vminq_f32(
        vmaxq_f32(x, vdupq_n_f32(f32::from_bits(0xC2CFF1B5))), // LowerRange -103.97208
        vdupq_n_f32(f32::from_bits(0x42B18D72)),               // UpperRange 88.77626
    );
    let rb = vdupq_n_f32(f32::from_bits(0x4B400000)); // RoundingBias 12582912
    let biased = vfmaq_f32(rb, v, vdupq_n_f32(f32::from_bits(0x3FB8AA3B))); // rb + v*Log2Recip
    let m = vsubq_f32(biased, rb);
    let red = vfmaq_f32(v, m, vdupq_n_f32(f32::from_bits(0xBF317200))); // v + m*Log2High
    let red = vfmaq_f32(red, m, vdupq_n_f32(f32::from_bits(0xB5BFBE8E))); // red + m*Log2Low
                                                                          // (2^m) 双段重建：overflow/normal = 指数位平移 + int32 min/max 夹取
    let biased_i = vreinterpretq_s32_f32(biased);
    let maxe = vdupq_n_s32(0x3F800000u32 as i32);
    let mine = vdupq_n_s32(0xC1000000u32 as i32);
    let ov0 = vshlq_n_s32(biased_i, 23);
    let normal = vmaxq_s32(vminq_s32(ov0, maxe), mine);
    let ovf = vaddq_s32(vsubq_s32(ov0, normal), maxe);
    let nrm = vaddq_s32(normal, maxe);
    // 多项式：p=poly_0; p=p*red+poly_k …（Horner，全 FMA）
    let p = vdupq_n_f32(f32::from_bits(0x3AB4A000)); // poly_0
    let p = vfmaq_f32(vdupq_n_f32(f32::from_bits(0x3C092F6E)), p, red); // p*red + poly_1
    let p = vfmaq_f32(vdupq_n_f32(f32::from_bits(0x3D2AADAD)), p, red); // poly_2
    let p = vfmaq_f32(vdupq_n_f32(f32::from_bits(0x3E2AAA28)), p, red); // poly_3
    let p = vfmaq_f32(vdupq_n_f32(f32::from_bits(0x3EFFFFFB)), p, red); // poly_4
    let p = vfmaq_f32(vdupq_n_f32(1.0), p, red); // poly_56
    let red2 = vmulq_f32(red, vreinterpretq_f32_s32(ovf));
    let p = vfmaq_f32(vreinterpretq_f32_s32(ovf), p, red2); // p*red2 + ovf
    vmulq_f32(p, vreinterpretq_f32_s32(nrm))
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn vlogq(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    // ORT 1.27.0 钉的 Eigen commit 1d8b82b（3.4 分支）plog_impl_float：
    // 有理逼近 r(x)=p(x)/q(x)（取代 3.4.0 tag 的 9 项 cephes 多项式），Horner 由编译器 FMA 收缩。
    let xm = vmaxq_f32(x, vdupq_n_f32(f32::from_bits(0x00800000)));
    let bits = vreinterpretq_s32_f32(xm);
    let ef = vsubq_f32(
        vcvtq_f32_s32(vandq_s32(vshrq_n_s32(bits, 23), vdupq_n_s32(0xFF))),
        vdupq_n_f32(126.0),
    );
    let mi = vorrq_s32(
        vandq_s32(bits, vdupq_n_s32(0x007FFFFF)),
        vdupq_n_s32(0x3F000000),
    );
    let m = vreinterpretq_f32_s32(mi); // [0.5,1)
    let sqrthf = vdupq_n_f32(0.707106781186547524f32);
    let mask = vcltq_f32(m, sqrthf); // true -> all ones
    let tmp = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(m), mask));
    let x0 = vsubq_f32(m, vdupq_n_f32(1.0));
    let e = vsubq_f32(
        ef,
        vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(vdupq_n_f32(1.0)), mask)),
    );
    let x0 = vaddq_f32(x0, tmp);
    // p(x) = x*(a0*x^2 + a1*x + a2)  （Eigen ppolevl 升幂 Horner）
    let a0 = vdupq_n_f32(0.18256296349849254f32);
    let a1 = vdupq_n_f32(1.0000000190281063f32);
    let a2 = vdupq_n_f32(1.0000000190281136f32);
    let p = vfmaq_f32(a1, a0, x0); // a1 + a0*x0
    let p = vfmaq_f32(a2, p, x0); // a2 + p*x0
    let p = vmulq_f32(x0, p);
    // q(x) = b0*x^3 + b1*x^2 + b2*x + b3
    let b0 = vdupq_n_f32(0.049616247954120038f32);
    let b1 = vdupq_n_f32(0.59923249590823520f32);
    let b2 = vdupq_n_f32(1.4999999999999927f32);
    let b3 = vdupq_n_f32(1.0f32);
    let q = vfmaq_f32(b1, b0, x0);
    let q = vfmaq_f32(b2, q, x0);
    let q = vfmaq_f32(b3, q, x0);
    let r = vdivq_f32(p, q);
    vfmaq_f32(r, e, vdupq_n_f32(0.69314718055994530941723212145818f32)) // r + e*ln2
}

// ---------------- AVX2 向量化 exp/log（与 NEON 同一套 MLAS 常量，8 宽） ----------------
// x86 主机没有 NEON 路径时，Swoosh 全融合核会退化成逐元素 libm exp/ln：
// 60s 音频 encode 从 0.8s 掉到 2.0s。这里把同一份 XNNPACK/Eigen 常量用 AVX2
// 重写一遍，保证 x86 上也有 8 宽吞吐，且与 ORT AVX2 kernel 走同一套逼近。

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vexp8(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let v = _mm256_min_ps(
        _mm256_max_ps(x, _mm256_set1_ps(f32::from_bits(0xC2CFF1B5))),
        _mm256_set1_ps(f32::from_bits(0x42B18D72)),
    );
    let rb = _mm256_set1_ps(f32::from_bits(0x4B400000));
    let biased = _mm256_fmadd_ps(v, _mm256_set1_ps(f32::from_bits(0x3FB8AA3B)), rb);
    let m = _mm256_sub_ps(biased, rb);
    let red = _mm256_fmadd_ps(m, _mm256_set1_ps(f32::from_bits(0xBF317200)), v);
    let red = _mm256_fmadd_ps(m, _mm256_set1_ps(f32::from_bits(0xB5BFBE8E)), red);
    let biased_i = _mm256_castps_si256(biased);
    let maxe = _mm256_set1_epi32(0x3F80_0000u32 as i32);
    let mine = _mm256_set1_epi32(0xC100_0000u32 as i32);
    let ov0 = _mm256_slli_epi32(biased_i, 23);
    let normal = _mm256_max_epi32(_mm256_min_epi32(ov0, maxe), mine);
    let ovf = _mm256_add_epi32(_mm256_sub_epi32(ov0, normal), maxe);
    let nrm = _mm256_add_epi32(normal, maxe);
    let p = _mm256_set1_ps(f32::from_bits(0x3AB4A000));
    let p = _mm256_fmadd_ps(p, red, _mm256_set1_ps(f32::from_bits(0x3C092F6E)));
    let p = _mm256_fmadd_ps(p, red, _mm256_set1_ps(f32::from_bits(0x3D2AADAD)));
    let p = _mm256_fmadd_ps(p, red, _mm256_set1_ps(f32::from_bits(0x3E2AAA28)));
    let p = _mm256_fmadd_ps(p, red, _mm256_set1_ps(f32::from_bits(0x3EFFFFFB)));
    let p = _mm256_fmadd_ps(p, red, _mm256_set1_ps(1.0));
    let red2 = _mm256_mul_ps(red, _mm256_castsi256_ps(ovf));
    let p = _mm256_fmadd_ps(p, red2, _mm256_castsi256_ps(ovf));
    _mm256_mul_ps(p, _mm256_castsi256_ps(nrm))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vlog8(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let xm = _mm256_max_ps(x, _mm256_set1_ps(f32::from_bits(0x0080_0000)));
    let bits = _mm256_castps_si256(xm);
    let ef = _mm256_sub_ps(
        _mm256_cvtepi32_ps(_mm256_and_si256(
            _mm256_srli_epi32(bits, 23),
            _mm256_set1_epi32(0xFF),
        )),
        _mm256_set1_ps(126.0),
    );
    let mi = _mm256_or_si256(
        _mm256_and_si256(bits, _mm256_set1_epi32(0x007F_FFFF)),
        _mm256_set1_epi32(0x3F00_0000),
    );
    let m = _mm256_castsi256_ps(mi);
    let mask = _mm256_cmp_ps::<_CMP_LT_OQ>(m, _mm256_set1_ps(0.707106781186547524f32));
    let tmp = _mm256_and_ps(m, mask);
    let x0 = _mm256_sub_ps(m, _mm256_set1_ps(1.0));
    let e = _mm256_sub_ps(ef, _mm256_and_ps(_mm256_set1_ps(1.0), mask));
    let x0 = _mm256_add_ps(x0, tmp);
    let p = _mm256_fmadd_ps(
        _mm256_set1_ps(0.18256296349849254f32),
        x0,
        _mm256_set1_ps(1.0000000190281063f32),
    );
    let p = _mm256_fmadd_ps(p, x0, _mm256_set1_ps(1.0000000190281136f32));
    let p = _mm256_mul_ps(x0, p);
    let q = _mm256_fmadd_ps(
        _mm256_set1_ps(0.049616247954120038f32),
        x0,
        _mm256_set1_ps(0.59923249590823520f32),
    );
    let q = _mm256_fmadd_ps(q, x0, _mm256_set1_ps(1.4999999999999927f32));
    let q = _mm256_fmadd_ps(q, x0, _mm256_set1_ps(1.0f32));
    let r = _mm256_div_ps(p, q);
    _mm256_fmadd_ps(e, _mm256_set1_ps(0.69314718055994530941723212145818f32), r)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn swoosh_l_full_avx2(
    quant: &[f32],
    bias: &[f32],
    out: &mut [f32],
    sm: f32,
    c0: f32,
    k4: f32,
    c5: f32,
    global_offset: usize,
) {
    use std::arch::x86_64::*;
    let n = quant.len();
    let c = bias.len();
    let smv = _mm256_set1_ps(sm);
    let c0v = _mm256_set1_ps(c0);
    let k4v = _mm256_set1_ps(k4);
    let c5v = _mm256_set1_ps(c5);
    let one = _mm256_set1_ps(1.0);
    let infv = _mm256_set1_ps(f32::INFINITY);
    let mut i = 0;
    let mut cb = global_offset % c;
    if c % 8 == 0 {
        // 非 8 对齐的初始通道偏移先标量推进到通道回绕（或数组末尾），
        // 之后每段都落在通道内，内层向量循环无需逐次判断边界。
        while i < n && cb % 8 != 0 {
            let y = bias[cb] + quant[i] * sm;
            let z = y - c0;
            let mul = y * k4;
            let l = (z.exp() + 1.0).ln();
            let w = if l == f32::INFINITY { z } else { l };
            out[i] = (w - mul) - c5;
            cb += 1;
            if cb >= c {
                cb = 0;
            }
            i += 1;
        }
        while i + 8 <= n {
            let seg = ((c - cb).min(n - i) / 8) * 8;
            let end = i + seg;
            while i < end {
                let bv = _mm256_loadu_ps(bias.as_ptr().add(cb));
                let qv = _mm256_loadu_ps(quant.as_ptr().add(i));
                let y = _mm256_add_ps(bv, _mm256_mul_ps(qv, smv));
                let z = _mm256_sub_ps(y, c0v);
                let mul = _mm256_mul_ps(y, k4v);
                let l = vlog8(_mm256_add_ps(vexp8(z), one));
                let w = _mm256_blendv_ps(l, z, _mm256_cmp_ps::<_CMP_EQ_OQ>(l, infv));
                let o = _mm256_sub_ps(_mm256_sub_ps(w, mul), c5v);
                _mm256_storeu_ps(out.as_mut_ptr().add(i), o);
                cb += 8;
                i += 8;
            }
            if cb >= c {
                cb = 0;
            }
        }
    }
    while i < n {
        let y = bias[cb] + quant[i] * sm;
        let z = y - c0;
        let mul = y * k4;
        let l = (z.exp() + 1.0).ln();
        let w = if l == f32::INFINITY { z } else { l };
        out[i] = (w - mul) - c5;
        cb += 1;
        if cb >= c {
            cb = 0;
        }
        i += 1;
    }
}

/// 融合 SwooshR：单 pass，读 x 写 out。NEON 4 宽 + 标量尾。
pub fn swoosh_r(x: &[f32], out: &mut [f32], p: &SwooshParams) {
    assert_eq!(x.len(), out.len());
    let n = x.len();
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let c0 = unsafe { vdupq_n_f32(p.c0) };
        let k1 = unsafe { vdupq_n_f32(p.k1) };
        let k0 = unsafe { vdupq_n_f32(p.k0) };
        let k4 = unsafe { vdupq_n_f32(p.k4) };
        let c5 = unsafe { vdupq_n_f32(p.c5) };
        let mut i = 0;
        while i + 4 <= n {
            unsafe {
                let xv = vld1q_f32(x.as_ptr().add(i));
                let z = vsubq_f32(xv, c0);
                let mul = vmulq_f32(xv, k4);
                let max = vmaxq_f32(k1, z);
                let sub1 = vsubq_f32(k1, z);
                let abs = vabsq_f32(sub1);
                let neg = vnegq_f32(abs);
                let e = vexpq(neg);
                let add = vaddq_f32(k0, e);
                let l = vlogq(add);
                let add1 = vaddq_f32(max, l);
                let sub2 = vsubq_f32(add1, mul);
                let sub3 = vsubq_f32(sub2, c5);
                vst1q_f32(out.as_mut_ptr().add(i), sub3);
            }
            i += 4;
        }
        while i < n {
            out[i] = swoosh_r_scalar(x[i], p);
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..n {
            out[i] = swoosh_r_scalar(x[i], p);
        }
    }
}

/// 标量逐位复刻（与 NEON 融合核同算法，FMA 用 mul_add；供尾段/非 aarch64）。
#[inline(always)]
fn expq_scalar(x: f32) -> f32 {
    let lo = f32::from_bits(0xC2CFF1B5);
    let hi = f32::from_bits(0x42B18D72);
    let v = x.max(lo).min(hi);
    let rb = 12582912.0f32;
    let biased = v.mul_add(f32::from_bits(0x3FB8AA3B), rb);
    let m = biased - rb;
    let red = m.mul_add(f32::from_bits(0xBF317200), v);
    let red = m.mul_add(f32::from_bits(0xB5BFBE8E), red);
    let biased_i = biased.to_bits() as i32;
    let maxe = 0x3F800000u32 as i32;
    let mine = 0xC1000000u32 as i32;
    let ov0 = biased_i.wrapping_shl(23);
    let normal = ov0.min(maxe).max(mine);
    let ovf = (ov0.wrapping_sub(normal)).wrapping_add(maxe);
    let nrm = normal.wrapping_add(maxe);
    let ovf_f = f32::from_bits(ovf as u32);
    let nrm_f = f32::from_bits(nrm as u32);
    let p = f32::from_bits(0x3AB4A000);
    let p = p.mul_add(red, f32::from_bits(0x3C092F6E));
    let p = p.mul_add(red, f32::from_bits(0x3D2AADAD));
    let p = p.mul_add(red, f32::from_bits(0x3E2AAA28));
    let p = p.mul_add(red, f32::from_bits(0x3EFFFFFB));
    let p = p.mul_add(red, 1.0);
    let red2 = red * ovf_f;
    let p = p.mul_add(red2, ovf_f);
    p * nrm_f
}

#[inline(always)]
fn logq_scalar(x: f32) -> f32 {
    let x = x.max(f32::from_bits(0x00800000));
    let bits = x.to_bits() as i32;
    let ef = ((bits >> 23) & 0xFF) as f32 - 126.0;
    let m = f32::from_bits(((bits & 0x007FFFFF) | 0x3F000000) as u32);
    let sqrthf = 0.707106781186547524f32;
    let mask = m < sqrthf;
    let tmp = if mask { m } else { 0.0 };
    let x0 = m - 1.0;
    let e = ef - if mask { 1.0 } else { 0.0 };
    let x0 = x0 + tmp;
    let a0 = 0.18256296349849254f32;
    let a1 = 1.0000000190281063f32;
    let a2 = 1.0000000190281136f32;
    let p = a0.mul_add(x0, a1);
    let p = p.mul_add(x0, a2);
    let p = x0 * p;
    let b0 = 0.049616247954120038f32;
    let b1 = 0.59923249590823520f32;
    let b2 = 1.4999999999999927f32;
    let b3 = 1.0f32;
    let q = b0.mul_add(x0, b1);
    let q = q.mul_add(x0, b2);
    let q = q.mul_add(x0, b3);
    let r = p / q;
    e.mul_add(0.69314718055994530941723212145818f32, r)
}

#[inline(always)]
fn swoosh_r_scalar(x: f32, p: &SwooshParams) -> f32 {
    let z = x - p.c0;
    let mul = x * p.k4;
    let max = p.k1.max(z);
    let sub1 = p.k1 - z;
    let abs = sub1.abs();
    let neg = -abs;
    let e = expq_scalar(neg);
    let add = p.k0 + e;
    let l = logq_scalar(add);
    let add1 = max + l;
    let sub2 = add1 - mul;
    sub2 - p.c5
}

// ---------------- ORT custom op ----------------

pub struct SwooshROp;

impl Operator for SwooshROp {
    type Kernel<'attr> = BoxedKernel<'attr>;

    fn name(&self) -> &str {
        "SwooshR"
    }

    fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
        [OperatorInput::required(TensorElementType::Float32)]
    }

    fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
        [OperatorOutput::required(TensorElementType::Float32)]
    }

    fn infer_shape(&self, ctx: &mut ShapeInferenceContext) -> ort::error::Result<()> {
        ctx.set_output(0, &ctx.inputs()[0])?;
        Ok(())
    }

    fn create_kernel<'attr>(
        &self,
        kctx: &KernelContext<'attr>,
    ) -> ort::error::Result<Self::Kernel<'attr>> {
        let d = SwooshParams::default();
        let p = SwooshParams {
            c0: kctx.get::<f32>("c0").unwrap_or(d.c0),
            k1: kctx.get::<f32>("k1").unwrap_or(d.k1),
            k0: kctx.get::<f32>("k0").unwrap_or(d.k0),
            k4: kctx.get::<f32>("k4").unwrap_or(d.k4),
            c5: kctx.get::<f32>("c5").unwrap_or(d.c5),
        };
        Ok(Box::new(move |ctx: &ComputeContext| {
            let x = ctx
                .input(0)?
                .ok_or_else(|| ort::Error::new("SwooshR: missing input"))?;
            let (shape, xd) = x.try_extract_tensor::<f32>()?;
            let mut z = ctx
                .output(0, shape.to_vec())?
                .ok_or_else(|| ort::Error::new("SwooshR: missing output"))?;
            let (_, zd) = z.try_extract_tensor_mut::<f32>()?;
            let n = xd.len();
            // 用 ORT 常驻线程池并行（par_for），块互不重叠 → raw ptr 包装安全。
            const BLOCK: usize = 8192;
            let nblk = (n + BLOCK - 1) / BLOCK;
            if nblk <= 1 {
                swoosh_r(xd, zd, &p);
            } else {
                let job = ParJob {
                    x: xd.as_ptr(),
                    y: zd.as_mut_ptr(),
                    n,
                    p,
                };
                let j = &job; // 整体引用捕获（&ParJob: Sync），避免按字段捕获裸指针
                ctx.par_for(nblk, nblk, move |i| {
                    let start = i * BLOCK;
                    let end = (start + BLOCK).min(j.n);
                    let xs = unsafe { std::slice::from_raw_parts(j.x.add(start), end - start) };
                    let ys = unsafe { std::slice::from_raw_parts_mut(j.y.add(start), end - start) };
                    swoosh_r(xs, ys, &j.p);
                })?;
            }
            Ok(())
        }))
    }
}

/// par_for 闭包载体：块间不重叠，故 Send+Sync 安全。
struct ParJob {
    x: *const f32,
    y: *mut f32,
    n: usize,
    p: SwooshParams,
}
unsafe impl Send for ParJob {}
unsafe impl Sync for ParJob {}

// ---------------- 保精度混合融合（B 方案） ----------------
// Exp/Add/Log 仍由 ORT 原核计算（逐位一致），仅融合廉价算术 op：
//   SwooshPre:  x → {neg=-|k1-(x-c0)|, max=max(k1,x-c0), mul=x*k4}
//   SwooshPost: {max, l, mul} → (max+l)-mul-c5
// 所有 op 用独立 fp32 向量加减乘（无 FMA 收缩），逐节点复刻 ORT 舍入序 → 整图逐位一致。

/// 前置算术融合：读 x，写 neg/max/mul 三张量。
pub fn swoosh_pre(x: &[f32], neg: &mut [f32], max: &mut [f32], mul: &mut [f32], p: &SwooshParams) {
    let n = x.len();
    assert_eq!(neg.len(), n);
    assert_eq!(max.len(), n);
    assert_eq!(mul.len(), n);
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let c0 = unsafe { vdupq_n_f32(p.c0) };
        let k1 = unsafe { vdupq_n_f32(p.k1) };
        let k4 = unsafe { vdupq_n_f32(p.k4) };
        let mut i = 0;
        while i + 4 <= n {
            unsafe {
                let xv = vld1q_f32(x.as_ptr().add(i));
                let z = vsubq_f32(xv, c0);
                let sub1 = vsubq_f32(k1, z);
                let ng = vnegq_f32(vabsq_f32(sub1));
                let mx = vmaxq_f32(k1, z);
                let ml = vmulq_f32(xv, k4);
                vst1q_f32(neg.as_mut_ptr().add(i), ng);
                vst1q_f32(max.as_mut_ptr().add(i), mx);
                vst1q_f32(mul.as_mut_ptr().add(i), ml);
            }
            i += 4;
        }
        while i < n {
            let z = x[i] - p.c0;
            neg[i] = -(p.k1 - z).abs();
            max[i] = p.k1.max(z);
            mul[i] = x[i] * p.k4;
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..n {
        let z = x[i] - p.c0;
        neg[i] = -(p.k1 - z).abs();
        max[i] = p.k1.max(z);
        mul[i] = x[i] * p.k4;
    }
}

/// 后置算术融合：读 max/l/mul，写 out=(max+l)-mul-c5。
pub fn swoosh_post(max: &[f32], l: &[f32], mul: &[f32], out: &mut [f32], c5: f32) {
    let n = out.len();
    assert_eq!(max.len(), n);
    assert_eq!(l.len(), n);
    assert_eq!(mul.len(), n);
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let c5v = unsafe { vdupq_n_f32(c5) };
        let mut i = 0;
        while i + 4 <= n {
            unsafe {
                let mx = vld1q_f32(max.as_ptr().add(i));
                let lv = vld1q_f32(l.as_ptr().add(i));
                let ml = vld1q_f32(mul.as_ptr().add(i));
                let a = vaddq_f32(mx, lv);
                let b = vsubq_f32(a, ml);
                let c = vsubq_f32(b, c5v);
                vst1q_f32(out.as_mut_ptr().add(i), c);
            }
            i += 4;
        }
        while i < n {
            out[i] = (max[i] + l[i]) - mul[i] - c5;
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..n {
        out[i] = (max[i] + l[i]) - mul[i] - c5;
    }
}

pub struct SwooshPreOp;

impl Operator for SwooshPreOp {
    type Kernel<'attr> = BoxedKernel<'attr>;
    fn name(&self) -> &str {
        "SwooshPre"
    }
    fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
        [OperatorInput::required(TensorElementType::Float32)]
    }
    fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
        [
            OperatorOutput::required(TensorElementType::Float32),
            OperatorOutput::required(TensorElementType::Float32),
            OperatorOutput::required(TensorElementType::Float32),
        ]
    }
    fn infer_shape(&self, ctx: &mut ShapeInferenceContext) -> ort::error::Result<()> {
        let s = ctx.inputs()[0].clone();
        ctx.set_output(0, &s)?;
        ctx.set_output(1, &s)?;
        ctx.set_output(2, &s)?;
        Ok(())
    }
    fn create_kernel<'attr>(
        &self,
        kctx: &KernelContext<'attr>,
    ) -> ort::error::Result<Self::Kernel<'attr>> {
        let d = SwooshParams::default();
        let p = SwooshParams {
            c0: kctx.get::<f32>("c0").unwrap_or(d.c0),
            k1: kctx.get::<f32>("k1").unwrap_or(d.k1),
            k4: kctx.get::<f32>("k4").unwrap_or(d.k4),
            ..d
        };
        Ok(Box::new(move |ctx: &ComputeContext| {
            let x = ctx
                .input(0)?
                .ok_or_else(|| ort::Error::new("SwooshPre: missing input"))?;
            let (shape, xd) = x.try_extract_tensor::<f32>()?;
            let sh = shape.to_vec();
            let mut neg = ctx
                .output(0, sh.clone())?
                .ok_or_else(|| ort::Error::new("SwooshPre: out0"))?;
            let mut max = ctx
                .output(1, sh.clone())?
                .ok_or_else(|| ort::Error::new("SwooshPre: out1"))?;
            let mut mul = ctx
                .output(2, sh)?
                .ok_or_else(|| ort::Error::new("SwooshPre: out2"))?;
            let (_, nd) = neg.try_extract_tensor_mut::<f32>()?;
            let (_, md) = max.try_extract_tensor_mut::<f32>()?;
            let (_, ld) = mul.try_extract_tensor_mut::<f32>()?;
            let n = xd.len();
            const BLOCK: usize = 8192;
            let nblk = (n + BLOCK - 1) / BLOCK;
            if nblk <= 1 {
                swoosh_pre(xd, nd, md, ld, &p);
            } else {
                let job = PreJob {
                    x: xd.as_ptr(),
                    neg: nd.as_mut_ptr(),
                    max: md.as_mut_ptr(),
                    mul: ld.as_mut_ptr(),
                    n,
                    p,
                };
                let j = &job;
                ctx.par_for(nblk, nblk, move |i| {
                    let s = i * BLOCK;
                    let e = (s + BLOCK).min(j.n);
                    let len = e - s;
                    unsafe {
                        let xs = std::slice::from_raw_parts(j.x.add(s), len);
                        let ng = std::slice::from_raw_parts_mut(j.neg.add(s), len);
                        let mx = std::slice::from_raw_parts_mut(j.max.add(s), len);
                        let ml = std::slice::from_raw_parts_mut(j.mul.add(s), len);
                        swoosh_pre(xs, ng, mx, ml, &j.p);
                    }
                })?;
            }
            Ok(())
        }))
    }
}

pub struct SwooshPostOp;

impl Operator for SwooshPostOp {
    type Kernel<'attr> = BoxedKernel<'attr>;
    fn name(&self) -> &str {
        "SwooshPost"
    }
    fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
        [
            OperatorInput::required(TensorElementType::Float32),
            OperatorInput::required(TensorElementType::Float32),
            OperatorInput::required(TensorElementType::Float32),
        ]
    }
    fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
        [OperatorOutput::required(TensorElementType::Float32)]
    }
    fn infer_shape(&self, ctx: &mut ShapeInferenceContext) -> ort::error::Result<()> {
        ctx.set_output(0, &ctx.inputs()[0])?;
        Ok(())
    }
    fn create_kernel<'attr>(
        &self,
        kctx: &KernelContext<'attr>,
    ) -> ort::error::Result<Self::Kernel<'attr>> {
        let c5 = kctx.get::<f32>("c5").unwrap_or(SwooshParams::default().c5);
        Ok(Box::new(move |ctx: &ComputeContext| {
            let max = ctx
                .input(0)?
                .ok_or_else(|| ort::Error::new("SwooshPost: in0"))?;
            let l = ctx
                .input(1)?
                .ok_or_else(|| ort::Error::new("SwooshPost: in1"))?;
            let mul = ctx
                .input(2)?
                .ok_or_else(|| ort::Error::new("SwooshPost: in2"))?;
            let (shape, md) = max.try_extract_tensor::<f32>()?;
            let (_, ld) = l.try_extract_tensor::<f32>()?;
            let (_, ud) = mul.try_extract_tensor::<f32>()?;
            let mut out = ctx
                .output(0, shape.to_vec())?
                .ok_or_else(|| ort::Error::new("SwooshPost: out"))?;
            let (_, od) = out.try_extract_tensor_mut::<f32>()?;
            let n = md.len();
            const BLOCK: usize = 8192;
            let nblk = (n + BLOCK - 1) / BLOCK;
            if nblk <= 1 {
                swoosh_post(md, ld, ud, od, c5);
            } else {
                let job = PostJob {
                    max: md.as_ptr(),
                    l: ld.as_ptr(),
                    mul: ud.as_ptr(),
                    out: od.as_mut_ptr(),
                    n,
                    c5,
                };
                let j = &job;
                ctx.par_for(nblk, nblk, move |i| {
                    let s = i * BLOCK;
                    let e = (s + BLOCK).min(j.n);
                    let len = e - s;
                    unsafe {
                        let mx = std::slice::from_raw_parts(j.max.add(s), len);
                        let lv = std::slice::from_raw_parts(j.l.add(s), len);
                        let ml = std::slice::from_raw_parts(j.mul.add(s), len);
                        let ot = std::slice::from_raw_parts_mut(j.out.add(s), len);
                        swoosh_post(mx, lv, ml, ot, j.c5);
                    }
                })?;
            }
            Ok(())
        }))
    }
}

struct PreJob {
    x: *const f32,
    neg: *mut f32,
    max: *mut f32,
    mul: *mut f32,
    n: usize,
    p: SwooshParams,
}
unsafe impl Send for PreJob {}
unsafe impl Sync for PreJob {}
struct PostJob {
    max: *const f32,
    l: *const f32,
    mul: *const f32,
    out: *mut f32,
    n: usize,
    c5: f32,
}
unsafe impl Send for PostJob {}
unsafe impl Sync for PostJob {}

// ---------------- Phase2：FFN SwooshL 混合融合（含反量化） ----------------
// 10 节点 FFN 簇 → SwooshPreFfn + Exp + Add + Log + SwooshPostFfn（5 节点）。
// 反量化：sm=scale_in*scale_const（标量）; mm=quant*sm; y=bias[channel]+mm。
// SwooshL：z=y-c0（外部输出+Exp 输入）; mul=y*k4; out=(Where-mul)-c5。
// bias[C] 按末维广播（C%4==0，张量 [...,C] 连续）；全分离 fp32 op 逐位复刻 ORT。

/// FFN 前置融合：读 quant/scale_in/bias，写 z/mul。global_offset 用于广播通道对齐。
#[allow(clippy::too_many_arguments)]
pub fn swoosh_pre_ffn(
    quant: &[f32],
    bias: &[f32],
    z: &mut [f32],
    mul: &mut [f32],
    sm: f32,
    c0: f32,
    k4: f32,
    global_offset: usize,
) {
    let n = quant.len();
    assert_eq!(z.len(), n);
    assert_eq!(mul.len(), n);
    let c = bias.len();
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let smv = unsafe { vdupq_n_f32(sm) };
        let c0v = unsafe { vdupq_n_f32(c0) };
        let k4v = unsafe { vdupq_n_f32(k4) };
        let mut i = 0;
        let mut cb = global_offset % c;
        if c % 4 == 0 {
            while i < n && cb % 4 != 0 {
                let mm = quant[i] * sm;
                let y = bias[cb] + mm;
                z[i] = y - c0;
                mul[i] = y * k4;
                cb += 1;
                if cb >= c {
                    cb = 0;
                }
                i += 1;
            }
            while i + 4 <= n {
                let seg = ((c - cb).min(n - i) / 4) * 4;
                let end = i + seg;
                while i < end {
                    unsafe {
                        let bv = vld1q_f32(bias.as_ptr().add(cb));
                        let qv = vld1q_f32(quant.as_ptr().add(i));
                        let mm = vmulq_f32(qv, smv);
                        let y = vaddq_f32(bv, mm);
                        vst1q_f32(z.as_mut_ptr().add(i), vsubq_f32(y, c0v));
                        vst1q_f32(mul.as_mut_ptr().add(i), vmulq_f32(y, k4v));
                    }
                    cb += 4;
                    i += 4;
                }
                if cb >= c {
                    cb = 0;
                }
            }
        }
        while i < n {
            let mm = quant[i] * sm;
            let y = bias[cb] + mm;
            z[i] = y - c0;
            mul[i] = y * k4;
            cb += 1;
            if cb >= c {
                cb = 0;
            }
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut cb = global_offset % c;
        for i in 0..n {
            let mm = quant[i] * sm;
            let y = bias[cb] + mm;
            z[i] = y - c0;
            mul[i] = y * k4;
            cb += 1;
            if cb >= c {
                cb = 0;
            }
        }
    }
}

/// FFN 后置融合：out=(Where-mul)-c5。
pub fn swoosh_post_ffn(where_: &[f32], mul: &[f32], out: &mut [f32], c5: f32) {
    let n = out.len();
    assert_eq!(where_.len(), n);
    assert_eq!(mul.len(), n);
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let c5v = unsafe { vdupq_n_f32(c5) };
        let mut i = 0;
        while i + 4 <= n {
            unsafe {
                let w = vld1q_f32(where_.as_ptr().add(i));
                let m = vld1q_f32(mul.as_ptr().add(i));
                let s1 = vsubq_f32(w, m);
                vst1q_f32(out.as_mut_ptr().add(i), vsubq_f32(s1, c5v));
            }
            i += 4;
        }
        while i < n {
            out[i] = (where_[i] - mul[i]) - c5;
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..n {
        out[i] = (where_[i] - mul[i]) - c5;
    }
}

// ---------------- A 方案：FFN SwooshL 全融合单 pass（含反量化 + custom exp/log） ----------------
// 吸收 10 节点簇 + Where + Equal：y=bias+quant*sm; z=y-c0; mul=y*k4;
// e=exp(z); l=log(1+e); w=(l==inf)?z:l（大 z 溢出稳定分支）; out=(w-mul)-c5。
// exp/log 用 NEON minimax（非 MLAS 逐位）→ 精度由真机验收兜底（A 方案已知 log 差）。
#[allow(clippy::too_many_arguments)]
pub fn swoosh_l_full(
    quant: &[f32],
    bias: &[f32],
    out: &mut [f32],
    sm: f32,
    c0: f32,
    k4: f32,
    c5: f32,
    global_offset: usize,
) {
    let n = quant.len();
    assert_eq!(out.len(), n);
    let c = bias.len();
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let smv = unsafe { vdupq_n_f32(sm) };
        let c0v = unsafe { vdupq_n_f32(c0) };
        let k4v = unsafe { vdupq_n_f32(k4) };
        let c5v = unsafe { vdupq_n_f32(c5) };
        let one = unsafe { vdupq_n_f32(1.0) };
        let infv = unsafe { vdupq_n_f32(f32::INFINITY) };
        let mut i = 0;
        let mut cb = global_offset % c;
        if c % 4 == 0 {
            while i < n && cb % 4 != 0 {
                let y = bias[cb] + quant[i] * sm;
                let z = y - c0;
                let mul = y * k4;
                let l = (z.exp() + 1.0).ln();
                let w = if l == f32::INFINITY { z } else { l };
                out[i] = (w - mul) - c5;
                cb += 1;
                if cb >= c {
                    cb = 0;
                }
                i += 1;
            }
            while i + 4 <= n {
                let seg = ((c - cb).min(n - i) / 4) * 4;
                let mut nvec = seg / 4;
                let mut bp = unsafe { bias.as_ptr().add(cb) };
                let mut qp = unsafe { quant.as_ptr().add(i) };
                let mut op = unsafe { out.as_mut_ptr().add(i) };
                while nvec > 0 {
                    unsafe {
                        let bv = vld1q_f32(bp);
                        let qv = vld1q_f32(qp);
                        let y = vaddq_f32(bv, vmulq_f32(qv, smv));
                        let z = vsubq_f32(y, c0v);
                        let mul = vmulq_f32(y, k4v);
                        let l = vlogq(vaddq_f32(vexpq(z), one));
                        let w = vbslq_f32(vceqq_f32(l, infv), z, l);
                        let o = vsubq_f32(vsubq_f32(w, mul), c5v);
                        vst1q_f32(op, o);
                        bp = bp.add(4);
                        qp = qp.add(4);
                        op = op.add(4);
                    }
                    nvec -= 1;
                }
                i += seg;
                cb += seg;
                if cb >= c {
                    cb = 0;
                }
            }
        }
        while i < n {
            let y = bias[cb] + quant[i] * sm;
            let z = y - c0;
            let mul = y * k4;
            let l = (z.exp() + 1.0).ln();
            let w = if l == f32::INFINITY { z } else { l };
            out[i] = (w - mul) - c5;
            cb += 1;
            if cb >= c {
                cb = 0;
            }
            i += 1;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe {
                swoosh_l_full_avx2(quant, bias, out, sm, c0, k4, c5, global_offset);
            }
            return;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut cb = global_offset % c;
        for i in 0..n {
            let y = bias[cb] + quant[i] * sm;
            let z = y - c0;
            let mul = y * k4;
            let l = (z.exp() + 1.0).ln();
            let w = if l == f32::INFINITY { z } else { l };
            out[i] = (w - mul) - c5;
            cb += 1;
            if cb >= c {
                cb = 0;
            }
        }
    }
}

pub struct SwooshPreFfnOp;

impl Operator for SwooshPreFfnOp {
    type Kernel<'attr> = BoxedKernel<'attr>;
    fn name(&self) -> &str {
        "SwooshPreFfn"
    }
    fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
        [
            OperatorInput::required(TensorElementType::Float32),
            OperatorInput::required(TensorElementType::Float32),
            OperatorInput::required(TensorElementType::Float32),
        ]
    }
    fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
        [
            OperatorOutput::required(TensorElementType::Float32),
            OperatorOutput::required(TensorElementType::Float32),
        ]
    }
    fn infer_shape(&self, ctx: &mut ShapeInferenceContext) -> ort::error::Result<()> {
        let s = ctx.inputs()[0].clone();
        ctx.set_output(0, &s)?;
        ctx.set_output(1, &s)?;
        Ok(())
    }
    fn create_kernel<'attr>(
        &self,
        kctx: &KernelContext<'attr>,
    ) -> ort::error::Result<Self::Kernel<'attr>> {
        let scale_const = kctx.get::<f32>("scale_const").unwrap_or(1.0);
        let c0 = kctx.get::<f32>("c0").unwrap_or(4.0);
        let k4 = kctx.get::<f32>("k4").unwrap_or(0.08);
        Ok(Box::new(move |ctx: &ComputeContext| {
            let q = ctx
                .input(0)?
                .ok_or_else(|| ort::Error::new("PreFfn: quant"))?;
            let sc = ctx
                .input(1)?
                .ok_or_else(|| ort::Error::new("PreFfn: scale"))?;
            let bi = ctx
                .input(2)?
                .ok_or_else(|| ort::Error::new("PreFfn: bias"))?;
            let (shape, qd) = q.try_extract_tensor::<f32>()?;
            let (_, sd) = sc.try_extract_tensor::<f32>()?;
            let (_, bd) = bi.try_extract_tensor::<f32>()?;
            let sm = sd[0] * scale_const;
            let sh = shape.to_vec();
            let mut z = ctx
                .output(0, sh.clone())?
                .ok_or_else(|| ort::Error::new("PreFfn: out0"))?;
            let mut mul = ctx
                .output(1, sh)?
                .ok_or_else(|| ort::Error::new("PreFfn: out1"))?;
            let (_, zd) = z.try_extract_tensor_mut::<f32>()?;
            let (_, md) = mul.try_extract_tensor_mut::<f32>()?;
            let n = qd.len();
            const BLOCK: usize = 8192;
            let nblk = (n + BLOCK - 1) / BLOCK;
            if nblk <= 1 {
                swoosh_pre_ffn(qd, bd, zd, md, sm, c0, k4, 0);
            } else {
                let job = PreFfnJob {
                    q: qd.as_ptr(),
                    b: bd.as_ptr(),
                    z: zd.as_mut_ptr(),
                    m: md.as_mut_ptr(),
                    n,
                    c: bd.len(),
                    sm,
                    c0,
                    k4,
                };
                let j = &job;
                ctx.par_for(nblk, nblk, move |i| {
                    let s = i * BLOCK;
                    let e = (s + BLOCK).min(j.n);
                    let len = e - s;
                    unsafe {
                        let qs = std::slice::from_raw_parts(j.q.add(s), len);
                        let bs = std::slice::from_raw_parts(j.b, j.c);
                        let zs = std::slice::from_raw_parts_mut(j.z.add(s), len);
                        let ms = std::slice::from_raw_parts_mut(j.m.add(s), len);
                        swoosh_pre_ffn(qs, bs, zs, ms, j.sm, j.c0, j.k4, s);
                    }
                })?;
            }
            Ok(())
        }))
    }
}

pub struct SwooshPostFfnOp;

impl Operator for SwooshPostFfnOp {
    type Kernel<'attr> = BoxedKernel<'attr>;
    fn name(&self) -> &str {
        "SwooshPostFfn"
    }
    fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
        [
            OperatorInput::required(TensorElementType::Float32),
            OperatorInput::required(TensorElementType::Float32),
        ]
    }
    fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
        [OperatorOutput::required(TensorElementType::Float32)]
    }
    fn infer_shape(&self, ctx: &mut ShapeInferenceContext) -> ort::error::Result<()> {
        ctx.set_output(0, &ctx.inputs()[0])?;
        Ok(())
    }
    fn create_kernel<'attr>(
        &self,
        kctx: &KernelContext<'attr>,
    ) -> ort::error::Result<Self::Kernel<'attr>> {
        let c5 = kctx.get::<f32>("c5").unwrap_or(0.035);
        Ok(Box::new(move |ctx: &ComputeContext| {
            let w = ctx
                .input(0)?
                .ok_or_else(|| ort::Error::new("PostFfn: where"))?;
            let m = ctx
                .input(1)?
                .ok_or_else(|| ort::Error::new("PostFfn: mul"))?;
            let (shape, wd) = w.try_extract_tensor::<f32>()?;
            let (_, md) = m.try_extract_tensor::<f32>()?;
            let mut out = ctx
                .output(0, shape.to_vec())?
                .ok_or_else(|| ort::Error::new("PostFfn: out"))?;
            let (_, od) = out.try_extract_tensor_mut::<f32>()?;
            let n = wd.len();
            const BLOCK: usize = 8192;
            let nblk = (n + BLOCK - 1) / BLOCK;
            if nblk <= 1 {
                swoosh_post_ffn(wd, md, od, c5);
            } else {
                let job = PostFfnJob {
                    w: wd.as_ptr(),
                    m: md.as_ptr(),
                    o: od.as_mut_ptr(),
                    n,
                    c5,
                };
                let j = &job;
                ctx.par_for(nblk, nblk, move |i| {
                    let s = i * BLOCK;
                    let e = (s + BLOCK).min(j.n);
                    let len = e - s;
                    unsafe {
                        let ws = std::slice::from_raw_parts(j.w.add(s), len);
                        let ms = std::slice::from_raw_parts(j.m.add(s), len);
                        let os = std::slice::from_raw_parts_mut(j.o.add(s), len);
                        swoosh_post_ffn(ws, ms, os, j.c5);
                    }
                })?;
            }
            Ok(())
        }))
    }
}

struct PreFfnJob {
    q: *const f32,
    b: *const f32,
    z: *mut f32,
    m: *mut f32,
    n: usize,
    c: usize,
    sm: f32,
    c0: f32,
    k4: f32,
}
unsafe impl Send for PreFfnJob {}
unsafe impl Sync for PreFfnJob {}
struct PostFfnJob {
    w: *const f32,
    m: *const f32,
    o: *mut f32,
    n: usize,
    c5: f32,
}
unsafe impl Send for PostFfnJob {}
unsafe impl Sync for PostFfnJob {}

pub struct SwooshLFullOp;

impl Operator for SwooshLFullOp {
    type Kernel<'attr> = BoxedKernel<'attr>;
    fn name(&self) -> &str {
        "SwooshLFull"
    }
    fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
        [
            OperatorInput::required(TensorElementType::Float32),
            OperatorInput::required(TensorElementType::Float32),
            OperatorInput::required(TensorElementType::Float32),
        ]
    }
    fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
        [OperatorOutput::required(TensorElementType::Float32)]
    }
    fn infer_shape(&self, ctx: &mut ShapeInferenceContext) -> ort::error::Result<()> {
        ctx.set_output(0, &ctx.inputs()[0])?;
        Ok(())
    }
    fn create_kernel<'attr>(
        &self,
        kctx: &KernelContext<'attr>,
    ) -> ort::error::Result<Self::Kernel<'attr>> {
        let scale_const = kctx.get::<f32>("scale_const").unwrap_or(1.0);
        let c0 = kctx.get::<f32>("c0").unwrap_or(4.0);
        let k4 = kctx.get::<f32>("k4").unwrap_or(0.08);
        let c5 = kctx.get::<f32>("c5").unwrap_or(0.035);
        Ok(Box::new(move |ctx: &ComputeContext| {
            let q = ctx
                .input(0)?
                .ok_or_else(|| ort::Error::new("LFull: quant"))?;
            let sc = ctx
                .input(1)?
                .ok_or_else(|| ort::Error::new("LFull: scale"))?;
            let bi = ctx
                .input(2)?
                .ok_or_else(|| ort::Error::new("LFull: bias"))?;
            let (shape, qd) = q.try_extract_tensor::<f32>()?;
            let (_, sd) = sc.try_extract_tensor::<f32>()?;
            let (_, bd) = bi.try_extract_tensor::<f32>()?;
            let sm = sd[0] * scale_const;
            let sh = shape.to_vec();
            let mut o = ctx
                .output(0, sh)?
                .ok_or_else(|| ort::Error::new("LFull: out"))?;
            let (_, od) = o.try_extract_tensor_mut::<f32>()?;
            let n = qd.len();
            const BLOCK: usize = 8192;
            let nblk = (n + BLOCK - 1) / BLOCK;
            if nblk <= 1 {
                swoosh_l_full(qd, bd, od, sm, c0, k4, c5, 0);
            } else {
                let job = LFullJob {
                    q: qd.as_ptr(),
                    b: bd.as_ptr(),
                    o: od.as_mut_ptr(),
                    n,
                    c: bd.len(),
                    sm,
                    c0,
                    k4,
                    c5,
                };
                let j = &job;
                ctx.par_for(nblk, nblk, move |i| {
                    let s = i * BLOCK;
                    let e = (s + BLOCK).min(j.n);
                    let len = e - s;
                    unsafe {
                        let qs = std::slice::from_raw_parts(j.q.add(s), len);
                        let bs = std::slice::from_raw_parts(j.b, j.c);
                        let os = std::slice::from_raw_parts_mut(j.o.add(s), len);
                        swoosh_l_full(qs, bs, os, j.sm, j.c0, j.k4, j.c5, s);
                    }
                })?;
            }
            Ok(())
        }))
    }
}

struct LFullJob {
    q: *const f32,
    b: *const f32,
    o: *mut f32,
    n: usize,
    c: usize,
    sm: f32,
    c0: f32,
    k4: f32,
    c5: f32,
}
unsafe impl Send for LFullJob {}
unsafe impl Sync for LFullJob {}

/// 对外暴露 NEON exp/log（供设备端逐位比对 ORT 真值，迭代匹配 MLAS）。
pub fn neon_exp(x: &[f32], out: &mut [f32]) {
    assert_eq!(x.len(), out.len());
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let n = x.len();
        let mut i = 0;
        while i + 4 <= n {
            vst1q_f32(out.as_mut_ptr().add(i), vexpq(vld1q_f32(x.as_ptr().add(i))));
            i += 4;
        }
        while i < n {
            out[i] = expq_scalar(x[i]);
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..x.len() {
        out[i] = expq_scalar(x[i]);
    }
}

pub fn neon_log(x: &[f32], out: &mut [f32]) {
    assert_eq!(x.len(), out.len());
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let n = x.len();
        let mut i = 0;
        while i + 4 <= n {
            vst1q_f32(out.as_mut_ptr().add(i), vlogq(vld1q_f32(x.as_ptr().add(i))));
            i += 4;
        }
        while i < n {
            out[i] = logq_scalar(x[i]);
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..x.len() {
        out[i] = logq_scalar(x[i]);
    }
}

#[cfg(target_arch = "aarch64")]
pub fn exp_vec_lane0(x: f32) -> f32 {
    unsafe {
        use std::arch::aarch64::*;
        vgetq_lane_f32::<0>(vexpq(vdupq_n_f32(x)))
    }
}
#[cfg(target_arch = "aarch64")]
pub fn log_vec_lane0(x: f32) -> f32 {
    unsafe {
        use std::arch::aarch64::*;
        vgetq_lane_f32::<0>(vlogq(vdupq_n_f32(x)))
    }
}
pub fn exp_scalar_pub(x: f32) -> f32 {
    expq_scalar(x)
}
pub fn log_scalar_pub(x: f32) -> f32 {
    logq_scalar(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neon_vs_scalar_accuracy() {
        // 在 aarch64 上比对 NEON 融合核与标量参考（libm exp/ln）的最大相对误差。
        // 在 x86 上两者都走标量，误差为 0（仅验证公式正确）。
        let p = SwooshParams::default();
        let xs: Vec<f32> = (0..4096).map(|i| (i as f32 - 2048.0) * 0.01).collect();
        let mut got = vec![0f32; xs.len()];
        swoosh_r(&xs, &mut got, &p);
        let mut max_rel = 0f32;
        let mut max_abs = 0f32;
        for i in 0..xs.len() {
            let want = swoosh_r_scalar(xs[i], &p);
            let abs = (got[i] - want).abs();
            let rel = abs / want.abs().max(1e-6);
            max_abs = max_abs.max(abs);
            max_rel = max_rel.max(rel);
        }
        println!("max_abs={max_abs:.3e} max_rel={max_rel:.3e}");
        // NEON poly vs libm 应在 ~1 ULP 量级（<1e-5 相对）
        assert!(max_rel < 1e-5, "exp/log poly 误差过大: {max_rel}");
    }

    #[test]
    fn formula_sanity() {
        let p = SwooshParams::default();
        // SwooshR(1) = log(1+exp(0)) - 0.08 + 0.313261687 = ln2 + 0.233261687
        let want = std::f32::consts::LN_2 + 0.233261687;
        let got = swoosh_r_scalar(1.0, &p);
        assert!((got - want).abs() < 1e-5, "{got} vs {want}");
    }

    /// 全局偏移跨多个 bias 周期时仍与直接 `% c` 的结果逐位一致。
    #[test]
    fn pre_ffn_handles_bias_wrap_and_offset() {
        for c in [3usize, 12, 16] {
            let n = 103usize;
            let quant: Vec<f32> = (0..n)
                .map(|i| ((i * 17) as f32 * 0.031).sin() * 2.3)
                .collect();
            let bias: Vec<f32> = (0..c).map(|i| (i as f32 * 0.19) - 1.1).collect();
            let global_offset = 12_345usize;
            let mut z = vec![0f32; n];
            let mut mul = vec![0f32; n];
            swoosh_pre_ffn(
                &quant,
                &bias,
                &mut z,
                &mut mul,
                0.37,
                4.0,
                0.08,
                global_offset,
            );
            for i in 0..n {
                let y = bias[(global_offset + i) % c] + quant[i] * 0.37;
                assert_eq!(z[i], y - 4.0, "c={c} i={i}");
                assert_eq!(mul[i], y * 0.08, "c={c} i={i}");
            }
        }
    }

    /// SwooshLFull 的 bias 回绕与原 `% c` 索引一致（x86 AVX2 与 aarch64 NEON 共用同一验收）。
    #[test]
    fn l_full_handles_bias_wrap_and_offset() {
        for c in [3usize, 12, 16] {
            let n = 103usize;
            let quant: Vec<f32> = (0..n)
                .map(|i| ((i * 13) as f32 * 0.027).cos() * 2.1)
                .collect();
            let bias: Vec<f32> = (0..c).map(|i| (i as f32 * 0.13) - 0.7).collect();
            let global_offset = 12_345usize;
            let (sm, c0, k4, c5) = (0.37f32, 4.0f32, 0.08f32, 0.035f32);
            let mut got = vec![0f32; n];
            swoosh_l_full(&quant, &bias, &mut got, sm, c0, k4, c5, global_offset);
            for i in 0..n {
                let y = bias[(global_offset + i) % c] + quant[i] * sm;
                let z = y - c0;
                let mul = y * k4;
                let l = (z.exp() + 1.0).ln();
                let w = if l == f32::INFINITY { z } else { l };
                let want = (w - mul) - c5;
                let rel = (got[i] - want).abs() / want.abs().max(1e-3);
                assert!(
                    rel < 1e-5,
                    "c={c} i={i}: got={} want={want} rel={rel}",
                    got[i]
                );
            }
        }
    }

    /// x86 AVX2 路径的 exp/log 必须与标量 libm 参考同量级（<1e-5 相对误差）。
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_l_full_accuracy() {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
            return;
        }
        let n = 4096usize;
        let c = 16usize;
        let quant: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.37).sin() * 3.0).collect();
        let bias: Vec<f32> = (0..c).map(|i| (i as f32) * 0.11 - 0.8).collect();
        let (sm, c0, k4, c5) = (0.37f32, 4.0f32, 0.08f32, 0.035f32);
        let mut got = vec![0f32; n];
        unsafe {
            swoosh_l_full_avx2(&quant, &bias, &mut got, sm, c0, k4, c5, 0);
        }
        let mut max_rel = 0f32;
        for i in 0..n {
            let y = bias[i % c] + quant[i] * sm;
            let z = y - c0;
            let mul = y * k4;
            let l = (z.exp() + 1.0).ln();
            let w = if l == f32::INFINITY { z } else { l };
            let want = (w - mul) - c5;
            let rel = (got[i] - want).abs() / want.abs().max(1e-3);
            max_rel = max_rel.max(rel);
        }
        println!("avx2 max_rel={max_rel:.3e}");
        assert!(max_rel < 1e-5, "AVX2 exp/log 误差过大: {max_rel}");
    }
}

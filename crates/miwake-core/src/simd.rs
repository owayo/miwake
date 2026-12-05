//! SIMD の水準。最初の呼び出しで CPU を調べ、`MIWAKE_SIMD` か [`set_level`] で下げられる。

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::{Error, Result};

/// カーネルが使う命令の水準。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum SimdLevel {
    /// スカラ。仕様の基準。
    Scalar = 1,
    /// x86-64 の SSE4.2。
    Sse42 = 2,
    /// x86-64 の AVX2 と FMA。
    Avx2 = 3,
    /// x86-64 の AVX-512 (F、BW、VL、VNNI、VBMI)。
    Avx512 = 4,
    /// aarch64 の NEON。
    Neon = 5,
    /// aarch64 の NEON と DotProd。
    NeonDot = 6,
}

impl SimdLevel {
    /// 名前。
    pub const fn name(self) -> &'static str {
        match self {
            SimdLevel::Scalar => "scalar",
            SimdLevel::Sse42 => "sse4.2",
            SimdLevel::Avx2 => "avx2",
            SimdLevel::Avx512 => "avx512",
            SimdLevel::Neon => "neon",
            SimdLevel::NeonDot => "neon+dotprod",
        }
    }

    /// 名前から作る。
    pub fn parse(name: &str) -> Result<SimdLevel> {
        match name.trim().to_ascii_lowercase().as_str() {
            "scalar" | "none" => Ok(SimdLevel::Scalar),
            "sse4.2" | "sse42" => Ok(SimdLevel::Sse42),
            "avx2" => Ok(SimdLevel::Avx2),
            "avx512" | "avx-512" => Ok(SimdLevel::Avx512),
            "neon" => Ok(SimdLevel::Neon),
            "neon+dotprod" | "dotprod" => Ok(SimdLevel::NeonDot),
            other => Err(Error::invalid(format!("unknown SIMD level {other:?}"))),
        }
    }

    fn from_u8(v: u8) -> SimdLevel {
        match v {
            2 => SimdLevel::Sse42,
            3 => SimdLevel::Avx2,
            4 => SimdLevel::Avx512,
            5 => SimdLevel::Neon,
            6 => SimdLevel::NeonDot,
            _ => SimdLevel::Scalar,
        }
    }

    /// `self` の命令が `cpu` の水準で使えるかどうか。
    fn supported_on(self, cpu: SimdLevel) -> bool {
        match self {
            SimdLevel::Scalar => true,
            SimdLevel::Sse42 | SimdLevel::Avx2 | SimdLevel::Avx512 => {
                matches!(cpu, SimdLevel::Sse42 | SimdLevel::Avx2 | SimdLevel::Avx512) && self <= cpu
            }
            SimdLevel::Neon | SimdLevel::NeonDot => {
                matches!(cpu, SimdLevel::Neon | SimdLevel::NeonDot) && self <= cpu
            }
        }
    }
}

/// CPU が対応する最も高い水準。
pub fn detected() -> SimdLevel {
    static DETECTED: OnceLock<SimdLevel> = OnceLock::new();
    *DETECTED.get_or_init(detect)
}

#[cfg(target_arch = "x86_64")]
fn detect() -> SimdLevel {
    if is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512vnni")
        && is_x86_feature_detected!("avx512vbmi")
        && is_x86_feature_detected!("fma")
    {
        SimdLevel::Avx512
    } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        SimdLevel::Avx2
    } else if is_x86_feature_detected!("sse4.2") {
        SimdLevel::Sse42
    } else {
        SimdLevel::Scalar
    }
}

#[cfg(target_arch = "aarch64")]
fn detect() -> SimdLevel {
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        SimdLevel::NeonDot
    } else {
        SimdLevel::Neon
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn detect() -> SimdLevel {
    SimdLevel::Scalar
}

static OVERRIDE: AtomicU8 = AtomicU8::new(0);

fn env_level() -> Option<SimdLevel> {
    static ENV: OnceLock<Option<SimdLevel>> = OnceLock::new();
    *ENV.get_or_init(|| {
        let v = std::env::var("MIWAKE_SIMD").ok()?;
        SimdLevel::parse(&v)
            .ok()
            .filter(|l| l.supported_on(detected()))
    })
}

/// カーネルが使う水準。CPU が対応する水準を超えることはない。
pub fn level() -> SimdLevel {
    match OVERRIDE.load(Ordering::Relaxed) {
        0 => env_level().unwrap_or_else(detected),
        v => SimdLevel::from_u8(v),
    }
}

/// 水準を固定する。`None` で自動に戻す。CPU が対応しない水準はエラーにする。
///
/// 全水準の試験を 1 台で回すためのもの。実行中の処理には効かない。
pub fn set_level(level: Option<SimdLevel>) -> Result<SimdLevel> {
    match level {
        None => {
            OVERRIDE.store(0, Ordering::Relaxed);
            Ok(self::level())
        }
        Some(l) if l.supported_on(detected()) => {
            OVERRIDE.store(l as u8, Ordering::Relaxed);
            Ok(l)
        }
        Some(l) => Err(Error::invalid(format!(
            "SIMD level {} is not supported on this CPU (detected {})",
            l.name(),
            detected().name()
        ))),
    }
}

/// この CPU で選べる水準の一覧 (低い順)。
pub fn available() -> Vec<SimdLevel> {
    [
        SimdLevel::Scalar,
        SimdLevel::Sse42,
        SimdLevel::Avx2,
        SimdLevel::Avx512,
        SimdLevel::Neon,
        SimdLevel::NeonDot,
    ]
    .into_iter()
    .filter(|l| l.supported_on(detected()))
    .collect()
}

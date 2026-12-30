use crate::error;
use anyhow::Result;

#[derive(Debug)]
pub struct Audio {
    pub sample_rate: u32,
    pub samples: Vec<f32>,
}

pub fn read_wav_16k_mono(path: &str) -> Result<Audio> {
    // 打不开 = 文件系统问题（不存在/权限/不是 wav 容器），宿主该提示换文件而不是重试。
    let mut reader =
        hound::WavReader::open(path).map_err(|e| error::io(format!("open wav {path}: {e}")))?;
    let spec = reader.spec();
    if spec.channels != 1 {
        return Err(error::audio(format!(
            "只支持单声道，当前 {} 声道: {path}",
            spec.channels
        )));
    }
    if spec.sample_rate != 16000 {
        return Err(error::audio(format!(
            "只支持 16k 采样率，当前 {}: {path}",
            spec.sample_rate
        )));
    }
    let samples: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| error::audio(format!("读 wav 采样失败 (f32, {path}): {e}")))?,
        (hound::SampleFormat::Int, 16) => reader
            .samples::<i16>()
            .map(|s| s.map(|v| v as f32 / 32768.0))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| error::audio(format!("读 wav 采样失败 (i16, {path}): {e}")))?,
        (hound::SampleFormat::Int, 24) => {
            let scale = 1.0f32 / 8_388_608.0;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 * scale))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| error::audio(format!("读 wav 采样失败 (i24, {path}): {e}")))?
        }
        (hound::SampleFormat::Int, 32) => {
            let scale = 1.0f32 / 2_147_483_648.0;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 * scale))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| error::audio(format!("读 wav 采样失败 (i32, {path}): {e}")))?
        }
        (fmt, bits) => {
            return Err(error::audio(format!(
                "不支持的 wav 格式: {fmt:?}/{bits}bit: {path}"
            )))
        }
    };
    Ok(Audio {
        sample_rate: spec.sample_rate,
        samples,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::{XasrError, CODE_AUDIO};

    fn wav_header(data_size: u32) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"RIFF");
        b.extend_from_slice(&(36 + data_size).to_le_bytes());
        b.extend_from_slice(b"WAVE");
        b.extend_from_slice(b"fmt ");
        b.extend_from_slice(&16u32.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes()); // PCM
        b.extend_from_slice(&1u16.to_le_bytes()); // mono
        b.extend_from_slice(&16000u32.to_le_bytes());
        b.extend_from_slice(&32000u32.to_le_bytes());
        b.extend_from_slice(&2u16.to_le_bytes());
        b.extend_from_slice(&16u16.to_le_bytes());
        b.extend_from_slice(b"data");
        b.extend_from_slice(&data_size.to_le_bytes());
        b
    }

    #[test]
    fn truncated_wav_samples_are_audio_error() {
        let mut raw = wav_header(64);
        raw.extend_from_slice(&[0u8; 4]); // 声明 32 个 i16 采样，实际只给 2 个
        let path =
            std::env::temp_dir().join(format!("xasr_wav_trunc_{}.wav", std::process::id()));
        std::fs::write(&path, &raw).unwrap();
        let res = read_wav_16k_mono(path.to_str().unwrap());
        let _ = std::fs::remove_file(&path);
        let err = match res {
            Ok(_) => panic!("截断的 wav 应读取失败"),
            Err(e) => e,
        };
        assert_eq!(XasrError::code_of(&err), CODE_AUDIO, "err={err:#}");
    }
}

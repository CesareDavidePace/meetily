// speaker/embedder.rs
//
// Speaker-embedding model (WeSpeaker ResNet34, ONNX) and its on-disk lifecycle.
// The model turns a speech segment into a 256-dim L2-normalised voice print;
// cosine similarity between prints says whether two segments share a speaker.

use super::fbank::{subtract_mean, Fbank, NUM_BINS, SAMPLE_RATE};
use anyhow::{anyhow, Context, Result};
use log::{info, warn};
use ndarray::Array3;
use once_cell::sync::Lazy;
use ort::inputs;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter, Manager, Runtime};

pub const MODEL_FILE: &str = "wespeaker_en_voxceleb_resnet34_LM.onnx";
pub const MODEL_URL: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx";
const MODEL_SHA256: &str = "ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b";
pub const MODEL_SIZE_BYTES: u64 = 26_530_589;

/// Shorter segments give unreliable voice prints.
pub const MIN_EMBED_SAMPLES: usize = SAMPLE_RATE; // 1.0s
/// Longer segments are truncated to bound inference cost.
const MAX_EMBED_SAMPLES: usize = SAMPLE_RATE * 20;

pub struct SpeakerEmbedder {
    session: Session,
    fbank: Fbank,
    input_name: String,
}

impl SpeakerEmbedder {
    pub fn load(path: &Path) -> Result<Self> {
        let session = Session::builder()?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_intra_threads(2)?
            .commit_from_file(path)?;
        let input_name = session
            .inputs
            .first()
            .map(|i| i.name.clone())
            .ok_or_else(|| anyhow!("speaker model has no inputs"))?;
        Ok(Self { session, fbank: Fbank::new(), input_name })
    }

    /// Voice print for 16kHz mono speech, or None when the clip is too short.
    pub fn embed(&mut self, samples: &[f32]) -> Result<Option<Vec<f32>>> {
        if samples.len() < MIN_EMBED_SAMPLES {
            return Ok(None);
        }
        let samples = if samples.len() > MAX_EMBED_SAMPLES {
            let start = (samples.len() - MAX_EMBED_SAMPLES) / 2;
            &samples[start..start + MAX_EMBED_SAMPLES]
        } else {
            samples
        };
        let mut feats = self.fbank.compute(samples);
        subtract_mean(&mut feats, NUM_BINS);
        let frames = feats.len() / NUM_BINS;
        let array = Array3::from_shape_vec((1, frames, NUM_BINS), feats)?;

        let outputs = self.session.run(inputs![
            self.input_name.as_str() => TensorRef::from_array_view(array.view())?,
        ])?;
        let embedding: Vec<f32> = outputs[0]
            .try_extract_array::<f32>()?
            .iter()
            .copied()
            .collect();
        Ok(normalize(embedding))
    }
}

pub fn normalize(mut v: Vec<f32>) -> Option<Vec<f32>> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if !norm.is_finite() || norm < 1e-6 {
        return None;
    }
    v.iter_mut().for_each(|x| *x /= norm);
    Some(v)
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub type SharedEmbedder = Arc<Mutex<SpeakerEmbedder>>;

static EMBEDDER: Lazy<Mutex<Option<SharedEmbedder>>> = Lazy::new(|| Mutex::new(None));

pub fn model_path<R: Runtime>(app: &AppHandle<R>) -> Result<PathBuf> {
    let dir = app
        .path()
        .app_data_dir()
        .context("app data dir unavailable")?
        .join("models")
        .join("speaker");
    Ok(dir.join(MODEL_FILE))
}

pub fn is_model_downloaded<R: Runtime>(app: &AppHandle<R>) -> bool {
    model_path(app).map(|p| p.exists()).unwrap_or(false)
}

/// Loaded embedder, loading it on first use. None when the model is not
/// downloaded or cannot be loaded; speaker identification is then skipped.
pub fn get_embedder<R: Runtime>(app: &AppHandle<R>) -> Option<SharedEmbedder> {
    let mut guard = EMBEDDER.lock().ok()?;
    if let Some(embedder) = guard.as_ref() {
        return Some(embedder.clone());
    }
    let path = model_path(app).ok()?;
    if !path.exists() {
        return None;
    }
    match SpeakerEmbedder::load(&path) {
        Ok(embedder) => {
            info!("Speaker embedding model loaded");
            let shared = Arc::new(Mutex::new(embedder));
            *guard = Some(shared.clone());
            Some(shared)
        }
        Err(e) => {
            warn!("Speaker embedding model failed to load: {}", e);
            None
        }
    }
}

pub fn unload_embedder() {
    if let Ok(mut guard) = EMBEDDER.lock() {
        *guard = None;
    }
}

/// Run embedding off the async runtime.
pub async fn embed_blocking(embedder: SharedEmbedder, samples: Vec<f32>) -> Option<Vec<f32>> {
    tokio::task::spawn_blocking(move || {
        let mut embedder = embedder.lock().ok()?;
        match embedder.embed(&samples) {
            Ok(v) => v,
            Err(e) => {
                warn!("Speaker embedding failed: {}", e);
                None
            }
        }
    })
    .await
    .ok()
    .flatten()
}

pub async fn download_model<R: Runtime>(app: &AppHandle<R>) -> Result<()> {
    use futures_util::StreamExt;
    use tokio::io::AsyncWriteExt;

    let path = model_path(app)?;
    if path.exists() {
        return Ok(());
    }
    let dir = path.parent().context("invalid model path")?;
    tokio::fs::create_dir_all(dir).await?;
    let part = path.with_extension("onnx.part");

    let response = reqwest::Client::new()
        .get(MODEL_URL)
        .send()
        .await?
        .error_for_status()?;
    let total = response.content_length().unwrap_or(MODEL_SIZE_BYTES);
    let mut file = tokio::fs::File::create(&part).await?;
    let mut hasher = Sha256::new();
    let mut downloaded: u64 = 0;
    let mut last_percent = u64::MAX;
    let mut stream = response.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        hasher.update(&chunk);
        file.write_all(&chunk).await?;
        downloaded += chunk.len() as u64;
        let percent = downloaded * 100 / total.max(1);
        if percent != last_percent {
            last_percent = percent;
            let _ = app.emit(
                "speaker-model-download-progress",
                serde_json::json!({ "downloaded": downloaded, "total": total, "percent": percent }),
            );
        }
    }
    file.flush().await?;
    drop(file);

    let digest = format!("{:x}", hasher.finalize());
    if digest != MODEL_SHA256 {
        let _ = tokio::fs::remove_file(&part).await;
        return Err(anyhow!("Downloaded voice model is corrupted (checksum mismatch)"));
    }
    tokio::fs::rename(&part, &path).await?;
    info!("Speaker embedding model downloaded");
    Ok(())
}

pub async fn delete_model<R: Runtime>(app: &AppHandle<R>) -> Result<()> {
    unload_embedder();
    let path = model_path(app)?;
    if path.exists() {
        tokio::fs::remove_file(path).await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_produces_unit_vectors() {
        let v = normalize(vec![3.0, 4.0]).unwrap();
        assert!((cosine(&v, &v) - 1.0).abs() < 1e-6);
        assert!(normalize(vec![0.0, 0.0]).is_none());
    }

    /// Calibration aid: SPEAKER_MODEL_PATH=<onnx> SPEAKER_TEST_AUDIO=<file>
    /// SPEAKER_TEST_SEGMENTS="start-end,start-end" prints the pairwise similarity
    /// of the segments' voice prints.
    #[test]
    #[ignore]
    fn print_segment_similarities() {
        let model = std::env::var("SPEAKER_MODEL_PATH").expect("SPEAKER_MODEL_PATH");
        let audio = std::env::var("SPEAKER_TEST_AUDIO").expect("SPEAKER_TEST_AUDIO");
        let segments = std::env::var("SPEAKER_TEST_SEGMENTS").expect("SPEAKER_TEST_SEGMENTS");
        let mut embedder = SpeakerEmbedder::load(Path::new(&model)).unwrap();
        let decoded = crate::audio::decoder::decode_audio_file(Path::new(&audio)).unwrap();
        let samples = super::super::session::to_mono_16k(decoded.samples, decoded.sample_rate, decoded.channels);
        let embs: Vec<(String, Vec<f32>)> = segments
            .split(',')
            .filter_map(|seg| {
                let (a, b) = seg.split_once('-')?;
                let (a, b): (f64, f64) = (a.parse().ok()?, b.parse().ok()?);
                let from = ((a * 16_000.0) as usize).min(samples.len());
                let to = ((b * 16_000.0) as usize).clamp(from, samples.len());
                Some((seg.to_string(), embedder.embed(&samples[from..to]).unwrap()?))
            })
            .collect();
        for (label, a) in &embs {
            let row: Vec<String> = embs.iter().map(|(_, b)| format!("{:5.2}", cosine(a, b))).collect();
            eprintln!("{label:>12}: {}", row.join(" "));
        }
    }

    /// Run with SPEAKER_MODEL_PATH=<onnx> and SPEAKER_TEST_WAVS=<a1.wav,a2.wav,b1.wav>
    /// (16kHz mono 16-bit): a1/a2 share a speaker, b1 is someone else.
    #[test]
    #[ignore]
    fn real_model_separates_speakers() {
        let model = std::env::var("SPEAKER_MODEL_PATH").expect("SPEAKER_MODEL_PATH");
        let wavs = std::env::var("SPEAKER_TEST_WAVS").expect("SPEAKER_TEST_WAVS");
        let mut embedder = SpeakerEmbedder::load(Path::new(&model)).unwrap();
        let embs: Vec<Vec<f32>> = wavs
            .split(',')
            .map(|p| {
                let audio = crate::audio::decoder::decode_audio_file(Path::new(p)).unwrap();
                assert_eq!((audio.sample_rate, audio.channels), (16_000, 1));
                embedder.embed(&audio.samples).unwrap().unwrap()
            })
            .collect();
        for (i, a) in embs.iter().enumerate() {
            let row: Vec<String> = embs.iter().map(|b| format!("{:.2}", cosine(a, b))).collect();
            eprintln!("{i}: {}", row.join(" "));
        }
        let same = cosine(&embs[0], &embs[1]);
        let diff = cosine(&embs[0], &embs[2]);
        eprintln!("same={same:.3} diff={diff:.3}");
        assert!(same > diff + 0.15, "same={same} diff={diff}");
    }
}

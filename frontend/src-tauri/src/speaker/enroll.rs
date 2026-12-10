// speaker/enroll.rs
//
// Voice enrollment: record the user reading a short text from the microphone
// and save the result as their own voice profile ("this is me"), so they are
// recognised from the first meeting.

use super::embedder::{get_embedder, normalize, SpeakerEmbedder};
use super::repository::SpeakerRepository;
use crate::state::AppState;
use anyhow::{anyhow, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use log::info;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager, Runtime};

/// Speech needed for a dependable voice print.
const MIN_SPEECH_S: f64 = 6.0;
/// Voice prints are averaged over windows of this length.
const WINDOW_S: f64 = 4.0;
const MAX_RECORD_S: u64 = 30;

static ENROLLING: AtomicBool = AtomicBool::new(false);

fn pick_input_device(preferred: Option<&str>) -> Result<cpal::Device> {
    let host = cpal::default_host();
    if let Some(name) = preferred {
        if let Ok(mut devices) = host.input_devices() {
            if let Some(device) = devices.find(|d| d.name().ok().as_deref() == Some(name)) {
                return Ok(device);
            }
        }
    }
    host.default_input_device().ok_or_else(|| anyhow!("No microphone found"))
}

/// Capture mono audio from the microphone for `seconds`, reporting the input
/// level so the UI can show the user is being heard.
fn record_microphone<R: Runtime>(app: &AppHandle<R>, preferred: Option<String>, seconds: u64) -> Result<(Vec<f32>, u32)> {
    let device = pick_input_device(preferred.as_deref())?;
    let config = device.default_input_config().context("Microphone configuration unavailable")?;
    let sample_rate = config.sample_rate().0;
    let channels = config.channels() as usize;
    let samples: Arc<Mutex<Vec<f32>>> = Arc::new(Mutex::new(Vec::new()));
    let level: Arc<Mutex<f32>> = Arc::new(Mutex::new(0.0));

    let push = {
        let samples = samples.clone();
        let level = level.clone();
        move |frame_iter: &mut dyn Iterator<Item = f32>| {
            let mono: Vec<f32> = {
                let all: Vec<f32> = frame_iter.collect();
                all.chunks(channels.max(1))
                    .map(|f| f.iter().sum::<f32>() / f.len() as f32)
                    .collect()
            };
            if mono.is_empty() {
                return;
            }
            let rms = (mono.iter().map(|x| x * x).sum::<f32>() / mono.len() as f32).sqrt();
            if let Ok(mut l) = level.lock() {
                *l = l.max(rms);
            }
            if let Ok(mut s) = samples.lock() {
                s.extend_from_slice(&mono);
            }
        }
    };

    let err_fn = |e| log::warn!("Voice enrollment stream error: {}", e);
    let stream_config: cpal::StreamConfig = config.clone().into();
    let stream = match config.sample_format() {
        cpal::SampleFormat::F32 => {
            device.build_input_stream(&stream_config, move |data: &[f32], _| push(&mut data.iter().copied()), err_fn, None)?
        }
        cpal::SampleFormat::I16 => {
            device.build_input_stream(
                &stream_config,
                move |data: &[i16], _| push(&mut data.iter().map(|s| *s as f32 / 32768.0)),
                err_fn,
                None,
            )?
        }
        cpal::SampleFormat::I32 => {
            device.build_input_stream(
                &stream_config,
                move |data: &[i32], _| push(&mut data.iter().map(|s| *s as f32 / 2_147_483_648.0)),
                err_fn,
                None,
            )?
        }
        other => return Err(anyhow!("Unsupported microphone format: {:?}", other)),
    };
    stream.play()?;

    let started = Instant::now();
    let total = Duration::from_secs(seconds);
    while started.elapsed() < total {
        std::thread::sleep(Duration::from_millis(100));
        let peak = level.lock().map(|mut l| std::mem::replace(&mut *l, 0.0)).unwrap_or(0.0);
        let _ = app.emit(
            "speaker-enroll-progress",
            serde_json::json!({
                "elapsed": started.elapsed().as_secs_f64().min(seconds as f64),
                "total": seconds,
                "level": (peak * 4.0).min(1.0),
            }),
        );
    }
    drop(stream);
    let samples = samples.lock().map(|s| s.clone()).unwrap_or_default();
    Ok((samples, sample_rate))
}

/// Average voice print over fixed windows of the user's speech.
fn voice_print(embedder: &mut SpeakerEmbedder, speech_16k: &[f32]) -> Result<Vec<f32>> {
    let window = (WINDOW_S * 16_000.0) as usize;
    let mut sum: Vec<f32> = Vec::new();
    let mut count = 0;
    for chunk in speech_16k.chunks(window).filter(|c| c.len() >= window / 2) {
        if let Some(e) = embedder.embed(chunk)? {
            if sum.is_empty() {
                sum = vec![0.0; e.len()];
            }
            sum.iter_mut().zip(&e).for_each(|(s, v)| *s += v);
            count += 1;
        }
    }
    if count == 0 {
        return Err(anyhow!("Could not analyse your voice; please try again"));
    }
    normalize(sum).ok_or_else(|| anyhow!("Could not analyse your voice; please try again"))
}

/// Record the user's voice and save it as their profile. Returns the profile id.
pub async fn enroll_self<R: Runtime>(app: &AppHandle<R>, name: Option<String>, seconds: u64) -> Result<String> {
    if crate::audio::recording_commands::is_recording().await {
        return Err(anyhow!("Stop the recording before setting up your voice"));
    }
    if ENROLLING.swap(true, Ordering::SeqCst) {
        return Err(anyhow!("Voice setup is already running"));
    }
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            ENROLLING.store(false, Ordering::SeqCst);
        }
    }
    let _reset = Reset;

    let embedder = get_embedder(app).ok_or_else(|| anyhow!("Download the voice model first"))?;
    let pool = app
        .try_state::<AppState>()
        .map(|s| s.db_manager.pool().clone())
        .ok_or_else(|| anyhow!("Database not ready"))?;
    let preferred = crate::audio::recording_preferences::load_recording_preferences(app)
        .await
        .ok()
        .and_then(|p| p.preferred_mic_device);

    let seconds = seconds.clamp(8, MAX_RECORD_S);
    let app_clone = app.clone();
    let (samples, sample_rate) =
        tokio::task::spawn_blocking(move || record_microphone(&app_clone, preferred, seconds)).await??;

    let centroid = tokio::task::spawn_blocking(move || -> Result<Vec<f32>> {
        let audio_16k = if sample_rate == 16_000 {
            samples
        } else {
            crate::audio::audio_processing::resample_audio(&samples, sample_rate, 16_000)
        };
        let speech = crate::audio::vad::extract_speech_16k(&audio_16k)?;
        let speech_s = speech.len() as f64 / 16_000.0;
        if speech_s < MIN_SPEECH_S {
            return Err(anyhow!(
                "Only {:.0} seconds of speech were heard. Read the text aloud, close to the microphone, and try again.",
                speech_s
            ));
        }
        let mut embedder = embedder.lock().map_err(|_| anyhow!("Voice model unavailable"))?;
        voice_print(&mut embedder, &speech)
    })
    .await??;

    let name = name.as_deref().map(str::trim).filter(|n| !n.is_empty());
    let id = SpeakerRepository::save_self_voice(&pool, &centroid, name).await?;
    info!("Voice enrollment complete");
    Ok(id)
}

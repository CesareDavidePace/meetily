// speaker/session.rs
//
// Speaker attribution during a live recording, and the offline pass that
// (re)identifies speakers of a saved meeting from its recording.

use super::embedder::{embed_blocking, get_embedder, SharedEmbedder, MIN_EMBED_SAMPLES};
use super::repository::{MeetingSpeaker, SpeakerRepository};
use super::tracker::{Assignment, OfflineSegment, Source, SpeakerTracker};
use crate::state::AppState;
use anyhow::{anyhow, Context, Result};
use log::{info, warn};
use sqlx::SqlitePool;
use std::path::Path;
use tauri::{AppHandle, Emitter, Manager, Runtime};

fn pool<R: Runtime>(app: &AppHandle<R>) -> Option<SqlitePool> {
    app.try_state::<AppState>().map(|s| s.db_manager.pool().clone())
}

/// Per-recording speaker identification. Without a downloaded voice model it
/// does nothing and transcripts carry only their audio source (mic/system).
pub struct LiveSpeakerSession {
    embedder: Option<SharedEmbedder>,
    tracker: SpeakerTracker,
    pool: Option<SqlitePool>,
    embedded: u64,
}

impl LiveSpeakerSession {
    pub async fn start<R: Runtime>(app: &AppHandle<R>) -> Self {
        let pool = pool(app);
        let embedder = get_embedder(app);
        let known = match (&embedder, &pool) {
            (Some(_), Some(pool)) => SpeakerRepository::load_known(
                pool,
                super::preferences::load(app).recognise_unnamed_voices,
                None,
            )
            .await
            .unwrap_or_else(|e| {
                warn!("Could not load voice profiles: {}", e);
                Vec::new()
            }),
            _ => Vec::new(),
        };
        info!(
            "Speaker identification {} (known_profiles={})",
            if embedder.is_some() { "enabled" } else { "disabled: voice model not downloaded" },
            known.len()
        );
        Self { embedder, tracker: SpeakerTracker::new(known), pool, embedded: 0 }
    }

    pub fn is_enabled(&self) -> bool {
        self.embedder.is_some()
    }

    pub fn embedder(&self) -> Option<SharedEmbedder> {
        self.embedder.clone()
    }

    pub async fn attribute(&mut self, samples: Option<Vec<f32>>, source: Source, start: f64, end: f64) -> Option<Assignment> {
        let embedder = self.embedder.clone()?;
        let embedding = match samples {
            Some(s) if s.len() >= MIN_EMBED_SAMPLES => embed_blocking(embedder, s).await,
            _ => None,
        };
        if embedding.is_some() {
            self.embedded += 1;
        }
        self.tracker.assign(embedding.as_deref(), source, start, end)
    }

    /// Save new and updated voice profiles so later meetings recognise them.
    pub async fn finish(self) {
        let (Some(_), Some(pool)) = (self.embedder, self.pool) else { return };
        let updates = self.tracker.profile_updates();
        match SpeakerRepository::apply_updates(&pool, &updates).await {
            Ok(()) => info!("Speaker identification finished; embedded_segments={} profiles_saved={}", self.embedded, updates.len()),
            Err(e) => warn!("Failed to save voice profiles: {}", e),
        }
    }
}

pub(crate) fn to_mono_16k(samples: Vec<f32>, sample_rate: u32, channels: u16) -> Vec<f32> {
    let mono = if channels > 1 {
        samples
            .chunks(channels as usize)
            .map(|frame| frame.iter().sum::<f32>() / frame.len() as f32)
            .collect()
    } else {
        samples
    };
    if sample_rate == 16_000 {
        mono
    } else {
        crate::audio::audio_processing::resample_audio(&mono, sample_rate, 16_000)
    }
}

/// Identify the speakers of a saved meeting from its recording, matching them
/// against the saved voice profiles. Replaces the meeting's speaker attribution.
pub async fn identify_meeting<R: Runtime>(app: &AppHandle<R>, meeting_id: &str) -> Result<Vec<MeetingSpeaker>> {
    let pool = pool(app).ok_or_else(|| anyhow!("Database not ready"))?;
    let embedder = get_embedder(app).ok_or_else(|| anyhow!("Download the voice model first"))?;

    let audio_path = meeting_audio_path(&pool, meeting_id).await?;

    let emit = |percent: u32| {
        let _ = app.emit(
            "speaker-identification-progress",
            serde_json::json!({ "meeting_id": meeting_id, "percent": percent }),
        );
    };
    emit(0);

    let audio = decoded_meeting_audio(meeting_id, &audio_path).await?;
    emit(10);

    let segments = SpeakerRepository::meeting_segments(&pool, meeting_id).await?;
    if segments.is_empty() {
        return Ok(Vec::new());
    }
    let include_unnamed = super::preferences::load(app).recognise_unnamed_voices;
    let known = SpeakerRepository::load_known(&pool, include_unnamed, Some(meeting_id)).await?;
    let mut tracker = SpeakerTracker::new(known);

    let total = segments.len();
    let mut offline = Vec::with_capacity(total);
    for (i, (_, start, end, source)) in segments.iter().enumerate() {
        let from = ((start * 16_000.0) as usize).min(audio.len());
        let to = ((end * 16_000.0) as usize).clamp(from, audio.len());
        let slice = audio[from..to].to_vec();
        let embedding = if slice.len() >= MIN_EMBED_SAMPLES {
            embed_blocking(embedder.clone(), slice).await
        } else {
            None
        };
        let source = match source.as_deref() {
            Some("mic") => Source::Mic,
            Some("system") => Source::System,
            _ => Source::Unknown,
        };
        offline.push(OfflineSegment { start: *start, end: *end, source, embedding });
        if i % 10 == 0 {
            emit(10 + (i * 85 / total) as u32);
        }
    }

    let assignments: Vec<(String, Option<String>)> = segments
        .iter()
        .zip(tracker.identify_offline(&offline))
        .map(|((id, ..), speaker)| (id.clone(), speaker.map(|a| a.speaker_id)))
        .collect();

    let new_profiles: Vec<_> = tracker.profile_updates().into_iter().filter(|u| u.is_new).collect();
    SpeakerRepository::apply_updates(&pool, &new_profiles).await?;
    SpeakerRepository::assign_segments(&pool, &assignments).await?;
    SpeakerRepository::prune_unreferenced_unnamed(&pool).await?;
    emit(100);
    info!("Offline speaker identification done; segments={} new_profiles={}", total, new_profiles.len());
    Ok(SpeakerRepository::meeting_speakers(&pool, meeting_id).await?)
}

/// Decoded 16kHz mono audio of the most recently used meeting recording, so
/// playing several speaker samples does not decode the file each time.
static AUDIO_CACHE: once_cell::sync::Lazy<std::sync::Mutex<Option<(String, std::sync::Arc<Vec<f32>>)>>> =
    once_cell::sync::Lazy::new(|| std::sync::Mutex::new(None));

async fn decoded_meeting_audio(meeting_id: &str, audio_path: &Path) -> Result<std::sync::Arc<Vec<f32>>> {
    if let Some((id, audio)) = AUDIO_CACHE.lock().ok().and_then(|c| c.clone()) {
        if id == meeting_id {
            return Ok(audio);
        }
    }
    let path = audio_path.to_path_buf();
    let audio = tokio::task::spawn_blocking(move || -> Result<Vec<f32>> {
        let decoded = crate::audio::decoder::decode_audio_file(&path)?;
        Ok(to_mono_16k(decoded.samples, decoded.sample_rate, decoded.channels))
    })
    .await??;
    let audio = std::sync::Arc::new(audio);
    if let Ok(mut cache) = AUDIO_CACHE.lock() {
        *cache = Some((meeting_id.to_string(), audio.clone()));
    }
    Ok(audio)
}

async fn meeting_audio_path(pool: &SqlitePool, meeting_id: &str) -> Result<std::path::PathBuf> {
    let folder: Option<(Option<String>,)> = sqlx::query_as("SELECT folder_path FROM meetings WHERE id = ?")
        .bind(meeting_id)
        .fetch_optional(pool)
        .await?;
    let folder = folder
        .and_then(|f| f.0)
        .ok_or_else(|| anyhow!("This meeting has no saved recording"))?;
    crate::audio::retranscription::find_audio_file(Path::new(&folder)).context("This meeting has no saved recording")
}

/// A short WAV clip (16kHz mono, 16-bit) of a meeting's recording, so the user
/// can hear a speaker before naming them.
pub async fn meeting_clip<R: Runtime>(app: &AppHandle<R>, meeting_id: &str, start: f64, end: f64) -> Result<Vec<u8>> {
    const MAX_CLIP_S: f64 = 12.0;
    let pool = pool(app).ok_or_else(|| anyhow!("Database not ready"))?;
    let path = meeting_audio_path(&pool, meeting_id).await?;
    let audio = decoded_meeting_audio(meeting_id, &path).await?;
    let start = start.max(0.0);
    let end = end.min(start + MAX_CLIP_S).max(start);
    let from = ((start * 16_000.0) as usize).min(audio.len());
    let to = ((end * 16_000.0) as usize).clamp(from, audio.len());
    Ok(wav_16k_mono(&audio[from..to]))
}

fn wav_16k_mono(samples: &[f32]) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&16_000u32.to_le_bytes());
    out.extend_from_slice(&32_000u32.to_le_bytes()); // byte rate
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        out.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_header_describes_the_samples() {
        let wav = wav_16k_mono(&[0.0, 1.0, -1.0]);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(wav.len(), 44 + 6);
        assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()), 6);
        assert_eq!(i16::from_le_bytes([wav[46], wav[47]]), 32767);
    }

    /// Calibration aid on a real recording: SPEAKER_MODEL_PATH, SPEAKER_TEST_AUDIO and
    /// SPEAKER_TEST_SEGMENTS="start-end:source,..." print the offline attribution.
    #[test]
    #[ignore]
    fn print_offline_identification() {
        use super::super::embedder::SpeakerEmbedder;
        let model = std::env::var("SPEAKER_MODEL_PATH").unwrap();
        let audio = std::env::var("SPEAKER_TEST_AUDIO").unwrap();
        let segments = std::env::var("SPEAKER_TEST_SEGMENTS").unwrap();
        let mut embedder = SpeakerEmbedder::load(Path::new(&model)).unwrap();
        let decoded = crate::audio::decoder::decode_audio_file(Path::new(&audio)).unwrap();
        let samples = to_mono_16k(decoded.samples, decoded.sample_rate, decoded.channels);
        let offline: Vec<OfflineSegment> = segments
            .split(',')
            .map(|seg| {
                let (range, source) = seg.split_once(':').unwrap_or((seg, ""));
                let (a, b) = range.split_once('-').unwrap();
                let (start, end): (f64, f64) = (a.parse().unwrap(), b.parse().unwrap());
                let from = ((start * 16_000.0) as usize).min(samples.len());
                let to = ((end * 16_000.0) as usize).clamp(from, samples.len());
                let source = match source { "mic" => Source::Mic, "system" => Source::System, _ => Source::Unknown };
                OfflineSegment { start, end, source, embedding: embedder.embed(&samples[from..to]).unwrap() }
            })
            .collect();
        let result = SpeakerTracker::new(vec![]).identify_offline(&offline);
        for (s, a) in offline.iter().zip(result) {
            eprintln!("{:6.1}-{:6.1} -> {}", s.start, s.end, a.map(|a| a.speaker_id[8..16].to_string()).unwrap_or("-".into()));
        }
    }
}

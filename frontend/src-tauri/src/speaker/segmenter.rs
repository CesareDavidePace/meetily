// speaker/segmenter.rs
//
// Finds where the voice changes inside one long speech segment, so that two
// people talking without a pause are transcribed (and attributed) separately.
// Voice prints of short overlapping windows are compared across each
// candidate boundary; a clear drop in similarity marks a change of speaker.

use super::embedder::{cosine, normalize, SharedEmbedder, SpeakerEmbedder};
use log::warn;
use std::ops::Range;

const SAMPLE_RATE: usize = 16_000;
/// Analysis window and hop.
const WINDOW: usize = SAMPLE_RATE * 3 / 2; // 1.5s
const HOP: usize = SAMPLE_RATE / 2; // 0.5s
/// Windows averaged on each side of a candidate boundary (2s of audio).
const SIDE_WINDOWS: usize = 2;
/// No piece shorter than this: too little for the ASR engine and the voice model.
pub const MIN_PIECE: usize = SAMPLE_RATE * 2;
/// Segments shorter than this are never split.
pub const MIN_SPLIT_INPUT: usize = MIN_PIECE * 2 + HOP;
/// Similarity of the two sides below which a boundary is a candidate change.
/// Deliberately loose: short windows are noisy, candidates are confirmed below.
const CHANGE_THRESHOLD: f32 = 0.40;
/// Adjacent pieces whose whole-piece voice prints are at least this similar are
/// the same person and are joined again. Measured on synthetic voices: pieces
/// of one voice >= 0.55 (cut points are ~0.5s off, so a piece may hold a bit
/// of its neighbour), pieces of different voices <= 0.37.
const SAME_VOICE: f32 = 0.47;


/// Sample offsets inside `window_embeddings`' audio where the speaker changes.
/// `window_embeddings[i]` is the voice print of `[i*HOP, i*HOP + WINDOW)`.
pub fn change_points(window_embeddings: &[Option<Vec<f32>>], total_len: usize) -> Vec<usize> {
    let mut candidates: Vec<(usize, f32)> = Vec::new();
    // Boundary at j*HOP: left windows end at or before it, right ones start at it.
    let left_back = WINDOW / HOP; // windows ending exactly at the boundary
    for j in (left_back + SIDE_WINDOWS - 1)..window_embeddings.len() {
        let boundary = j * HOP;
        if boundary < MIN_PIECE || total_len.saturating_sub(boundary) < MIN_PIECE {
            continue;
        }
        let left = mean(&window_embeddings[j + 1 - left_back - SIDE_WINDOWS..=j - left_back]);
        let right_end = (j + SIDE_WINDOWS).min(window_embeddings.len());
        let right = mean(&window_embeddings[j..right_end]);
        if let (Some(left), Some(right)) = (left, right) {
            candidates.push((boundary, cosine(&left, &right)));
        }
    }

    candidates.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut accepted: Vec<usize> = Vec::new();
    for (boundary, similarity) in candidates {
        if similarity >= CHANGE_THRESHOLD {
            break;
        }
        if accepted.iter().all(|p| p.abs_diff(boundary) >= MIN_PIECE) {
            accepted.push(boundary);
        }
    }
    accepted.sort_unstable();
    accepted
}

/// Drop change points whose two sides turn out to be the same voice when each
/// whole piece is compared, the more reliable test.
pub fn confirm(
    mut points: Vec<usize>,
    total_len: usize,
    mut embed: impl FnMut(Range<usize>) -> Option<Vec<f32>>,
) -> Vec<usize> {
    while !points.is_empty() {
        let mut bounds = Vec::with_capacity(points.len() + 2);
        bounds.push(0);
        bounds.extend(&points);
        bounds.push(total_len);
        let prints: Vec<Option<Vec<f32>>> = bounds.windows(2).map(|w| embed(w[0]..w[1])).collect();
        // Remove the single most similar boundary, then re-check the merged pieces.
        let most_similar = (0..points.len())
            .map(|i| match (&prints[i], &prints[i + 1]) {
                (Some(a), Some(b)) => (i, cosine(a, b)),
                _ => (i, 1.0), // cannot tell: keep the segment whole
            })
            .max_by(|a, b| a.1.total_cmp(&b.1));
        match most_similar {
            Some((i, similarity)) if similarity >= SAME_VOICE => {
                points.remove(i);
            }
            _ => break,
        }
    }
    points
}

fn mean(embeddings: &[Option<Vec<f32>>]) -> Option<Vec<f32>> {
    let present: Vec<&Vec<f32>> = embeddings.iter().flatten().collect();
    let first = present.first()?;
    let mut sum = vec![0.0f32; first.len()];
    for e in &present {
        sum.iter_mut().zip(e.iter()).for_each(|(s, x)| *s += x);
    }
    normalize(sum)
}

/// Pieces of `samples` (16kHz mono speech) spoken by one voice each.
pub fn split_by_speaker(embedder: &mut SpeakerEmbedder, samples: &[f32]) -> Vec<Range<usize>> {
    if samples.len() < MIN_SPLIT_INPUT {
        return vec![0..samples.len()];
    }
    let mut windows = Vec::new();
    let mut start = 0;
    while start + WINDOW <= samples.len() {
        let embedding = embedder.embed(&samples[start..start + WINDOW]).unwrap_or_else(|e| {
            warn!("Speaker embedding failed: {}", e);
            None
        });
        windows.push(embedding);
        start += HOP;
    }
    let candidates = change_points(&windows, samples.len());
    let points = confirm(candidates, samples.len(), |piece| {
        embedder.embed(&samples[piece]).ok().flatten()
    });
    let mut pieces = Vec::with_capacity(points.len() + 1);
    let mut from = 0;
    for p in points {
        pieces.push(from..p);
        from = p;
    }
    pieces.push(from..samples.len());
    pieces
}

/// Run `split_by_speaker` off the async runtime. On failure the segment stays whole.
pub async fn split_by_speaker_blocking(embedder: SharedEmbedder, samples: std::sync::Arc<Vec<f32>>) -> Vec<Range<usize>> {
    let len = samples.len();
    if len < MIN_SPLIT_INPUT {
        return vec![0..len];
    }
    tokio::task::spawn_blocking(move || {
        let mut embedder = embedder.lock().ok()?;
        Some(split_by_speaker(&mut embedder, &samples))
    })
    .await
    .ok()
    .flatten()
    .unwrap_or_else(|| vec![0..len])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn voice(axis: usize) -> Option<Vec<f32>> {
        let mut v = vec![0.05f32; 8];
        v[axis] = 1.0;
        normalize(v)
    }

    /// Window embeddings for audio where `voice_at(sample)` speaks.
    fn windows(total: usize, voice_at: impl Fn(usize) -> usize) -> Vec<Option<Vec<f32>>> {
        let mut out = Vec::new();
        let mut start = 0;
        while start + WINDOW <= total {
            let a = voice_at(start);
            let b = voice_at(start + WINDOW - 1);
            out.push(if a == b {
                voice(a)
            } else {
                // A window straddling the change mixes both voices.
                let (va, vb) = (voice(a).unwrap(), voice(b).unwrap());
                normalize(va.iter().zip(&vb).map(|(x, y)| x + y).collect())
            });
            start += HOP;
        }
        out
    }

    #[test]
    fn one_voice_is_not_split() {
        let total = SAMPLE_RATE * 12;
        assert!(change_points(&windows(total, |_| 0), total).is_empty());
    }

    #[test]
    fn finds_a_change_between_two_voices() {
        let total = SAMPLE_RATE * 10;
        let change = SAMPLE_RATE * 4;
        let points = change_points(&windows(total, |s| usize::from(s >= change)), total);
        assert_eq!(points, vec![change]);
    }

    #[test]
    fn finds_each_turn_and_keeps_pieces_long_enough() {
        let total = SAMPLE_RATE * 15;
        let turns = [SAMPLE_RATE * 5, SAMPLE_RATE * 10];
        let points = change_points(
            &windows(total, |s| turns.iter().filter(|t| s >= **t).count()),
            total,
        );
        assert_eq!(points, turns.to_vec());
    }

    #[test]
    fn confirm_joins_pieces_of_the_same_voice() {
        let total = SAMPLE_RATE * 15;
        let points = vec![SAMPLE_RATE * 5, SAMPLE_RATE * 10];
        // Voice 0 for the first 10s, then voice 1: the 5s point is spurious.
        let kept = confirm(points, total, |r| voice(usize::from(r.start >= SAMPLE_RATE * 10)));
        assert_eq!(kept, vec![SAMPLE_RATE * 10]);
    }

    #[test]
    fn confirm_keeps_the_segment_whole_when_voices_are_unknown() {
        let kept = confirm(vec![SAMPLE_RATE * 5], SAMPLE_RATE * 10, |_| None);
        assert!(kept.is_empty());
    }

    #[test]
    fn ignores_changes_too_close_to_the_edges() {
        let total = SAMPLE_RATE * 8;
        let change = SAMPLE_RATE; // a 1s piece would be too short
        let points = change_points(&windows(total, |s| usize::from(s >= change)), total);
        assert!(points.iter().all(|p| *p >= MIN_PIECE && total - p >= MIN_PIECE), "{points:?}");
    }

    /// Calibration on real voices: SPEAKER_MODEL_PATH and SPEAKER_TEST_WAVS
    /// (comma-separated 16kHz mono WAVs, concatenated in order).
    #[test]
    #[ignore]
    fn real_model_splits_concatenated_voices() {
        let model = std::env::var("SPEAKER_MODEL_PATH").expect("SPEAKER_MODEL_PATH");
        let wavs = std::env::var("SPEAKER_TEST_WAVS").expect("SPEAKER_TEST_WAVS");
        let mut embedder = SpeakerEmbedder::load(std::path::Path::new(&model)).unwrap();
        let mut samples = Vec::new();
        let mut joins = Vec::new();
        for p in wavs.split(',') {
            let audio = crate::audio::decoder::decode_audio_file(std::path::Path::new(p)).unwrap();
            if !samples.is_empty() {
                joins.push(samples.len());
            }
            samples.extend(audio.samples);
        }
        let mut windows = Vec::new();
        let mut start = 0;
        while start + WINDOW <= samples.len() {
            windows.push(embedder.embed(&samples[start..start + WINDOW]).unwrap());
            start += HOP;
        }
        eprintln!("candidates={:?}", change_points(&windows, samples.len()));
        let pieces = split_by_speaker(&mut embedder, &samples);
        eprintln!("joins={:?} pieces={:?}", joins, pieces);
    }
}

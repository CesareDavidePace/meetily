// speaker/fbank.rs
//
// Kaldi-compatible log-mel filterbank features, as expected by WeSpeaker
// speaker-embedding models: 25ms Povey windows every 10ms, pre-emphasis 0.97,
// DC removal, 512-point FFT, 80 mel bins between 20Hz and Nyquist, natural log
// of the power spectrum, no dither, snip_edges = true.
//
// Samples are scaled to the int16 range before analysis to match the training
// pipeline; the caller applies per-utterance mean normalisation (see
// `subtract_mean`), which also removes any constant gain difference.

use realfft::{RealFftPlanner, RealToComplex};
use std::sync::Arc;

pub const SAMPLE_RATE: usize = 16_000;
pub const NUM_BINS: usize = 80;
const FRAME_LENGTH: usize = 400; // 25ms @ 16kHz
const FRAME_SHIFT: usize = 160; // 10ms @ 16kHz
const FFT_SIZE: usize = 512;
const PREEMPH: f32 = 0.97;
const LOW_FREQ: f32 = 20.0;

fn mel_scale(freq: f32) -> f32 {
    1127.0 * (1.0 + freq / 700.0).ln()
}

pub struct Fbank {
    window: Vec<f32>,
    mel_banks: Vec<(usize, Vec<f32>)>, // (first fft bin, weights)
    fft: Arc<dyn RealToComplex<f32>>,
}

impl Fbank {
    pub fn new() -> Self {
        // Povey window: (0.5 - 0.5 cos(2πn/(N-1)))^0.85
        let window = (0..FRAME_LENGTH)
            .map(|i| {
                let a = 2.0 * std::f32::consts::PI * i as f32 / (FRAME_LENGTH - 1) as f32;
                (0.5 - 0.5 * a.cos()).powf(0.85)
            })
            .collect();

        let num_fft_bins = FFT_SIZE / 2;
        let bin_width = SAMPLE_RATE as f32 / FFT_SIZE as f32;
        let mel_low = mel_scale(LOW_FREQ);
        let mel_high = mel_scale(SAMPLE_RATE as f32 / 2.0);
        let delta = (mel_high - mel_low) / (NUM_BINS + 1) as f32;

        let mel_banks = (0..NUM_BINS)
            .map(|bin| {
                let left = mel_low + bin as f32 * delta;
                let center = left + delta;
                let right = center + delta;
                let mut first = None;
                let mut weights = Vec::new();
                for i in 0..num_fft_bins {
                    let mel = mel_scale(bin_width * i as f32);
                    if mel > left && mel < right {
                        let w = if mel <= center {
                            (mel - left) / (center - left)
                        } else {
                            (right - mel) / (right - center)
                        };
                        first.get_or_insert(i);
                        weights.push(w);
                    } else if first.is_some() {
                        break;
                    }
                }
                (first.unwrap_or(0), weights)
            })
            .collect();

        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(FFT_SIZE);
        Self { window, mel_banks, fft }
    }

    pub fn num_frames(num_samples: usize) -> usize {
        if num_samples < FRAME_LENGTH {
            0
        } else {
            1 + (num_samples - FRAME_LENGTH) / FRAME_SHIFT
        }
    }

    /// Compute features for 16kHz mono samples in [-1, 1].
    /// Returns a row-major `num_frames x NUM_BINS` matrix.
    pub fn compute(&self, samples: &[f32]) -> Vec<f32> {
        let num_frames = Self::num_frames(samples.len());
        let mut out = Vec::with_capacity(num_frames * NUM_BINS);
        let mut frame = vec![0.0f32; FRAME_LENGTH];
        let mut input = self.fft.make_input_vec();
        let mut spectrum = self.fft.make_output_vec();
        let mut power = vec![0.0f32; FFT_SIZE / 2];

        for f in 0..num_frames {
            let start = f * FRAME_SHIFT;
            for (dst, src) in frame.iter_mut().zip(&samples[start..start + FRAME_LENGTH]) {
                *dst = src * 32768.0;
            }
            let mean = frame.iter().sum::<f32>() / FRAME_LENGTH as f32;
            frame.iter_mut().for_each(|x| *x -= mean);
            for i in (1..FRAME_LENGTH).rev() {
                frame[i] -= PREEMPH * frame[i - 1];
            }
            frame[0] -= PREEMPH * frame[0];

            input.iter_mut().for_each(|x| *x = 0.0);
            for i in 0..FRAME_LENGTH {
                input[i] = frame[i] * self.window[i];
            }
            if self.fft.process(&mut input, &mut spectrum).is_err() {
                out.extend(std::iter::repeat(f32::EPSILON.ln()).take(NUM_BINS));
                continue;
            }
            for (p, c) in power.iter_mut().zip(spectrum.iter()) {
                *p = c.norm_sqr();
            }
            for (first, weights) in &self.mel_banks {
                let energy: f32 = weights
                    .iter()
                    .zip(&power[*first..])
                    .map(|(w, p)| w * p)
                    .sum();
                out.push(energy.max(f32::EPSILON).ln());
            }
        }
        out
    }
}

impl Default for Fbank {
    fn default() -> Self {
        Self::new()
    }
}

/// Per-utterance mean normalisation over time ("global-mean" in WeSpeaker).
pub fn subtract_mean(features: &mut [f32], dim: usize) {
    let frames = features.len() / dim;
    if frames == 0 {
        return;
    }
    let mut mean = vec![0.0f32; dim];
    for row in features.chunks(dim) {
        for (m, v) in mean.iter_mut().zip(row) {
            *m += v;
        }
    }
    mean.iter_mut().for_each(|m| *m /= frames as f32);
    for row in features.chunks_mut(dim) {
        for (v, m) in row.iter_mut().zip(&mean) {
            *v -= m;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_count_matches_kaldi_snip_edges() {
        assert_eq!(Fbank::num_frames(399), 0);
        assert_eq!(Fbank::num_frames(400), 1);
        assert_eq!(Fbank::num_frames(16_000), 98);
    }

    #[test]
    fn tone_energy_lands_in_matching_mel_bin() {
        let fbank = Fbank::new();
        let samples: Vec<f32> = (0..16_000)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 16_000.0).sin())
            .collect();
        let feats = fbank.compute(&samples);
        assert_eq!(feats.len(), 98 * NUM_BINS);
        let row = &feats[50 * NUM_BINS..51 * NUM_BINS];
        let peak = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        // 1kHz sits roughly a quarter of the way up an 80-bin mel scale to 8kHz.
        assert!((20..32).contains(&peak), "peak bin {}", peak);
    }

    #[test]
    fn mean_normalisation_zeroes_column_means() {
        let mut feats = vec![1.0, 10.0, 3.0, 20.0];
        subtract_mean(&mut feats, 2);
        assert_eq!(feats, vec![-1.0, -5.0, 1.0, 5.0]);
    }
}

// speaker/tracker.rs
//
// Speaker clustering for one meeting. Each voice print is matched first
// against the speakers already heard in this meeting, then against the saved
// voice profiles from earlier meetings, and otherwise opens a new speaker.
// Cluster ids double as profile ids, so a speaker recognised from the local
// profile database keeps the same id (and name) across meetings.
//
// Voice prints of short clips are noisy, so clusters weigh each segment by its
// duration, and only clips long enough to be reliable may open a new speaker.
// The user's own voice is never guessed: it is the profile the user marked
// "this is me".

use super::embedder::{cosine, normalize};
use serde::Serialize;

/// Minimum cosine similarity to join a speaker already heard in this meeting.
pub const SESSION_THRESHOLD: f32 = 0.45;
/// Minimum cosine similarity to recognise a saved voice profile.
pub const PROFILE_THRESHOLD: f32 = 0.50;
/// A clip shorter than this cannot open a new speaker...
const MIN_NEW_SPEAKER_S: f64 = 2.0;
/// ...but joins its closest speaker when at least this similar.
const SHORT_CLIP_THRESHOLD: f32 = 0.30;
/// A segment too short to embed inherits the previous speaker of its audio
/// source when it starts within this many seconds of that speaker's last turn.
const CONTINUATION_GAP_S: f64 = 3.0;
/// Per-segment weight is its duration, capped so one monologue cannot dominate.
const MAX_SEGMENT_WEIGHT_S: f64 = 10.0;
/// Speakers with less speech than this are treated as unreliable: they are not
/// saved as profiles and the offline pass folds their segments into others.
const MIN_SOLID_SPEECH_S: f64 = 4.0;
/// Caps the weight of history when updating a saved profile so voices can
/// drift (new microphone, new room) without being locked to old recordings.
const MAX_PROFILE_WEIGHT: i64 = 50;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Source {
    Mic,
    System,
    Unknown,
}

impl Source {
    pub fn as_db_str(self) -> Option<&'static str> {
        match self {
            Source::Mic => Some("mic"),
            Source::System => Some("system"),
            Source::Unknown => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct KnownProfile {
    pub id: String,
    pub name: Option<String>,
    pub is_self: bool,
    pub centroid: Vec<f32>,
    pub sample_count: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Assignment {
    pub speaker_id: String,
    /// User-given name, if any.
    pub speaker_name: Option<String>,
    /// What to display: the name, "Me", or "Speaker N".
    pub label: String,
}

#[derive(Debug, Clone)]
pub struct ProfileUpdate {
    pub id: String,
    pub is_new: bool,
    pub is_self: bool,
    pub centroid: Vec<f32>,
    pub sample_count: i64,
}

struct Cluster {
    id: String,
    known: Option<KnownProfile>,
    label_index: usize,
    sum: Vec<f32>,
    count: usize,
    speech_s: f64,
}

impl Cluster {
    fn centroid(&self) -> Option<Vec<f32>> {
        normalize(self.sum.clone())
    }

    fn is_solid(&self) -> bool {
        self.known.is_some() || self.speech_s >= MIN_SOLID_SPEECH_S
    }

    fn assignment(&self) -> Assignment {
        let name = self.known.as_ref().and_then(|k| k.name.clone());
        let is_self = self.known.as_ref().is_some_and(|k| k.is_self);
        let label = match (&name, is_self) {
            (Some(n), _) => n.clone(),
            (None, true) => "Me".to_string(),
            (None, false) => format!("Speaker {}", self.label_index),
        };
        Assignment { speaker_id: self.id.clone(), speaker_name: name, label }
    }

    fn add(&mut self, embedding: &[f32], duration_s: f64) {
        let weight = duration_s.clamp(0.5, MAX_SEGMENT_WEIGHT_S);
        if self.sum.is_empty() {
            self.sum = vec![0.0; embedding.len()];
        }
        for (s, e) in self.sum.iter_mut().zip(embedding) {
            *s += e * weight as f32;
        }
        self.count += 1;
        self.speech_s += duration_s;
    }
}

/// One transcript segment for the offline pass.
pub struct OfflineSegment {
    pub start: f64,
    pub end: f64,
    pub source: Source,
    pub embedding: Option<Vec<f32>>,
}

pub struct SpeakerTracker {
    known: Vec<KnownProfile>,
    clusters: Vec<Cluster>,
    next_label: usize,
    last_by_source: Vec<(Source, usize, f64)>,
}

impl SpeakerTracker {
    pub fn new(known: Vec<KnownProfile>) -> Self {
        Self { known, clusters: Vec::new(), next_label: 1, last_by_source: Vec::new() }
    }

    fn best_cluster(&self, embedding: &[f32], solid_only: bool) -> Option<(usize, f32)> {
        self.clusters
            .iter()
            .enumerate()
            .filter(|(_, c)| !solid_only || c.is_solid())
            .filter_map(|(i, c)| c.centroid().map(|ct| (i, cosine(&ct, embedding))))
            .max_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// Attribute one transcribed segment. `embedding` is None when the clip was
    /// too short to embed or no model is available.
    pub fn assign(
        &mut self,
        embedding: Option<&[f32]>,
        source: Source,
        start: f64,
        end: f64,
    ) -> Option<Assignment> {
        let index = match embedding.and_then(|e| self.assign_embedding(e, end - start)) {
            Some(idx) => idx,
            None => {
                // Audio of unknown origin cannot continue anyone's turn.
                if source == Source::Unknown {
                    return None;
                }
                let (_, idx, last_end) = *self.last_by_source.iter().find(|(s, _, _)| *s == source)?;
                if start - last_end > CONTINUATION_GAP_S {
                    return None;
                }
                idx
            }
        };
        self.last_by_source.retain(|(s, _, _)| *s != source);
        self.last_by_source.push((source, index, end));
        Some(self.clusters[index].assignment())
    }

    fn assign_embedding(&mut self, embedding: &[f32], duration_s: f64) -> Option<usize> {
        let best = self.best_cluster(embedding, false);
        if let Some((idx, sim)) = best {
            if sim >= SESSION_THRESHOLD {
                self.clusters[idx].add(embedding, duration_s);
                return Some(idx);
            }
        }

        let best_known = self
            .known
            .iter()
            .map(|k| (k, cosine(&k.centroid, embedding)))
            .filter(|(_, sim)| *sim >= PROFILE_THRESHOLD)
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(k, _)| k.clone());

        if let Some(profile) = best_known {
            if let Some(idx) = self.clusters.iter().position(|c| c.id == profile.id) {
                self.clusters[idx].add(embedding, duration_s);
                return Some(idx);
            }
            let label_index = if profile.name.is_none() && !profile.is_self {
                self.take_label()
            } else {
                0
            };
            return Some(self.push_cluster(profile.id.clone(), Some(profile), label_index, embedding, duration_s));
        }

        // A short clip is too unreliable to introduce someone new.
        if duration_s < MIN_NEW_SPEAKER_S && !self.clusters.is_empty() {
            let (idx, sim) = best?;
            if sim < SHORT_CLIP_THRESHOLD {
                return None;
            }
            self.clusters[idx].add(embedding, duration_s);
            return Some(idx);
        }

        let label_index = self.take_label();
        let id = format!("speaker-{}", uuid::Uuid::new_v4());
        Some(self.push_cluster(id, None, label_index, embedding, duration_s))
    }

    fn take_label(&mut self) -> usize {
        let n = self.next_label;
        self.next_label += 1;
        n
    }

    fn push_cluster(
        &mut self,
        id: String,
        known: Option<KnownProfile>,
        label_index: usize,
        embedding: &[f32],
        duration_s: f64,
    ) -> usize {
        let mut cluster = Cluster { id, known, label_index, sum: Vec::new(), count: 0, speech_s: 0.0 };
        cluster.add(embedding, duration_s);
        self.clusters.push(cluster);
        self.clusters.len() - 1
    }

    /// Nearest reliable speaker for an embedding, without changing the clusters.
    pub fn nearest(&self, embedding: &[f32]) -> Option<Assignment> {
        self.best_cluster(embedding, true)
            .or_else(|| self.best_cluster(embedding, false))
            .map(|(idx, _)| self.clusters[idx].assignment())
    }

    /// Identify the speakers of a whole recording. Long segments are clustered
    /// first so that speakers are founded on reliable voice prints; every
    /// segment is then attributed to its nearest reliable speaker.
    pub fn identify_offline(&mut self, segments: &[OfflineSegment]) -> Vec<Option<Assignment>> {
        let mut order: Vec<usize> = (0..segments.len()).collect();
        order.sort_by(|&a, &b| {
            let da = segments[a].end - segments[a].start;
            let db = segments[b].end - segments[b].start;
            db.total_cmp(&da)
        });
        for &i in &order {
            let s = &segments[i];
            if let Some(e) = &s.embedding {
                self.assign_embedding(e, s.end - s.start);
            }
        }

        // In time order: embedded segments go to their nearest reliable speaker,
        // the others continue the previous speaker of the same audio source.
        let mut last_by_source: Vec<(Source, Assignment, f64)> = Vec::new();
        segments
            .iter()
            .map(|s| {
                let assignment = match &s.embedding {
                    Some(e) => self.nearest(e),
                    None if s.source == Source::Unknown => None,
                    None => last_by_source
                        .iter()
                        .find(|(src, _, end)| *src == s.source && s.start - end <= CONTINUATION_GAP_S)
                        .map(|(_, a, _)| a.clone()),
                };
                if let Some(a) = &assignment {
                    last_by_source.retain(|(src, _, _)| *src != s.source);
                    last_by_source.push((s.source, a.clone(), s.end));
                }
                assignment
            })
            .collect()
    }

    /// Voice profiles to write back to the local database.
    pub fn profile_updates(&self) -> Vec<ProfileUpdate> {
        self.clusters
            .iter()
            .filter_map(|c| {
                let session_centroid = c.centroid()?;
                match &c.known {
                    Some(k) => {
                        let weight = k.sample_count.clamp(1, MAX_PROFILE_WEIGHT) as f32;
                        let merged: Vec<f32> = k
                            .centroid
                            .iter()
                            .zip(&session_centroid)
                            .map(|(old, new)| old * weight + new * c.count as f32)
                            .collect();
                        Some(ProfileUpdate {
                            id: c.id.clone(),
                            is_new: false,
                            is_self: k.is_self,
                            centroid: normalize(merged)?,
                            sample_count: k.sample_count + c.count as i64,
                        })
                    }
                    None if c.is_solid() => Some(ProfileUpdate {
                        id: c.id.clone(),
                        is_new: true,
                        is_self: false,
                        centroid: session_centroid,
                        sample_count: c.count as i64,
                    }),
                    None => None,
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(v: &[f32]) -> Vec<f32> {
        normalize(v.to_vec()).unwrap()
    }

    #[test]
    fn groups_similar_voices_and_separates_different_ones() {
        let mut t = SpeakerTracker::new(vec![]);
        let a = t.assign(Some(&unit(&[1.0, 0.0, 0.0])), Source::System, 0.0, 3.0).unwrap();
        let b = t.assign(Some(&unit(&[0.0, 1.0, 0.0])), Source::System, 3.0, 6.0).unwrap();
        let a2 = t.assign(Some(&unit(&[0.9, 0.1, 0.0])), Source::System, 6.0, 9.0).unwrap();
        assert_eq!(a.speaker_id, a2.speaker_id);
        assert_ne!(a.speaker_id, b.speaker_id);
        assert_eq!(a.label, "Speaker 1");
        assert_eq!(b.label, "Speaker 2");
    }

    #[test]
    fn never_guesses_the_user_from_the_microphone() {
        let mut t = SpeakerTracker::new(vec![]);
        let first = t.assign(Some(&unit(&[1.0, 0.0])), Source::Mic, 0.0, 3.0).unwrap();
        assert_eq!(first.label, "Speaker 1");

        let saved_self = KnownProfile {
            id: "speaker-me".into(),
            name: None,
            is_self: true,
            centroid: unit(&[0.0, 1.0]),
            sample_count: 10,
        };
        let mut t = SpeakerTracker::new(vec![saved_self]);
        let me = t.assign(Some(&unit(&[0.05, 0.95])), Source::System, 0.0, 3.0).unwrap();
        assert_eq!((me.speaker_id.as_str(), me.label.as_str()), ("speaker-me", "Me"));
    }

    #[test]
    fn short_clips_do_not_create_speakers() {
        let mut t = SpeakerTracker::new(vec![]);
        let a = t.assign(Some(&unit(&[1.0, 0.0, 0.0])), Source::System, 0.0, 5.0).unwrap();
        // Noisy short clip of the same voice joins it.
        let short = t.assign(Some(&unit(&[0.6, 0.8, 0.0])), Source::System, 5.5, 6.8).unwrap();
        assert_eq!(short.speaker_id, a.speaker_id);
        // An unrelated short clip is left unattributed instead of opening "Speaker 2".
        assert!(t.assign(Some(&unit(&[0.0, 0.0, 1.0])), Source::Unknown, 10.0, 11.0).is_none());
        // A long one does open a new speaker.
        let b = t.assign(Some(&unit(&[0.0, 0.0, 1.0])), Source::System, 12.0, 15.0).unwrap();
        assert_eq!(b.label, "Speaker 2");
    }

    #[test]
    fn recognises_saved_profiles_across_meetings() {
        let marco = KnownProfile {
            id: "speaker-marco".into(),
            name: Some("Marco".into()),
            is_self: false,
            centroid: unit(&[0.0, 0.0, 1.0]),
            sample_count: 4,
        };
        let mut t = SpeakerTracker::new(vec![marco]);
        let a = t.assign(Some(&unit(&[0.1, 0.0, 1.0])), Source::System, 0.0, 2.0).unwrap();
        assert_eq!(a.speaker_id, "speaker-marco");
        assert_eq!(a.speaker_name.as_deref(), Some("Marco"));

        let updates = t.profile_updates();
        assert_eq!(updates.len(), 1);
        assert!(!updates[0].is_new);
        assert_eq!(updates[0].sample_count, 5);
    }

    #[test]
    fn short_segments_continue_the_previous_speaker_of_the_same_source() {
        let mut t = SpeakerTracker::new(vec![]);
        let a = t.assign(Some(&unit(&[1.0, 0.0])), Source::System, 0.0, 2.0).unwrap();
        let cont = t.assign(None, Source::System, 2.5, 3.0).unwrap();
        assert_eq!(cont.speaker_id, a.speaker_id);
        assert!(t.assign(None, Source::System, 10.0, 10.5).is_none());
        assert!(t.assign(None, Source::Mic, 3.0, 3.5).is_none());
        assert!(t.assign(None, Source::Unknown, 3.0, 3.5).is_none());
    }

    #[test]
    fn brief_unknown_voices_are_not_saved() {
        let mut t = SpeakerTracker::new(vec![]);
        t.assign(Some(&unit(&[1.0, 0.0])), Source::System, 0.0, 2.5);
        t.assign(Some(&unit(&[0.0, 1.0])), Source::System, 3.0, 6.0);
        t.assign(Some(&unit(&[0.0, 1.0])), Source::System, 6.0, 9.0);
        let updates = t.profile_updates();
        assert_eq!(updates.len(), 1);
        assert!(updates[0].is_new);
    }

    #[test]
    fn offline_pass_founds_speakers_on_long_segments() {
        let seg = |start: f64, end: f64, v: &[f32]| OfflineSegment {
            start,
            end,
            source: Source::System,
            embedding: Some(unit(v)),
        };
        // A short, noisy first clip would have founded a bogus speaker online.
        let segments = vec![
            seg(0.0, 2.2, &[0.5, 0.3, 0.8]),
            seg(3.0, 12.0, &[1.0, 0.0, 0.0]),
            seg(13.0, 20.0, &[0.0, 1.0, 0.0]),
            seg(21.0, 23.0, &[0.9, 0.2, 0.1]),
            OfflineSegment { start: 23.5, end: 24.0, source: Source::System, embedding: None },
        ];
        let mut t = SpeakerTracker::new(vec![]);
        let result = t.identify_offline(&segments);
        let ids: Vec<_> = result.iter().map(|a| a.as_ref().unwrap().speaker_id.clone()).collect();
        assert_eq!(ids[1], ids[3]);
        assert_eq!(ids[3], ids[4]);
        assert_ne!(ids[1], ids[2]);
        assert!(ids[0] == ids[1] || ids[0] == ids[2], "short clip folded into a real speaker");
        assert_eq!(t.profile_updates().len(), 2);
    }
}

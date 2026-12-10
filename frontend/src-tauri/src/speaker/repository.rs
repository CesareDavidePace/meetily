// speaker/repository.rs
//
// Persistence for voice profiles (speaker_profiles) and speaker attribution of
// transcript segments (transcripts.speaker / transcripts.speaker_id).

use super::embedder::normalize;
use super::tracker::{KnownProfile, ProfileUpdate};
use chrono::Utc;
use serde::Serialize;
use sqlx::{Connection, SqlitePool};
use std::collections::HashMap;

fn to_blob(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn from_blob(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[derive(Debug, Clone, Serialize)]
pub struct ProfileSummary {
    pub id: String,
    pub name: Option<String>,
    pub is_self: bool,
    pub sample_count: i64,
    pub meeting_count: i64,
    pub has_voice_print: bool,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct MeetingSpeaker {
    pub speaker_id: String,
    pub name: Option<String>,
    pub is_self: bool,
    pub label: String,
    pub segment_count: i64,
    /// False when the speaker was heard too briefly to be saved as a profile.
    pub has_profile: bool,
    /// The speaker's longest segment, to let the user hear and read a sample.
    pub sample_start: Option<f64>,
    pub sample_end: Option<f64>,
    pub sample_text: Option<String>,
}

fn truncate_chars(text: &str, max: usize) -> String {
    let text = text.trim();
    match text.char_indices().nth(max) {
        Some((i, _)) => format!("{}…", &text[..i]),
        None => text.to_string(),
    }
}

pub struct SpeakerRepository;

impl SpeakerRepository {
    /// Voice profiles to match against. Unless `include_unnamed`, only named
    /// voices and the user's own are recognised across meetings; unnamed
    /// voices already attributed in `meeting_id` are included so that
    /// re-identifying a meeting keeps its speakers.
    pub async fn load_known(
        pool: &SqlitePool,
        include_unnamed: bool,
        meeting_id: Option<&str>,
    ) -> Result<Vec<KnownProfile>, sqlx::Error> {
        let rows: Vec<(String, Option<String>, bool, Option<Vec<u8>>, i64)> = sqlx::query_as(
            "SELECT id, name, is_self, embedding, sample_count FROM speaker_profiles
             WHERE embedding IS NOT NULL
               AND (? OR name IS NOT NULL OR is_self = 1
                    OR id IN (SELECT speaker_id FROM transcripts WHERE meeting_id = ?))",
        )
        .bind(include_unnamed)
        .bind(meeting_id)
        .fetch_all(pool)
        .await?;
        Ok(rows
            .into_iter()
            .filter_map(|(id, name, is_self, blob, sample_count)| {
                let centroid = normalize(from_blob(&blob?))?;
                Some(KnownProfile { id, name, is_self, centroid, sample_count })
            })
            .collect())
    }

    pub async fn apply_updates(pool: &SqlitePool, updates: &[ProfileUpdate]) -> Result<(), sqlx::Error> {
        if updates.is_empty() {
            return Ok(());
        }
        let now = Utc::now().to_rfc3339();
        let mut conn = pool.acquire().await?;
        let mut tx = conn.begin().await?;
        let self_exists: Option<(String,)> =
            sqlx::query_as("SELECT id FROM speaker_profiles WHERE is_self = 1 LIMIT 1")
                .fetch_optional(&mut *tx)
                .await?;
        for u in updates {
            if u.is_new {
                let is_self = u.is_self && self_exists.is_none();
                sqlx::query(
                    "INSERT INTO speaker_profiles (id, name, is_self, embedding, sample_count, created_at, updated_at)
                     VALUES (?, NULL, ?, ?, ?, ?, ?)
                     ON CONFLICT(id) DO UPDATE SET embedding = excluded.embedding,
                       sample_count = excluded.sample_count, updated_at = excluded.updated_at",
                )
                .bind(&u.id)
                .bind(is_self)
                .bind(to_blob(&u.centroid))
                .bind(u.sample_count)
                .bind(&now)
                .bind(&now)
                .execute(&mut *tx)
                .await?;
            } else {
                sqlx::query("UPDATE speaker_profiles SET embedding = ?, sample_count = ?, updated_at = ? WHERE id = ?")
                    .bind(to_blob(&u.centroid))
                    .bind(u.sample_count)
                    .bind(&now)
                    .bind(&u.id)
                    .execute(&mut *tx)
                    .await?;
            }
        }
        tx.commit().await
    }

    pub async fn list_profiles(pool: &SqlitePool) -> Result<Vec<ProfileSummary>, sqlx::Error> {
        let rows: Vec<(String, Option<String>, bool, i64, i64, bool, String)> = sqlx::query_as(
            "SELECT p.id, p.name, p.is_self, p.sample_count,
                    (SELECT COUNT(DISTINCT t.meeting_id) FROM transcripts t WHERE t.speaker_id = p.id),
                    p.embedding IS NOT NULL, p.updated_at
             FROM speaker_profiles p
             ORDER BY p.is_self DESC, p.name IS NULL, LOWER(p.name), p.updated_at DESC",
        )
        .fetch_all(pool)
        .await?;
        Ok(rows
            .into_iter()
            .map(|(id, name, is_self, sample_count, meeting_count, has_voice_print, updated_at)| ProfileSummary {
                id,
                name,
                is_self,
                sample_count,
                meeting_count,
                has_voice_print,
                updated_at,
            })
            .collect())
    }

    /// Speakers of one meeting in order of first appearance, with the labels
    /// the transcript shows ("Speaker N" numbers unnamed voices in order).
    pub async fn meeting_speakers(pool: &SqlitePool, meeting_id: &str) -> Result<Vec<MeetingSpeaker>, sqlx::Error> {
        let rows: Vec<(String, Option<String>, Option<bool>, i64, bool)> = sqlx::query_as(
            "SELECT t.speaker_id, p.name, p.is_self, COUNT(*), p.id IS NOT NULL
             FROM transcripts t
             LEFT JOIN speaker_profiles p ON p.id = t.speaker_id
             WHERE t.meeting_id = ? AND t.speaker_id IS NOT NULL
             GROUP BY t.speaker_id
             ORDER BY MIN(COALESCE(t.audio_start_time, 0))",
        )
        .bind(meeting_id)
        .fetch_all(pool)
        .await?;
        // Longest segment per speaker as a sample to listen to.
        let segments: Vec<(String, Option<f64>, Option<f64>, String)> = sqlx::query_as(
            "SELECT speaker_id, audio_start_time, audio_end_time, transcript FROM transcripts
             WHERE meeting_id = ? AND speaker_id IS NOT NULL",
        )
        .bind(meeting_id)
        .fetch_all(pool)
        .await?;
        let mut samples: HashMap<String, (f64, f64, String)> = HashMap::new();
        for (speaker_id, start, end, text) in segments {
            let (Some(start), Some(end)) = (start, end) else { continue };
            let longer = samples.get(&speaker_id).map_or(true, |(s, e, _)| end - start > e - s);
            if longer {
                samples.insert(speaker_id, (start, end, text));
            }
        }

        let mut next = 1;
        Ok(rows
            .into_iter()
            .map(|(speaker_id, name, is_self, segment_count, has_profile)| {
                let is_self = is_self.unwrap_or(false);
                let label = match (&name, is_self) {
                    (Some(n), _) => n.clone(),
                    (None, true) => "Me".to_string(),
                    (None, false) => {
                        let l = format!("Speaker {}", next);
                        next += 1;
                        l
                    }
                };
                let sample = samples.remove(&speaker_id);
                MeetingSpeaker {
                    speaker_id,
                    name,
                    is_self,
                    label,
                    segment_count,
                    has_profile,
                    sample_start: sample.as_ref().map(|s| s.0),
                    sample_end: sample.as_ref().map(|s| s.1),
                    sample_text: sample.map(|s| truncate_chars(&s.2, 160)),
                }
            })
            .collect())
    }

    pub async fn meeting_labels(pool: &SqlitePool, meeting_id: &str) -> Result<HashMap<String, String>, sqlx::Error> {
        Ok(Self::meeting_speakers(pool, meeting_id)
            .await?
            .into_iter()
            .map(|s| (s.speaker_id, s.label))
            .collect())
    }

    /// Name a speaker. Naming a voice after an existing profile merges the two,
    /// so every past and future segment of that person resolves to one profile.
    /// Returns the id the speaker has after the operation.
    pub async fn rename(pool: &SqlitePool, speaker_id: &str, name: &str) -> Result<String, sqlx::Error> {
        let name = name.trim();
        let now = Utc::now().to_rfc3339();
        let mut conn = pool.acquire().await?;
        let mut tx = conn.begin().await?;

        let existing: Option<(String, Option<Vec<u8>>, i64, bool)> = if name.is_empty() {
            None
        } else {
            sqlx::query_as(
                "SELECT id, embedding, sample_count, is_self FROM speaker_profiles WHERE LOWER(name) = LOWER(?) AND id != ? LIMIT 1",
            )
            .bind(name)
            .bind(speaker_id)
            .fetch_optional(&mut *tx)
            .await?
        };

        let current: Option<(Option<Vec<u8>>, i64, bool)> =
            sqlx::query_as("SELECT embedding, sample_count, is_self FROM speaker_profiles WHERE id = ?")
                .bind(speaker_id)
                .fetch_optional(&mut *tx)
                .await?;

        let result_id = if let Some((target_id, target_blob, target_count, target_self)) = existing {
            // Merge this voice into the profile that already carries the name.
            let merged = match (&target_blob, current.as_ref().and_then(|c| c.0.as_ref())) {
                (Some(a), Some(b)) => {
                    let (wa, wb) = (target_count.max(1) as f32, current.as_ref().map(|c| c.1).unwrap_or(1).max(1) as f32);
                    let v: Vec<f32> = from_blob(a).iter().zip(from_blob(b)).map(|(x, y)| x * wa + y * wb).collect();
                    normalize(v).map(|v| to_blob(&v))
                }
                (None, Some(b)) => Some(b.clone()),
                (a, None) => a.clone(),
            };
            let added = current.as_ref().map(|c| c.1).unwrap_or(0);
            let is_self = target_self || current.as_ref().map(|c| c.2).unwrap_or(false);
            sqlx::query("UPDATE speaker_profiles SET embedding = ?, sample_count = ?, is_self = ?, updated_at = ? WHERE id = ?")
                .bind(merged)
                .bind(target_count + added)
                .bind(is_self)
                .bind(&now)
                .bind(&target_id)
                .execute(&mut *tx)
                .await?;
            sqlx::query("UPDATE transcripts SET speaker_id = ? WHERE speaker_id = ?")
                .bind(&target_id)
                .bind(speaker_id)
                .execute(&mut *tx)
                .await?;
            sqlx::query("DELETE FROM speaker_profiles WHERE id = ?")
                .bind(speaker_id)
                .execute(&mut *tx)
                .await?;
            target_id
        } else {
            let name = if name.is_empty() { None } else { Some(name) };
            if current.is_some() {
                sqlx::query("UPDATE speaker_profiles SET name = ?, updated_at = ? WHERE id = ?")
                    .bind(name)
                    .bind(&now)
                    .bind(speaker_id)
                    .execute(&mut *tx)
                    .await?;
            } else {
                // A voice heard too briefly to get a profile: record the name so
                // the label sticks; it gains a voice print if identified later.
                sqlx::query(
                    "INSERT INTO speaker_profiles (id, name, is_self, embedding, sample_count, created_at, updated_at)
                     VALUES (?, ?, 0, NULL, 0, ?, ?)",
                )
                .bind(speaker_id)
                .bind(name)
                .bind(&now)
                .bind(&now)
                .execute(&mut *tx)
                .await?;
            }
            speaker_id.to_string()
        };
        tx.commit().await?;
        Ok(result_id)
    }

    /// Store a freshly recorded voice print as the user's own profile. The new
    /// print replaces the old one rather than being averaged with it, and any
    /// other profile carrying the same name is folded into the user's profile.
    pub async fn save_self_voice(pool: &SqlitePool, centroid: &[f32], name: Option<&str>) -> Result<String, sqlx::Error> {
        /// Weight of an enrolled print against later meetings' updates.
        const ENROLLED_SAMPLE_COUNT: i64 = 10;
        let now = Utc::now().to_rfc3339();
        let mut conn = pool.acquire().await?;
        let mut tx = conn.begin().await?;
        let existing: Option<(String,)> = sqlx::query_as("SELECT id FROM speaker_profiles WHERE is_self = 1 LIMIT 1")
            .fetch_optional(&mut *tx)
            .await?;
        let id = match existing {
            Some((id,)) => {
                sqlx::query(
                    "UPDATE speaker_profiles SET embedding = ?, sample_count = ?, name = COALESCE(?, name), updated_at = ? WHERE id = ?",
                )
                .bind(to_blob(centroid))
                .bind(ENROLLED_SAMPLE_COUNT)
                .bind(name)
                .bind(&now)
                .bind(&id)
                .execute(&mut *tx)
                .await?;
                id
            }
            None => {
                let id = format!("speaker-{}", uuid::Uuid::new_v4());
                sqlx::query(
                    "INSERT INTO speaker_profiles (id, name, is_self, embedding, sample_count, created_at, updated_at)
                     VALUES (?, ?, 1, ?, ?, ?, ?)",
                )
                .bind(&id)
                .bind(name)
                .bind(to_blob(centroid))
                .bind(ENROLLED_SAMPLE_COUNT)
                .bind(&now)
                .bind(&now)
                .execute(&mut *tx)
                .await?;
                id
            }
        };
        if let Some(name) = name {
            let others: Vec<(String,)> =
                sqlx::query_as("SELECT id FROM speaker_profiles WHERE LOWER(name) = LOWER(?) AND id != ?")
                    .bind(name)
                    .bind(&id)
                    .fetch_all(&mut *tx)
                    .await?;
            for (other,) in others {
                sqlx::query("UPDATE transcripts SET speaker_id = ? WHERE speaker_id = ?")
                    .bind(&id)
                    .bind(&other)
                    .execute(&mut *tx)
                    .await?;
                sqlx::query("DELETE FROM speaker_profiles WHERE id = ?")
                    .bind(&other)
                    .execute(&mut *tx)
                    .await?;
            }
        }
        tx.commit().await?;
        Ok(id)
    }

    /// Forget the voice prints of everyone the user has not named. Lines keep
    /// their grouping ("Speaker N") but those voices are no longer recognised.
    pub async fn forget_unnamed(pool: &SqlitePool) -> Result<u64, sqlx::Error> {
        Ok(sqlx::query("DELETE FROM speaker_profiles WHERE name IS NULL AND is_self = 0")
            .execute(pool)
            .await?
            .rows_affected())
    }

    /// Delete every voice print and name. Lines keep their grouping only.
    pub async fn delete_all_voice_data(pool: &SqlitePool) -> Result<u64, sqlx::Error> {
        Ok(sqlx::query("DELETE FROM speaker_profiles").execute(pool).await?.rows_affected())
    }

    /// Drop unnamed voices no transcript line points to any more (left behind
    /// when a meeting is re-identified or deleted).
    pub async fn prune_unreferenced_unnamed(pool: &SqlitePool) -> Result<u64, sqlx::Error> {
        Ok(sqlx::query(
            "DELETE FROM speaker_profiles WHERE name IS NULL AND is_self = 0
             AND id NOT IN (SELECT speaker_id FROM transcripts WHERE speaker_id IS NOT NULL)",
        )
        .execute(pool)
        .await?
        .rows_affected())
    }

    /// Whether the user has recorded or marked their own voice.
    pub async fn has_self_voice(pool: &SqlitePool) -> Result<bool, sqlx::Error> {
        let row: Option<(String,)> =
            sqlx::query_as("SELECT id FROM speaker_profiles WHERE is_self = 1 AND embedding IS NOT NULL LIMIT 1")
                .fetch_optional(pool)
                .await?;
        Ok(row.is_some())
    }

    /// Mark a profile as the user's own voice (only one profile can be).
    pub async fn set_self(pool: &SqlitePool, speaker_id: &str) -> Result<(), sqlx::Error> {
        let mut conn = pool.acquire().await?;
        let mut tx = conn.begin().await?;
        sqlx::query("UPDATE speaker_profiles SET is_self = 0 WHERE is_self = 1")
            .execute(&mut *tx)
            .await?;
        sqlx::query("UPDATE speaker_profiles SET is_self = 1 WHERE id = ?")
            .bind(speaker_id)
            .execute(&mut *tx)
            .await?;
        tx.commit().await
    }

    /// Forget a voice profile. Its segments keep their text but lose the speaker.
    pub async fn delete(pool: &SqlitePool, speaker_id: &str) -> Result<(), sqlx::Error> {
        let mut conn = pool.acquire().await?;
        let mut tx = conn.begin().await?;
        sqlx::query("UPDATE transcripts SET speaker_id = NULL WHERE speaker_id = ?")
            .bind(speaker_id)
            .execute(&mut *tx)
            .await?;
        sqlx::query("DELETE FROM speaker_profiles WHERE id = ?")
            .bind(speaker_id)
            .execute(&mut *tx)
            .await?;
        tx.commit().await
    }

    /// Correct the speaker of a single transcript segment.
    pub async fn set_segment_speaker(pool: &SqlitePool, transcript_id: &str, speaker_id: Option<&str>) -> Result<(), sqlx::Error> {
        sqlx::query("UPDATE transcripts SET speaker_id = ? WHERE id = ?")
            .bind(speaker_id)
            .bind(transcript_id)
            .execute(pool)
            .await?;
        Ok(())
    }

    /// Timing of a meeting's segments, for the offline identification pass.
    pub async fn meeting_segments(pool: &SqlitePool, meeting_id: &str) -> Result<Vec<(String, f64, f64, Option<String>)>, sqlx::Error> {
        sqlx::query_as(
            "SELECT id, audio_start_time, audio_end_time, speaker FROM transcripts
             WHERE meeting_id = ? AND audio_start_time IS NOT NULL AND audio_end_time IS NOT NULL
             ORDER BY audio_start_time",
        )
        .bind(meeting_id)
        .fetch_all(pool)
        .await
    }

    pub async fn assign_segments(pool: &SqlitePool, assignments: &[(String, Option<String>)]) -> Result<(), sqlx::Error> {
        let mut conn = pool.acquire().await?;
        let mut tx = conn.begin().await?;
        for (transcript_id, speaker_id) in assignments {
            sqlx::query("UPDATE transcripts SET speaker_id = ? WHERE id = ?")
                .bind(speaker_id)
                .bind(transcript_id)
                .execute(&mut *tx)
                .await?;
        }
        tx.commit().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedding_blob_round_trips() {
        let v = vec![0.25f32, -1.5, 3.0];
        assert_eq!(from_blob(&to_blob(&v)), v);
    }

    async fn test_pool() -> SqlitePool {
        let pool = sqlx::sqlite::SqlitePoolOptions::new()
            .max_connections(1)
            .connect("sqlite::memory:")
            .await
            .unwrap();
        sqlx::migrate!("./migrations").run(&pool).await.unwrap();
        sqlx::query("INSERT INTO meetings (id, title, created_at, updated_at) VALUES ('m1', 't', 'x', 'x')")
            .execute(&pool)
            .await
            .unwrap();
        pool
    }

    async fn add_segment(pool: &SqlitePool, id: &str, start: f64, speaker_id: &str) {
        sqlx::query(
            "INSERT INTO transcripts (id, meeting_id, transcript, timestamp, audio_start_time, audio_end_time, speaker, speaker_id)
             VALUES (?, 'm1', 'text', 'x', ?, ?, 'system', ?)",
        )
        .bind(id)
        .bind(start)
        .bind(start + 1.0)
        .bind(speaker_id)
        .execute(pool)
        .await
        .unwrap();
    }

    fn update(id: &str, v: &[f32], is_self: bool) -> ProfileUpdate {
        ProfileUpdate { id: id.into(), is_new: true, is_self, centroid: v.to_vec(), sample_count: 3 }
    }

    #[tokio::test]
    async fn labels_rename_and_merge_profiles_across_meetings() {
        let pool = test_pool().await;
        SpeakerRepository::apply_updates(
            &pool,
            &[update("me", &[1.0, 0.0], true), update("a", &[0.0, 1.0], false), update("b", &[0.6, 0.8], false)],
        )
        .await
        .unwrap();
        add_segment(&pool, "t1", 0.0, "me").await;
        add_segment(&pool, "t2", 2.0, "a").await;
        add_segment(&pool, "t3", 4.0, "b").await;
        add_segment(&pool, "t4", 6.0, "orphan").await;

        let labels: Vec<String> = SpeakerRepository::meeting_speakers(&pool, "m1")
            .await
            .unwrap()
            .into_iter()
            .map(|s| s.label)
            .collect();
        assert_eq!(labels, ["Me", "Speaker 1", "Speaker 2", "Speaker 3"]);

        // Naming a voice makes it recognisable by name in later meetings.
        assert_eq!(SpeakerRepository::rename(&pool, "a", "Marco").await.unwrap(), "a");
        let known = SpeakerRepository::load_known(&pool, false, None).await.unwrap();
        assert_eq!(known.iter().find(|k| k.id == "a").unwrap().name.as_deref(), Some("Marco"));

        // Giving another voice the same name merges it into the existing profile.
        assert_eq!(SpeakerRepository::rename(&pool, "b", "marco").await.unwrap(), "a");
        let speakers = SpeakerRepository::meeting_speakers(&pool, "m1").await.unwrap();
        let marco = speakers.iter().find(|s| s.speaker_id == "a").unwrap();
        assert_eq!((marco.label.as_str(), marco.segment_count), ("Marco", 2));
        assert!(speakers.iter().all(|s| s.speaker_id != "b"));
        let profiles = SpeakerRepository::list_profiles(&pool).await.unwrap();
        assert_eq!(profiles.iter().find(|p| p.id == "a").unwrap().sample_count, 6);

        // A voice without a saved profile can still be named.
        SpeakerRepository::rename(&pool, "orphan", "Giulia").await.unwrap();
        let labels = SpeakerRepository::meeting_labels(&pool, "m1").await.unwrap();
        assert_eq!(labels["orphan"], "Giulia");

        // Only one profile is the user.
        SpeakerRepository::set_self(&pool, "a").await.unwrap();
        let selves: Vec<_> = SpeakerRepository::list_profiles(&pool).await.unwrap().into_iter().filter(|p| p.is_self).collect();
        assert_eq!(selves.len(), 1);
        assert_eq!(selves[0].id, "a");

        SpeakerRepository::delete(&pool, "a").await.unwrap();
        let remaining: (i64,) = sqlx::query_as("SELECT COUNT(*) FROM transcripts WHERE speaker_id = 'a'")
            .fetch_one(&pool)
            .await
            .unwrap();
        assert_eq!(remaining.0, 0);
    }

    #[tokio::test]
    async fn enrolled_voice_replaces_print_and_absorbs_same_named_profile() {
        let pool = test_pool().await;
        assert!(!SpeakerRepository::has_self_voice(&pool).await.unwrap());
        SpeakerRepository::apply_updates(&pool, &[update("old", &[0.0, 1.0], false)]).await.unwrap();
        SpeakerRepository::rename(&pool, "old", "Cesare").await.unwrap();
        add_segment(&pool, "t1", 0.0, "old").await;

        let id = SpeakerRepository::save_self_voice(&pool, &[1.0, 0.0], Some("cesare")).await.unwrap();
        assert!(SpeakerRepository::has_self_voice(&pool).await.unwrap());
        let known = SpeakerRepository::load_known(&pool, true, None).await.unwrap();
        assert_eq!(known.len(), 1);
        assert!(known[0].is_self);
        assert_eq!(known[0].centroid, vec![1.0, 0.0], "enrolled print is not averaged");
        let labels = SpeakerRepository::meeting_labels(&pool, "m1").await.unwrap();
        assert_eq!(labels[&id], "cesare");

        // Re-enrolling updates the same profile and keeps the name.
        let again = SpeakerRepository::save_self_voice(&pool, &[0.6, 0.8], None).await.unwrap();
        assert_eq!(again, id);
        let known = SpeakerRepository::load_known(&pool, true, None).await.unwrap();
        assert_eq!(known[0].name.as_deref(), Some("cesare"));
    }

    #[tokio::test]
    async fn privacy_controls_limit_and_erase_voice_prints() {
        let pool = test_pool().await;
        SpeakerRepository::apply_updates(
            &pool,
            &[update("me", &[1.0, 0.0], true), update("named", &[0.0, 1.0], false), update("anon", &[0.6, 0.8], false), update("stale", &[0.8, 0.6], false)],
        )
        .await
        .unwrap();
        SpeakerRepository::rename(&pool, "named", "Marco").await.unwrap();
        add_segment(&pool, "t1", 0.0, "anon").await;

        let ids = |known: Vec<KnownProfile>| {
            let mut ids: Vec<String> = known.into_iter().map(|k| k.id).collect();
            ids.sort();
            ids
        };
        // By default unnamed voices are not recognised in other meetings...
        assert_eq!(ids(SpeakerRepository::load_known(&pool, false, None).await.unwrap()), ["me", "named"]);
        // ...but stay matched within their own meeting, and when opted in.
        assert_eq!(ids(SpeakerRepository::load_known(&pool, false, Some("m1")).await.unwrap()), ["anon", "me", "named"]);
        assert_eq!(SpeakerRepository::load_known(&pool, true, None).await.unwrap().len(), 4);

        assert_eq!(SpeakerRepository::prune_unreferenced_unnamed(&pool).await.unwrap(), 1); // "stale"
        assert_eq!(SpeakerRepository::forget_unnamed(&pool).await.unwrap(), 1); // "anon"
        // Lines keep their grouping after the voice print is gone.
        assert_eq!(SpeakerRepository::meeting_labels(&pool, "m1").await.unwrap()["anon"], "Speaker 1");
        assert_eq!(SpeakerRepository::delete_all_voice_data(&pool).await.unwrap(), 2);
        assert!(SpeakerRepository::list_profiles(&pool).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn saved_transcripts_keep_source_and_speaker() {
        let pool = test_pool().await;
        let segment: crate::api::TranscriptSegment = serde_json::from_value(serde_json::json!({
            "id": "x", "text": "ciao", "timestamp": "10:00:00",
            "audio_start_time": 1.0, "audio_end_time": 2.0, "duration": 1.0,
            "speaker": "mic", "speaker_id": "me", "speaker_label": "Me"
        }))
        .unwrap();
        let meeting_id = crate::database::repositories::transcript::TranscriptsRepository::save_transcript(
            &pool, "Meeting", &[segment], None,
        )
        .await
        .unwrap();
        let row: (Option<String>, Option<String>) =
            sqlx::query_as("SELECT speaker, speaker_id FROM transcripts WHERE meeting_id = ?")
                .bind(&meeting_id)
                .fetch_one(&pool)
                .await
                .unwrap();
        assert_eq!(row, (Some("mic".into()), Some("me".into())));
    }
}

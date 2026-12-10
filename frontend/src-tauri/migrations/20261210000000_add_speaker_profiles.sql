-- Migration: local voice profiles for speaker identification
-- Each profile stores an L2-normalised voice embedding (little-endian f32 BLOB)
-- so the same person can be recognised again in later meetings.
-- transcripts.speaker keeps the audio source ('mic' / 'system');
-- transcripts.speaker_id points at the identified profile.

CREATE TABLE IF NOT EXISTS speaker_profiles (
    id TEXT PRIMARY KEY,
    name TEXT,
    is_self INTEGER NOT NULL DEFAULT 0,
    embedding BLOB,
    sample_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

ALTER TABLE transcripts ADD COLUMN speaker_id TEXT;

CREATE INDEX IF NOT EXISTS idx_transcripts_speaker_id ON transcripts(speaker_id);

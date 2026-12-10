import { invoke } from '@tauri-apps/api/core';

export interface SpeakerFields {
  speaker?: string;        // Audio source: 'mic' | 'system'
  speaker_id?: string;     // Identified voice profile
  speaker_name?: string;   // User-given name (live updates only)
  speaker_label?: string;  // Display label: name, "Me" or "Speaker N"
}

export interface MeetingSpeaker {
  speaker_id: string;
  name: string | null;
  is_self: boolean;
  label: string;
  segment_count: number;
  has_profile: boolean;
  /** The speaker's longest segment, to hear and read before naming them. */
  sample_start: number | null;
  sample_end: number | null;
  sample_text: string | null;
}

export interface VoiceProfile {
  id: string;
  name: string | null;
  is_self: boolean;
  sample_count: number;
  meeting_count: number;
  has_voice_print: boolean;
  updated_at: string;
}

export interface NameSuggestion {
  speaker_id: string;
  label: string;
  name: string;
  /** Transcript line supporting the suggestion. */
  evidence: string;
  confidence: 'high' | 'medium' | 'low';
  source: 'ai' | 'rules';
}

export interface NameSuggestionResult {
  suggestions: NameSuggestion[];
  ai_used: boolean;
  ai_unavailable_reason: string | null;
}

export interface SpeakerPreferences {
  /** Recognise voices across meetings even if never named (off by default). */
  recognise_unnamed_voices: boolean;
}

export interface SpeakerModelStatus {
  downloaded: boolean;
  size_bytes: number;
}

/**
 * Label to show for a transcript segment. Falls back to the audio source when
 * no voice was identified (voice model not downloaded, or segment too short).
 */
export function speakerLabelOf(t: SpeakerFields): string | undefined {
  if (t.speaker_label) return t.speaker_label;
  if (t.speaker === 'mic') return 'Me';
  if (t.speaker === 'system') return 'Others';
  return undefined;
}

/** Copy the speaker fields of a transcript update/row. */
export function pickSpeakerFields(t: SpeakerFields): SpeakerFields {
  return {
    speaker: t.speaker,
    speaker_id: t.speaker_id,
    speaker_name: t.speaker_name,
    speaker_label: t.speaker_label,
  };
}

/** "Label: text" when a speaker is known, plain text otherwise. */
export function withSpeakerPrefix(t: SpeakerFields & { text: string }): string {
  const label = speakerLabelOf(t);
  return label ? `${label}: ${t.text}` : t.text;
}

const SPEAKER_COLORS = [
  'text-blue-700',
  'text-emerald-700',
  'text-purple-700',
  'text-amber-700',
  'text-rose-700',
  'text-cyan-700',
  'text-indigo-700',
  'text-lime-700',
];

/** Stable color class for a speaker, keyed by id (or label as a fallback). */
export function speakerColorClass(key: string | undefined): string {
  if (!key) return 'text-gray-600';
  let hash = 0;
  for (let i = 0; i < key.length; i++) {
    hash = (hash * 31 + key.charCodeAt(i)) | 0;
  }
  return SPEAKER_COLORS[Math.abs(hash) % SPEAKER_COLORS.length];
}

export const speakerService = {
  modelStatus: () => invoke<SpeakerModelStatus>('speaker_model_status'),
  downloadModel: () => invoke<void>('speaker_download_model'),
  deleteModel: () => invoke<void>('speaker_delete_model'),
  listProfiles: () => invoke<VoiceProfile[]>('speaker_list_profiles'),
  meetingSpeakers: (meetingId: string) =>
    invoke<MeetingSpeaker[]>('speaker_get_meeting_speakers', { meetingId }),
  rename: (speakerId: string, name: string) =>
    invoke<string>('speaker_rename', { speakerId, name }),
  setSelf: (speakerId: string) => invoke<void>('speaker_set_self', { speakerId }),
  deleteProfile: (speakerId: string) => invoke<void>('speaker_delete_profile', { speakerId }),
  setSegmentSpeaker: (transcriptId: string, speakerId: string | null) =>
    invoke<void>('speaker_set_segment_speaker', { transcriptId, speakerId }),
  /** WAV bytes of a stretch of the meeting's recording. */
  getClip: (meetingId: string, start: number, end: number) =>
    invoke<ArrayBuffer>('speaker_get_clip', { meetingId, start, end }),
  /** Record the user's voice from the microphone; resolves with their profile id. */
  enrollSelf: (name: string, seconds: number) =>
    invoke<string>('speaker_enroll_self', { name: name.trim() || null, seconds }),
  hasSelfVoice: () => invoke<boolean>('speaker_has_self_voice'),
  /** Names inferred from the transcript; nothing is renamed until accepted. */
  suggestNames: (meetingId: string) =>
    invoke<NameSuggestionResult>('speaker_suggest_names', { meetingId }),
  getPreferences: () => invoke<SpeakerPreferences>('speaker_get_preferences'),
  setPreferences: (preferences: SpeakerPreferences) =>
    invoke<void>('speaker_set_preferences', { preferences }),
  /** Resolves with the number of voices forgotten. */
  forgetUnnamed: () => invoke<number>('speaker_forget_unnamed'),
  deleteAllVoiceData: () => invoke<number>('speaker_delete_all_voice_data'),
  identifyMeeting: (meetingId: string) =>
    invoke<MeetingSpeaker[]>('speaker_identify_meeting', { meetingId }),
};

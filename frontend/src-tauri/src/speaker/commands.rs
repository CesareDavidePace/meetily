// speaker/commands.rs
//
// Tauri commands for the voice model, voice profiles and meeting speakers.

use super::embedder;
use super::repository::{MeetingSpeaker, ProfileSummary, SpeakerRepository};
use crate::state::AppState;
use tauri::{AppHandle, Runtime, State};

fn user_error(context: &str, e: impl std::fmt::Display) -> String {
    log::error!("{}: {}", context, e);
    format!("{}: {}", context, e)
}

#[tauri::command]
pub async fn speaker_model_status<R: Runtime>(app: AppHandle<R>) -> Result<serde_json::Value, String> {
    Ok(serde_json::json!({
        "downloaded": embedder::is_model_downloaded(&app),
        "size_bytes": embedder::MODEL_SIZE_BYTES,
    }))
}

#[tauri::command]
pub async fn speaker_download_model<R: Runtime>(app: AppHandle<R>) -> Result<(), String> {
    embedder::download_model(&app)
        .await
        .map_err(|e| user_error("Voice model download failed", e))
}

#[tauri::command]
pub async fn speaker_delete_model<R: Runtime>(app: AppHandle<R>) -> Result<(), String> {
    embedder::delete_model(&app)
        .await
        .map_err(|e| user_error("Could not delete the voice model", e))
}

#[tauri::command]
pub async fn speaker_list_profiles(state: State<'_, AppState>) -> Result<Vec<ProfileSummary>, String> {
    SpeakerRepository::list_profiles(state.db_manager.pool())
        .await
        .map_err(|e| user_error("Could not load voice profiles", e))
}

#[tauri::command]
pub async fn speaker_get_meeting_speakers(
    state: State<'_, AppState>,
    meeting_id: String,
) -> Result<Vec<MeetingSpeaker>, String> {
    SpeakerRepository::meeting_speakers(state.db_manager.pool(), &meeting_id)
        .await
        .map_err(|e| user_error("Could not load meeting speakers", e))
}

/// Returns the speaker's id afterwards: naming a voice after an existing
/// profile merges it into that profile.
#[tauri::command]
pub async fn speaker_rename(
    state: State<'_, AppState>,
    speaker_id: String,
    name: String,
) -> Result<String, String> {
    SpeakerRepository::rename(state.db_manager.pool(), &speaker_id, &name)
        .await
        .map_err(|e| user_error("Could not rename speaker", e))
}

#[tauri::command]
pub async fn speaker_set_self(state: State<'_, AppState>, speaker_id: String) -> Result<(), String> {
    SpeakerRepository::set_self(state.db_manager.pool(), &speaker_id)
        .await
        .map_err(|e| user_error("Could not update speaker", e))
}

#[tauri::command]
pub async fn speaker_delete_profile(state: State<'_, AppState>, speaker_id: String) -> Result<(), String> {
    SpeakerRepository::delete(state.db_manager.pool(), &speaker_id)
        .await
        .map_err(|e| user_error("Could not delete voice profile", e))
}

#[tauri::command]
pub async fn speaker_set_segment_speaker(
    state: State<'_, AppState>,
    transcript_id: String,
    speaker_id: Option<String>,
) -> Result<(), String> {
    SpeakerRepository::set_segment_speaker(state.db_manager.pool(), &transcript_id, speaker_id.as_deref())
        .await
        .map_err(|e| user_error("Could not update segment speaker", e))
}

/// Names for the meeting's unnamed speakers, inferred from the transcript.
/// Suggestions only: nothing is renamed until the user accepts one.
#[tauri::command]
pub async fn speaker_suggest_names<R: Runtime>(
    app: AppHandle<R>,
    state: State<'_, AppState>,
    meeting_id: String,
) -> Result<super::names::SuggestionResult, String> {
    super::names::suggest_names(&app, state.db_manager.pool(), &meeting_id)
        .await
        .map_err(|e| user_error("Could not suggest names", e))
}

#[tauri::command]
pub async fn speaker_get_preferences<R: Runtime>(app: AppHandle<R>) -> Result<super::preferences::SpeakerPreferences, String> {
    Ok(super::preferences::load(&app))
}

#[tauri::command]
pub async fn speaker_set_preferences<R: Runtime>(
    app: AppHandle<R>,
    preferences: super::preferences::SpeakerPreferences,
) -> Result<(), String> {
    super::preferences::save(&app, &preferences).map_err(|e| user_error("Could not save preferences", e))
}

/// Forget the voice prints of everyone not named. Returns how many.
#[tauri::command]
pub async fn speaker_forget_unnamed(state: State<'_, AppState>) -> Result<u64, String> {
    SpeakerRepository::forget_unnamed(state.db_manager.pool())
        .await
        .map_err(|e| user_error("Could not forget unnamed voices", e))
}

/// Delete every voice print and speaker name. Returns how many profiles.
#[tauri::command]
pub async fn speaker_delete_all_voice_data(state: State<'_, AppState>) -> Result<u64, String> {
    SpeakerRepository::delete_all_voice_data(state.db_manager.pool())
        .await
        .map_err(|e| user_error("Could not delete voice data", e))
}

/// Record the user's voice from the microphone and save it as their profile.
#[tauri::command]
pub async fn speaker_enroll_self<R: Runtime>(
    app: AppHandle<R>,
    name: Option<String>,
    seconds: Option<u64>,
) -> Result<String, String> {
    super::enroll::enroll_self(&app, name, seconds.unwrap_or(15))
        .await
        .map_err(|e| user_error("Voice setup failed", e))
}

/// Whether the user's own voice is known (enrolled or marked).
#[tauri::command]
pub async fn speaker_has_self_voice(state: State<'_, AppState>) -> Result<bool, String> {
    SpeakerRepository::has_self_voice(state.db_manager.pool())
        .await
        .map_err(|e| user_error("Could not load voice profiles", e))
}

/// WAV clip of a meeting's recording (raw bytes), to hear a speaker.
#[tauri::command]
pub async fn speaker_get_clip<R: Runtime>(
    app: AppHandle<R>,
    meeting_id: String,
    start: f64,
    end: f64,
) -> Result<tauri::ipc::Response, String> {
    super::session::meeting_clip(&app, &meeting_id, start, end)
        .await
        .map(tauri::ipc::Response::new)
        .map_err(|e| user_error("Could not play this sample", e))
}

#[tauri::command]
pub async fn speaker_identify_meeting<R: Runtime>(
    app: AppHandle<R>,
    meeting_id: String,
) -> Result<Vec<MeetingSpeaker>, String> {
    super::session::identify_meeting(&app, &meeting_id)
        .await
        .map_err(|e| user_error("Speaker identification failed", e))
}

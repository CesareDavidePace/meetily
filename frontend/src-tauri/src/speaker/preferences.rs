// speaker/preferences.rs
//
// Privacy preferences for speaker recognition, kept in the app's Tauri store.

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Runtime};
use tauri_plugin_store::StoreExt;

const STORE_FILE: &str = "speaker_preferences.json";
const KEY: &str = "preferences";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SpeakerPreferences {
    /// Recognise voices across meetings even when the user never named them.
    /// Off by default: only named voices (and the user's own) are matched
    /// between meetings, so participants are not tracked without a decision.
    pub recognise_unnamed_voices: bool,
}

impl Default for SpeakerPreferences {
    fn default() -> Self {
        Self { recognise_unnamed_voices: false }
    }
}

pub fn load<R: Runtime>(app: &AppHandle<R>) -> SpeakerPreferences {
    app.store(STORE_FILE)
        .ok()
        .and_then(|store| store.get(KEY))
        .and_then(|value| serde_json::from_value(value).ok())
        .unwrap_or_default()
}

pub fn save<R: Runtime>(app: &AppHandle<R>, prefs: &SpeakerPreferences) -> anyhow::Result<()> {
    let store = app.store(STORE_FILE)?;
    store.set(KEY, serde_json::to_value(prefs)?);
    store.save()?;
    Ok(())
}

// speaker/names.rs
//
// Suggest names for unnamed speakers from what is said in the meeting:
// self-introductions ("sono Giulia"), people being addressed ("Marco, tu cosa
// ne pensi?" -> the next speaker) and thanks/references. Suggestions are never
// applied automatically: a name entered in the voice library follows the voice
// into every later meeting, so the user confirms each one.
//
// The configured summary model does the reading when available; simple
// self-introduction rules are the fallback. Every suggested name must occur in
// the transcript, which filters out invented names.

use crate::database::repositories::setting::SettingsRepository;
use crate::summary::llm_client::{generate_summary, LLMProvider};
use anyhow::{anyhow, Result};
use log::{info, warn};
use once_cell::sync::Lazy;
use regex::Regex;
use serde::{Deserialize, Serialize};
use sqlx::SqlitePool;
use std::collections::HashMap;
use tauri::{AppHandle, Manager, Runtime};

/// Lines sent to the model, at most; lines near likely names are preferred.
const MAX_PROMPT_LINES: usize = 300;
const MAX_LINE_CHARS: usize = 400;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct NameSuggestion {
    pub speaker_id: String,
    pub label: String,
    pub name: String,
    /// The transcript line that supports the suggestion.
    pub evidence: String,
    /// "high" | "medium" | "low"
    pub confidence: String,
    /// "ai" | "rules"
    pub source: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct SuggestionResult {
    pub suggestions: Vec<NameSuggestion>,
    pub ai_used: bool,
    /// Why the summary model could not be used, if it was not.
    pub ai_unavailable_reason: Option<String>,
}

/// One transcript line with its speaker.
pub struct Line {
    pub speaker_id: String,
    pub label: String,
    pub named: bool,
    pub start: f64,
    pub text: String,
}

fn clip(text: &str, max: usize) -> String {
    match text.char_indices().nth(max) {
        Some((i, _)) => format!("{}…", &text[..i]),
        None => text.to_string(),
    }
}

static CAPITALISED_WORD: Lazy<Regex> = Lazy::new(|| Regex::new(r"\b\p{Lu}\p{Ll}{2,}\b").unwrap());

/// Lines likely to mention a name (a capitalised word not opening a sentence)
/// together with their neighbours, which show who answers whom.
pub fn select_lines(lines: &[Line]) -> Vec<usize> {
    let mut keep = vec![false; lines.len()];
    for (i, line) in lines.iter().enumerate() {
        let mentions_name = CAPITALISED_WORD
            .find_iter(&line.text)
            .any(|m| m.start() > 0 && !line.text[..m.start()].trim_end().ends_with(['.', '!', '?']));
        if mentions_name {
            for j in i.saturating_sub(1)..=(i + 1).min(lines.len().saturating_sub(1)) {
                keep[j] = true;
            }
        }
    }
    let selected: Vec<usize> = (0..lines.len()).filter(|&i| keep[i]).collect();
    if selected.is_empty() {
        (0..lines.len().min(MAX_PROMPT_LINES)).collect()
    } else {
        selected.into_iter().take(MAX_PROMPT_LINES).collect()
    }
}

const SYSTEM_PROMPT: &str = "You identify the real names of meeting participants from a transcript. \
Each line is prefixed by its speaker label. Use only explicit evidence: a speaker introducing \
themselves (the name belongs to that speaker), someone being addressed by name (the name usually \
belongs to whoever answers next), thanks or references (\"grazie Marco\", \"as Luca said\": usually \
the previous speaker). Never guess from the topic. Skip speakers without evidence. \
Answer with a JSON array only, no prose: \
[{\"speaker\": \"Speaker 2\", \"name\": \"Marco\", \"evidence\": \"exact transcript line\", \"confidence\": \"high|medium|low\"}]";

pub fn build_prompt(lines: &[Line], selected: &[usize]) -> String {
    let unnamed: Vec<&str> = {
        let mut labels: Vec<&str> = lines.iter().filter(|l| !l.named).map(|l| l.label.as_str()).collect();
        labels.dedup();
        let mut seen = std::collections::HashSet::new();
        labels.retain(|l| seen.insert(*l));
        labels
    };
    let mut prompt = format!(
        "Speakers to identify: {}.\nSpeakers already named are shown by name.\n\nTranscript excerpt:\n",
        unnamed.join(", ")
    );
    let mut previous: Option<usize> = None;
    for &i in selected {
        if previous.is_some_and(|p| i > p + 1) {
            prompt.push_str("…\n");
        }
        let line = &lines[i];
        let mins = (line.start / 60.0) as u64;
        let secs = (line.start % 60.0) as u64;
        prompt.push_str(&format!("[{:02}:{:02}] {}: {}\n", mins, secs, line.label, clip(line.text.trim(), MAX_LINE_CHARS)));
        previous = Some(i);
    }
    prompt
}

#[derive(Deserialize)]
struct RawSuggestion {
    speaker: String,
    name: String,
    #[serde(default)]
    evidence: String,
    #[serde(default)]
    confidence: String,
}

/// Parse the model's answer, keeping only names that occur in the transcript
/// and speakers that exist and are unnamed. One name per speaker.
pub fn parse_suggestions(answer: &str, lines: &[Line]) -> Vec<NameSuggestion> {
    let (Some(start), Some(end)) = (answer.find('['), answer.rfind(']')) else { return Vec::new() };
    if end <= start {
        return Vec::new();
    }
    let raw: Vec<RawSuggestion> = match serde_json::from_str(&answer[start..=end]) {
        Ok(raw) => raw,
        Err(_) => return Vec::new(),
    };
    let transcript = lines.iter().map(|l| l.text.to_lowercase()).collect::<Vec<_>>().join("\n");
    let speakers: HashMap<&str, &Line> = lines.iter().filter(|l| !l.named).map(|l| (l.label.as_str(), l)).collect();
    let rank = |c: &str| match c {
        "high" => 3,
        "medium" => 2,
        _ => 1,
    };
    let mut best: HashMap<String, NameSuggestion> = HashMap::new();
    for r in raw {
        let name = r.name.trim().trim_matches(|c: char| !c.is_alphanumeric()).to_string();
        let Some(line) = speakers.get(r.speaker.trim()) else { continue };
        if name.chars().count() < 2 || !transcript.contains(&name.to_lowercase()) {
            continue;
        }
        let confidence = match r.confidence.to_lowercase().as_str() {
            c @ ("high" | "medium" | "low") => c.to_string(),
            _ => "low".to_string(),
        };
        let suggestion = NameSuggestion {
            speaker_id: line.speaker_id.clone(),
            label: line.label.clone(),
            name,
            evidence: clip(r.evidence.trim(), 200),
            confidence,
            source: "ai".to_string(),
        };
        let replace = best
            .get(&suggestion.speaker_id)
            .map_or(true, |b| rank(&suggestion.confidence) > rank(&b.confidence));
        if replace {
            best.insert(suggestion.speaker_id.clone(), suggestion);
        }
    }
    let mut out: Vec<_> = best.into_values().collect();
    out.sort_by(|a, b| a.label.cmp(&b.label));
    out
}

static SELF_INTRO: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?i:\b(?:mi chiamo|il mio nome è|sono|my name is|i'm|i am|this is|here is|qui è|parla))\s+(\p{Lu}\p{Ll}{2,})").unwrap()
});

/// Words that follow "sono"/"I am" capitalised without being names.
const NOT_NAMES: &[&str] = &["Io", "Qui", "Molto", "Tanto", "Sicuro", "Certo", "Sorry", "Not", "Just", "Here", "Very", "Sure", "The"];

/// Self-introductions only: the name belongs to the speaker of the line.
pub fn rule_suggestions(lines: &[Line]) -> Vec<NameSuggestion> {
    let mut found: HashMap<String, NameSuggestion> = HashMap::new();
    for line in lines.iter().filter(|l| !l.named) {
        if found.contains_key(&line.speaker_id) {
            continue;
        }
        if let Some(name) = SELF_INTRO
            .captures(&line.text)
            .and_then(|c| c.get(1))
            .map(|m| m.as_str().to_string())
            .filter(|n| !NOT_NAMES.contains(&n.as_str()))
        {
            found.insert(
                line.speaker_id.clone(),
                NameSuggestion {
                    speaker_id: line.speaker_id.clone(),
                    label: line.label.clone(),
                    name,
                    evidence: clip(line.text.trim(), 200),
                    confidence: "medium".to_string(),
                    source: "rules".to_string(),
                },
            );
        }
    }
    let mut out: Vec<_> = found.into_values().collect();
    out.sort_by(|a, b| a.label.cmp(&b.label));
    out
}

async fn ask_summary_model<R: Runtime>(app: &AppHandle<R>, pool: &SqlitePool, prompt: &str) -> Result<String> {
    let setting = SettingsRepository::get_model_config(pool)
        .await?
        .ok_or_else(|| anyhow!("no summary model is configured"))?;
    let provider = LLMProvider::from_str(&setting.provider).map_err(|e| anyhow!(e))?;
    let (endpoint, api_key, max_tokens, temperature, top_p) = if provider == LLMProvider::CustomOpenAI {
        let config = SettingsRepository::get_custom_openai_config(pool)
            .await?
            .ok_or_else(|| anyhow!("the custom OpenAI endpoint is not configured"))?;
        (Some(config.endpoint), config.api_key.unwrap_or_default(), config.max_tokens.map(|t| t as u32), config.temperature, config.top_p)
    } else if provider == LLMProvider::Ollama || provider == LLMProvider::BuiltInAI {
        (None, String::new(), None, None, None)
    } else {
        let key = SettingsRepository::get_api_key(pool, &setting.provider)
            .await?
            .filter(|k| !k.trim().is_empty())
            .ok_or_else(|| anyhow!("no API key for {}", setting.provider))?;
        (None, key, None, None, None)
    };
    let model = if provider == LLMProvider::CustomOpenAI {
        SettingsRepository::get_custom_openai_config(pool).await?.map(|c| c.model).unwrap_or(setting.model)
    } else {
        setting.model
    };
    let app_data_dir = app.path().app_data_dir().ok();
    let completion = generate_summary(
        &reqwest::Client::new(),
        &provider,
        &model,
        &api_key,
        SYSTEM_PROMPT,
        prompt,
        setting.ollama_endpoint.as_deref(),
        endpoint.as_deref(),
        max_tokens,
        temperature.or(Some(0.1)),
        top_p,
        app_data_dir.as_ref(),
        None,
    )
    .await
    .map_err(|e| anyhow!(e))?;
    Ok(completion.content)
}

async fn meeting_lines(pool: &SqlitePool, meeting_id: &str) -> Result<Vec<Line>> {
    let speakers = super::repository::SpeakerRepository::meeting_speakers(pool, meeting_id).await?;
    let by_id: HashMap<String, (String, bool)> =
        speakers.into_iter().map(|s| (s.speaker_id, (s.label, s.name.is_some() || s.is_self))).collect();
    let rows: Vec<(Option<String>, Option<f64>, String)> = sqlx::query_as(
        "SELECT speaker_id, audio_start_time, transcript FROM transcripts
         WHERE meeting_id = ? ORDER BY COALESCE(audio_start_time, 0)",
    )
    .bind(meeting_id)
    .fetch_all(pool)
    .await?;
    Ok(rows
        .into_iter()
        .filter_map(|(speaker_id, start, text)| {
            let speaker_id = speaker_id?;
            let (label, named) = by_id.get(&speaker_id)?.clone();
            Some(Line { speaker_id, label, named, start: start.unwrap_or(0.0), text })
        })
        .collect())
}

pub async fn suggest_names<R: Runtime>(app: &AppHandle<R>, pool: &SqlitePool, meeting_id: &str) -> Result<SuggestionResult> {
    let lines = meeting_lines(pool, meeting_id).await?;
    if !lines.iter().any(|l| !l.named) {
        return Ok(SuggestionResult { suggestions: Vec::new(), ai_used: false, ai_unavailable_reason: None });
    }
    let rules = rule_suggestions(&lines);
    let prompt = build_prompt(&lines, &select_lines(&lines));
    match ask_summary_model(app, pool, &prompt).await {
        Ok(answer) => {
            let mut suggestions = parse_suggestions(&answer, &lines);
            // Keep rule-based self-introductions for speakers the model skipped.
            for r in rules {
                if !suggestions.iter().any(|s| s.speaker_id == r.speaker_id) {
                    suggestions.push(r);
                }
            }
            info!("Speaker name suggestions: {} (summary model)", suggestions.len());
            Ok(SuggestionResult { suggestions, ai_used: true, ai_unavailable_reason: None })
        }
        Err(e) => {
            warn!("Speaker name suggestions without summary model: {}", e);
            Ok(SuggestionResult { suggestions: rules, ai_used: false, ai_unavailable_reason: Some(e.to_string()) })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(id: &str, label: &str, named: bool, start: f64, text: &str) -> Line {
        Line { speaker_id: id.into(), label: label.into(), named, start, text: text.into() }
    }

    fn sample() -> Vec<Line> {
        vec![
            line("a", "Speaker 1", false, 0.0, "Buongiorno a tutti, sono Giulia e oggi coordino io."),
            line("b", "Speaker 2", false, 5.0, "Ciao Giulia. Partiamo dal budget."),
            line("a", "Speaker 1", false, 9.0, "Va bene. Marco, tu cosa ne pensi?"),
            line("c", "Speaker 3", false, 12.0, "Secondo me possiamo rimandare."),
            line("me", "Cesare", true, 15.0, "Sono d'accordo con te."),
        ]
    }

    #[test]
    fn rules_find_self_introductions_only() {
        let s = rule_suggestions(&sample());
        assert_eq!(s.len(), 1);
        assert_eq!((s[0].label.as_str(), s[0].name.as_str()), ("Speaker 1", "Giulia"));
    }

    #[test]
    fn parses_model_answer_and_rejects_invented_or_unknown() {
        let answer = r#"Here you go:
        [{"speaker": "Speaker 1", "name": "Giulia", "evidence": "sono Giulia", "confidence": "high"},
         {"speaker": "Speaker 3", "name": "Marco", "evidence": "Marco, tu cosa ne pensi?", "confidence": "medium"},
         {"speaker": "Speaker 2", "name": "Roberto", "evidence": "made up", "confidence": "high"},
         {"speaker": "Speaker 9", "name": "Giulia", "confidence": "high"},
         {"speaker": "Cesare", "name": "Giulia", "confidence": "high"}]"#;
        let s = parse_suggestions(answer, &sample());
        let pairs: Vec<_> = s.iter().map(|s| (s.label.as_str(), s.name.as_str(), s.confidence.as_str())).collect();
        assert_eq!(pairs, [("Speaker 1", "Giulia", "high"), ("Speaker 3", "Marco", "medium")]);
        assert!(parse_suggestions("no json here", &sample()).is_empty());
    }

    #[test]
    fn prompt_focuses_on_lines_with_names_and_their_neighbours() {
        let mut lines = sample();
        lines.insert(0, line("b", "Speaker 2", false, 0.0, "ok"));
        for i in 0..20 {
            lines.push(line("c", "Speaker 3", false, 20.0 + i as f64, "parliamo dei numeri del trimestre"));
        }
        lines.push(line("b", "Speaker 2", false, 60.0, "Grazie Luca per il lavoro."));
        let selected = select_lines(&lines);
        assert!(selected.len() < lines.len());
        let prompt = build_prompt(&lines, &selected);
        assert!(prompt.contains("Speakers to identify: Speaker 2, Speaker 1, Speaker 3."));
        assert!(prompt.contains("Grazie Luca"));
        assert!(prompt.contains("…"));
        assert!(!prompt.contains("Cesare:") || prompt.contains("Cesare: Sono d'accordo"));
    }
}

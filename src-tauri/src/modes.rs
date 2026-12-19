//! Dictation modes, chosen by voice, that clean a transcription with a local
//! Ollama model before it is pasted.
//!
//! Each `*.md` file in `<app data>/modes/` is one mode. Its frontmatter names
//! the mode; the body is the cleanup prompt, sent as the system message:
//!
//! ```markdown
//! ---
//! name: Slack
//! aliases: [eslack, slac]   # optional: how the speech model may spell it
//! model: qwen2.5:3b         # optional
//! ---
//! Convierte la transcripción en un mensaje breve de Slack...
//! ```
//!
//! Two voice commands drive it:
//!
//! - **"Modo <name>"** at the very start picks a mode (its name, any alias or
//!   its file name; case, accents and punctuation ignored). The command is
//!   removed before cleaning. A "Modo <word>" that names no mode is ordinary
//!   speech, and the whole text is pasted as is.
//! - **"Activa traducción"** at the very end translates the result to English,
//!   with or without a mode.
//!
//! With neither command, nothing here runs. When a command can't be carried
//! out (Ollama down, timeout, empty reply), the text without the commands is
//! pasted and the caller raises the post-processing notice.

use crate::settings::{PostProcessApiFormat, PostProcessProvider};
use log::{debug, warn};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tauri::AppHandle;

/// Folder inside the app data directory that holds the mode files.
const MODES_DIR_NAME: &str = "modes";
/// Ollama's OpenAI-compatible endpoint on its default port.
pub const DEFAULT_OLLAMA_URL: &str = "http://localhost:11434/v1";
/// Used when a mode doesn't name a model, and for translation without a mode.
pub const DEFAULT_MODEL: &str = "qwen2.5:3b";
/// Long enough for Ollama to load a small model cold; a server that isn't
/// running refuses the connection at once, so this only bounds a stuck one.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(15);
const MAX_TIMEOUT_SECS: u64 = 120;

/// The word that opens a mode command.
const MODE_KEYWORD: &str = "modo";
/// Closing phrases that ask for an English translation, normalized.
const TRANSLATE_COMMANDS: &[&[&str]] = &[
    &["activa", "traduccion"],
    &["activar", "traduccion"],
    &["activa", "la", "traduccion"],
    &["activar", "la", "traduccion"],
];

/// Appended to a mode's prompt when translation is asked for.
const TRANSLATE_AFTER_MODE: &str = "\n\nPor último, traduce el texto resultante al inglés, \
con un tono natural. Devuelve SOLO el texto final en inglés, sin explicaciones.";

/// Used when translation is asked for without a mode.
const TRANSLATE_ONLY_PROMPT: &str = "Eres un traductor. Recibes una transcripción de voz \
en español. Quita muletillas y titubeos (eh, este, pues, o sea, bueno), corrige la puntuación \
y tradúcela a un inglés natural, conservando el tono y el significado. No añadas nada que no \
se haya dicho y no respondas al contenido. Devuelve SOLO la traducción en inglés.";

/// One dictation mode, parsed from a Markdown file.
#[derive(Debug, Clone, PartialEq)]
pub struct Mode {
    /// The file name without `.md`; also accepted after "Modo".
    pub id: String,
    pub name: String,
    /// Other spellings accepted after "Modo".
    pub aliases: Vec<String>,
    pub model: String,
    pub ollama_url: String,
    pub timeout: Duration,
    /// The cleanup prompt (the file body).
    pub prompt: String,
}

/// `<app data>/modes`.
pub fn modes_dir(app: &AppHandle) -> Option<PathBuf> {
    crate::portable::app_data_dir(app)
        .ok()
        .map(|dir| dir.join(MODES_DIR_NAME))
}

// ---------------------------------------------------------------------------
// Parsing mode files
// ---------------------------------------------------------------------------

/// Removes a trailing `# comment` that is outside quotes.
fn strip_comment(value: &str) -> &str {
    let mut quote: Option<char> = None;
    let mut prev_is_space = true;
    for (i, c) in value.char_indices() {
        match quote {
            Some(q) if c == q => quote = None,
            Some(_) => {}
            None if c == '"' || c == '\'' => quote = Some(c),
            None if c == '#' && prev_is_space => return value[..i].trim_end(),
            None => {}
        }
        prev_is_space = c.is_whitespace();
    }
    value
}

fn unquote(value: &str) -> String {
    let v = value.trim();
    for q in ['"', '\''] {
        if v.len() >= 2 && v.starts_with(q) && v.ends_with(q) {
            return v[1..v.len() - 1].to_string();
        }
    }
    v.to_string()
}

/// `[a, "b c", d]` → `["a", "b c", "d"]`. Commas inside quotes are kept.
fn parse_inline_list(value: &str) -> Vec<String> {
    let inner = value.trim().trim_start_matches('[').trim_end_matches(']');
    let mut items = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    for c in inner.chars() {
        match quote {
            Some(q) if c == q => {
                quote = None;
                current.push(c);
            }
            Some(_) => current.push(c),
            None if c == '"' || c == '\'' => {
                quote = Some(c);
                current.push(c);
            }
            None if c == ',' => {
                items.push(unquote(&current));
                current.clear();
            }
            None => current.push(c),
        }
    }
    items.push(unquote(&current));
    items.retain(|item| !item.is_empty());
    items
}

/// Splits `---\n<frontmatter>\n---\n<body>`.
fn split_frontmatter(contents: &str) -> Result<(&str, &str), String> {
    let contents = contents.strip_prefix('\u{FEFF}').unwrap_or(contents);
    let rest = contents
        .strip_prefix("---")
        .and_then(|r| r.strip_prefix('\n').or_else(|| r.strip_prefix("\r\n")))
        .ok_or("the file must start with a '---' line")?;
    let mut offset = 0;
    for line in rest.split_inclusive('\n') {
        if line.trim_end() == "---" {
            return Ok((&rest[..offset], &rest[offset + line.len()..]));
        }
        offset += line.len();
    }
    Err("the frontmatter has no closing '---' line".to_string())
}

/// Parses one mode file. `id` is the file name without `.md`.
pub fn parse_mode(id: &str, contents: &str) -> Result<Mode, String> {
    let (frontmatter, body) = split_frontmatter(contents)?;

    let mut name: Option<String> = None;
    let mut aliases: Vec<String> = Vec::new();
    let mut model: Option<String> = None;
    let mut ollama_url: Option<String> = None;
    let mut timeout = DEFAULT_TIMEOUT;
    // The key whose value continues as `- item` lines below it.
    let mut list_key: Option<String> = None;

    for raw_line in frontmatter.lines() {
        let line = strip_comment(raw_line);
        if line.trim().is_empty() {
            continue;
        }

        if let Some(item) = line.trim_start().strip_prefix("- ") {
            match list_key.as_deref() {
                Some("aliases") => {
                    let item = unquote(item);
                    if !item.is_empty() {
                        aliases.push(item);
                    }
                }
                Some(_) => {} // a list under an unknown key, already warned about
                None => return Err(format!("unexpected list item: '{}'", line.trim())),
            }
            continue;
        }

        let (key, value) = line
            .split_once(':')
            .ok_or_else(|| format!("expected 'key: value', got '{}'", line.trim()))?;
        let key = key.trim().to_lowercase();
        let value = value.trim();
        list_key = None;

        match key.as_str() {
            "name" => name = Some(unquote(value)).filter(|v| !v.is_empty()),
            "model" => model = Some(unquote(value)).filter(|v| !v.is_empty()),
            "ollama_url" => ollama_url = Some(unquote(value)).filter(|v| !v.is_empty()),
            "timeout" => {
                let secs: u64 = unquote(value)
                    .trim_end_matches('s')
                    .parse()
                    .map_err(|_| format!("timeout must be a number of seconds, got '{value}'"))?;
                if secs == 0 || secs > MAX_TIMEOUT_SECS {
                    return Err(format!(
                        "timeout must be between 1 and {MAX_TIMEOUT_SECS} seconds"
                    ));
                }
                timeout = Duration::from_secs(secs);
            }
            "aliases" => {
                if value.is_empty() {
                    list_key = Some(key);
                } else if value.starts_with('[') {
                    aliases.extend(parse_inline_list(value));
                } else {
                    aliases.push(unquote(value));
                }
            }
            other => {
                warn!("Mode '{id}': ignoring unknown key '{other}'");
                if value.is_empty() {
                    list_key = Some(key);
                }
            }
        }
    }

    let prompt = body.trim().to_string();
    if prompt.is_empty() {
        return Err("the cleanup prompt (the text after the frontmatter) is empty".to_string());
    }

    Ok(Mode {
        id: id.to_string(),
        name: name.unwrap_or_else(|| id.to_string()),
        aliases,
        model: model.unwrap_or_else(|| DEFAULT_MODEL.to_string()),
        ollama_url: ollama_url.unwrap_or_else(|| DEFAULT_OLLAMA_URL.to_string()),
        timeout,
        prompt,
    })
}

/// A mode file that couldn't be read or parsed. Logged when loading; the
/// fields are for the settings page that will list them.
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct ModeError {
    pub path: PathBuf,
    pub message: String,
}

/// Loads every `*.md` file in `dir`, sorted by file name. Files whose name
/// starts with `_` or `.` (notes, drafts) and `README.md` are skipped. A
/// missing folder means no modes.
pub fn load_modes(dir: &Path) -> (Vec<Mode>, Vec<ModeError>) {
    let mut modes = Vec::new();
    let mut errors = Vec::new();

    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return (modes, errors),
        Err(e) => {
            errors.push(ModeError {
                path: dir.to_path_buf(),
                message: e.to_string(),
            });
            return (modes, errors);
        }
    };

    let mut paths: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| {
            let is_md = path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("md"));
            let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            is_md
                && path.is_file()
                && !file_name.starts_with('_')
                && !file_name.starts_with('.')
                && !file_name.eq_ignore_ascii_case("readme.md")
        })
        .collect();
    paths.sort();

    for path in paths {
        let id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_string();
        let result = std::fs::read_to_string(&path)
            .map_err(|e| e.to_string())
            .and_then(|contents| parse_mode(&id, &contents));
        match result {
            Ok(mode) => modes.push(mode),
            Err(message) => {
                warn!("Skipping mode file {}: {}", path.display(), message);
                errors.push(ModeError { path, message });
            }
        }
    }

    (modes, errors)
}

// ---------------------------------------------------------------------------
// Voice commands
// ---------------------------------------------------------------------------

/// Lowercase, accents folded, letters and digits only: "E-mail," → "email",
/// "Traducción." → "traduccion".
fn normalize_word(word: &str) -> String {
    word.chars()
        .flat_map(char::to_lowercase)
        .map(|c| match c {
            'á' | 'à' | 'ä' | 'â' => 'a',
            'é' | 'è' | 'ë' | 'ê' => 'e',
            'í' | 'ì' | 'ï' | 'î' => 'i',
            'ó' | 'ò' | 'ö' | 'ô' => 'o',
            'ú' | 'ù' | 'ü' | 'û' => 'u',
            'ñ' => 'n',
            other => other,
        })
        .filter(|c| c.is_alphanumeric())
        .collect()
}

/// A word of the transcription: its byte span and normalized form. Pure
/// punctuation ("—") is left out.
struct Word {
    start: usize,
    end: usize,
    norm: String,
}

fn words(text: &str) -> Vec<Word> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    let mut push = |s: usize, e: usize| {
        let norm = normalize_word(&text[s..e]);
        if !norm.is_empty() {
            out.push(Word {
                start: s,
                end: e,
                norm,
            });
        }
    };
    for (i, c) in text.char_indices() {
        match (c.is_whitespace(), start) {
            (false, None) => start = Some(i),
            (true, Some(s)) => {
                push(s, i);
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        push(s, text.len());
    }
    out
}

fn phrase_words(phrase: &str) -> Vec<String> {
    phrase
        .split_whitespace()
        .map(normalize_word)
        .filter(|w| !w.is_empty())
        .collect()
}

fn starts_with_words(words: &[Word], phrase: &[String]) -> bool {
    !phrase.is_empty()
        && words.len() >= phrase.len()
        && words.iter().zip(phrase).all(|(w, p)| &w.norm == p)
}

/// Separators dropped between a command and the rest of the text. Opening
/// `¿` / `¡` stay: they belong to the next sentence.
fn is_separator(c: char) -> bool {
    c.is_whitespace() || matches!(c, ',' | '.' | ':' | ';' | '-' | '–' | '—' | '…')
}

/// Upper-cases the first letter, which followed the removed command.
fn capitalize_first(text: &str) -> String {
    let mut chars = text.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars).collect(),
        None => String::new(),
    }
}

/// What a dictation asked for by voice.
#[derive(Debug, Clone, PartialEq)]
pub struct Dictation {
    pub mode: Option<Mode>,
    pub translate: bool,
    /// The transcription without the spoken commands.
    pub text: String,
}

impl Dictation {
    /// Whether any voice command was found.
    pub fn has_command(&self) -> bool {
        self.mode.is_some() || self.translate
    }

    /// Short label for history and logs: "Slack", "Slack → inglés", "→ inglés".
    pub fn label(&self) -> String {
        match (&self.mode, self.translate) {
            (Some(mode), true) => format!("{} → inglés", mode.name),
            (Some(mode), false) => mode.name.clone(),
            (None, _) => "→ inglés".to_string(),
        }
    }

    /// The system prompt to send, if any command needs the model.
    pub fn system_prompt(&self) -> Option<String> {
        match (&self.mode, self.translate) {
            (Some(mode), true) => Some(format!("{}{}", mode.prompt, TRANSLATE_AFTER_MODE)),
            (Some(mode), false) => Some(mode.prompt.clone()),
            (None, true) => Some(TRANSLATE_ONLY_PROMPT.to_string()),
            (None, false) => None,
        }
    }

    fn model(&self) -> &str {
        self.mode
            .as_ref()
            .map_or(DEFAULT_MODEL, |m| m.model.as_str())
    }

    fn ollama_url(&self) -> &str {
        self.mode
            .as_ref()
            .map_or(DEFAULT_OLLAMA_URL, |m| m.ollama_url.as_str())
    }

    fn timeout(&self) -> Duration {
        self.mode.as_ref().map_or(DEFAULT_TIMEOUT, |m| m.timeout)
    }
}

/// Finds "Modo <mode>" at the start and "Activa traducción" at the end.
pub fn parse_commands(transcription: &str, modes: &[Mode]) -> Dictation {
    let mut text = transcription.trim();
    let mut mode: Option<Mode> = None;

    // "Modo <name>": the longest name or alias that follows wins, so
    // "Modo correo formal" beats a mode called "correo".
    let ws = words(text);
    if ws.first().is_some_and(|w| w.norm == MODE_KEYWORD) {
        let after_keyword = &ws[1..];
        let best = modes
            .iter()
            .flat_map(|m| {
                std::iter::once(m.id.as_str())
                    .chain(std::iter::once(m.name.as_str()))
                    .chain(m.aliases.iter().map(String::as_str))
                    .map(move |phrase| (m, phrase_words(phrase)))
            })
            .filter(|(_, phrase)| starts_with_words(after_keyword, phrase))
            .max_by_key(|(_, phrase)| phrase.len());
        if let Some((m, phrase)) = best {
            let command_end = after_keyword[phrase.len() - 1].end;
            text = text[command_end..].trim_start_matches(is_separator);
            mode = Some(m.clone());
        }
    }

    // "… Activa traducción." as the closing words.
    let mut translate = false;
    let ws = words(text);
    for command in TRANSLATE_COMMANDS {
        if ws.len() >= command.len()
            && ws[ws.len() - command.len()..]
                .iter()
                .zip(command.iter())
                .all(|(w, c)| w.norm == *c)
        {
            let command_start = ws[ws.len() - command.len()].start;
            text = text[..command_start].trim_end_matches(|c: char| {
                c.is_whitespace() || matches!(c, ',' | ';' | ':' | '-' | '–' | '—')
            });
            translate = true;
            break;
        }
    }

    let text = if mode.is_some() {
        capitalize_first(text)
    } else {
        text.to_string()
    };
    Dictation {
        mode,
        translate,
        text,
    }
}

/// Reads the voice commands in `transcription`. The mode files are only
/// read when the text starts with "Modo".
pub fn resolve_commands(app: &AppHandle, transcription: &str) -> Dictation {
    let starts_with_mode = words(transcription)
        .first()
        .is_some_and(|w| w.norm == MODE_KEYWORD);
    let modes = if starts_with_mode {
        modes_dir(app)
            .map(|dir| load_modes(&dir).0)
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let dictation = parse_commands(transcription, &modes);
    if starts_with_mode && dictation.mode.is_none() {
        debug!("Text starts with 'Modo' but names no mode; pasting it as is");
    }
    if dictation.has_command() {
        debug!("Voice command: {}", dictation.label());
    }
    dictation
}

// ---------------------------------------------------------------------------
// Running a command
// ---------------------------------------------------------------------------

fn ollama_provider(base_url: &str) -> PostProcessProvider {
    PostProcessProvider {
        id: "dictation_mode".to_string(),
        label: "Ollama".to_string(),
        base_url: base_url.to_string(),
        allow_base_url_edit: false,
        models_endpoint: None,
        supports_structured_output: false,
        api_format: PostProcessApiFormat::OpenAi,
    }
}

/// Strips a leading `<think>…</think>` block and zero-width characters.
fn clean_reply(reply: &str) -> String {
    let mut text = reply.trim_start();
    if let Some(rest) = text.strip_prefix("<think>") {
        if let Some(end) = rest.find("</think>") {
            text = &rest[end + "</think>".len()..];
        }
    }
    text.replace(['\u{200B}', '\u{200C}', '\u{200D}', '\u{FEFF}'], "")
        .trim()
        .to_string()
}

/// Sends the dictation's text to Ollama with the prompt its commands call
/// for. `Err` means `dictation.text` should be pasted as is.
pub async fn apply(dictation: &Dictation) -> Result<String, String> {
    let Some(system_prompt) = dictation.system_prompt() else {
        return Err("no command to apply".to_string());
    };
    if dictation.text.trim().is_empty() {
        return Err("nothing to process after the commands".to_string());
    }
    let provider = ollama_provider(dictation.ollama_url());
    let request = crate::llm_client::send_chat_completion_with_schema(
        &provider,
        String::new(),
        dictation.model(),
        dictation.text.clone(),
        Some(system_prompt),
        None,
        false,
    );
    let timeout = dictation.timeout();
    let reply = match tokio::time::timeout(timeout, request).await {
        Err(_) => return Err(format!("no reply within {timeout:?}")),
        Ok(Err(e)) => return Err(e),
        Ok(Ok(None)) => return Err("the reply had no content".to_string()),
        Ok(Ok(Some(reply))) => reply,
    };
    let cleaned = clean_reply(&reply);
    if cleaned.is_empty() {
        return Err("the reply was empty".to_string());
    }
    Ok(cleaned)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    const FULL: &str = "---\n\
name: Correo formal   # comment\n\
aliases: [mail, \"e-mail\", 'imeil']\n\
model: llama3.2:3b\n\
timeout: 5\n\
apps: [Mail]\n\
---\n\
\n\
Limpia esto.\n\
# Not a comment: part of the prompt\n";

    #[test]
    fn parses_every_field() {
        let mode = parse_mode("correo", FULL).unwrap();
        assert_eq!(mode.id, "correo");
        assert_eq!(mode.name, "Correo formal");
        assert_eq!(mode.aliases, vec!["mail", "e-mail", "imeil"]);
        assert_eq!(mode.model, "llama3.2:3b");
        assert_eq!(mode.timeout, Duration::from_secs(5));
        assert_eq!(mode.ollama_url, DEFAULT_OLLAMA_URL);
        assert_eq!(
            mode.prompt,
            "Limpia esto.\n# Not a comment: part of the prompt"
        );
    }

    #[test]
    fn defaults_and_block_lists() {
        let mode = parse_mode(
            "notas",
            "---\r\napps:\r\n  - Obsidian\r\naliases:\r\n  - nota\r\n  - \"apuntes\"\r\n---\r\nOrdena las ideas.\r\n",
        )
        .unwrap();
        assert_eq!(mode.name, "notas");
        assert_eq!(mode.aliases, vec!["nota", "apuntes"]);
        assert_eq!(mode.model, DEFAULT_MODEL);
        assert_eq!(mode.timeout, DEFAULT_TIMEOUT);
        assert_eq!(mode.prompt, "Ordena las ideas.");
    }

    #[test]
    fn rejects_bad_files() {
        assert!(parse_mode("a", "no frontmatter").is_err());
        assert!(parse_mode("a", "---\nname: x\n").is_err());
        assert!(parse_mode("a", "---\nname: x\n---\n   \n").is_err());
        assert!(parse_mode("a", "---\ntimeout: soon\n---\nP").is_err());
        assert!(parse_mode("a", "---\ntimeout: 0\n---\nP").is_err());
        assert!(parse_mode("a", "---\njust text\n---\nP").is_err());
    }

    fn mode(id: &str, name: &str, aliases: &[&str]) -> Mode {
        parse_mode(
            id,
            &format!(
                "---\nname: {name}\naliases: [{}]\n---\nPrompt de {id}",
                aliases.join(", ")
            ),
        )
        .unwrap()
    }

    fn modes() -> Vec<Mode> {
        vec![
            mode("email", "Email", &["correo", "e-mail", "imeil"]),
            mode("slack", "Slack", &["eslack"]),
            mode("prompt", "Prompt", &["promt"]),
            mode("formal", "Correo formal", &[]),
        ]
    }

    fn parse(text: &str) -> (Option<String>, bool, String) {
        let d = parse_commands(text, &modes());
        (d.mode.map(|m| m.id), d.translate, d.text)
    }

    #[test]
    fn mode_command_at_start() {
        assert_eq!(
            parse("Modo Slack. hola, mándame la aprobación."),
            (
                Some("slack".into()),
                false,
                "Hola, mándame la aprobación.".into()
            )
        );
        // Case, accents, punctuation and aliases are ignored.
        assert_eq!(
            parse("modo E-mail: te escribo para confirmar"),
            (
                Some("email".into()),
                false,
                "Te escribo para confirmar".into()
            )
        );
        assert_eq!(
            parse("Modo eslack, ¿me pasas el link?").2,
            "¿me pasas el link?"
        );
        // The longest matching name wins.
        assert_eq!(
            parse("Modo correo formal. Estimado Juan").0,
            Some("formal".into())
        );
        assert_eq!(parse("Modo correo. Hola Juan").0, Some("email".into()));
    }

    #[test]
    fn unknown_mode_or_late_mode_is_plain_text() {
        let text = "Modo viernes: hoy salimos temprano.";
        assert_eq!(parse(text), (None, false, text.into()));
        let text = "Cambia el modo slack del canal.";
        assert_eq!(parse(text), (None, false, text.into()));
        assert_eq!(parse("Modo").0, None);
    }

    #[test]
    fn translate_command_at_end() {
        assert_eq!(
            parse("Modo Slack. Hola, mándame los documentos. Activa traducción."),
            (
                Some("slack".into()),
                true,
                "Hola, mándame los documentos.".into()
            )
        );
        assert_eq!(
            parse("mándame los documentos, activa la traducción"),
            (None, true, "mándame los documentos".into())
        );
        assert!(parse("Nos vemos mañana activar traducción").1);
        // Only as the closing words.
        let text = "Activa traducción en los ajustes, por favor.";
        assert_eq!(parse(text), (None, false, text.into()));
        // An unknown mode stays in the text, but translation still applies.
        assert_eq!(
            parse("Modo viernes, salimos ya. Activa traducción."),
            (None, true, "Modo viernes, salimos ya.".into())
        );
    }

    #[test]
    fn no_command_leaves_text_alone() {
        let d = parse_commands("  hola qué tal  ", &modes());
        assert!(!d.has_command());
        assert_eq!(d.text, "hola qué tal");
        assert_eq!(d.system_prompt(), None);
    }

    #[test]
    fn prompts_and_labels() {
        let d = parse_commands("Modo Slack hola. Activa traducción", &modes());
        assert_eq!(d.label(), "Slack → inglés");
        let prompt = d.system_prompt().unwrap();
        assert!(prompt.starts_with("Prompt de slack"));
        assert!(prompt.contains("traduce el texto resultante al inglés"));

        let d = parse_commands("hola. Activa traducción", &modes());
        assert_eq!(d.label(), "→ inglés");
        assert_eq!(d.system_prompt().unwrap(), TRANSLATE_ONLY_PROMPT);
        assert_eq!(d.model(), DEFAULT_MODEL);
    }

    #[test]
    fn loads_folder_in_order_and_reports_errors() {
        let dir = std::env::temp_dir().join(format!("handy-modes-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("b.md"), "---\nname: B\n---\nP").unwrap();
        std::fs::write(dir.join("a.md"), "---\nname: A\n---\nP").unwrap();
        std::fs::write(dir.join("_draft.md"), "---\nname: D\n---\nP").unwrap();
        std::fs::write(dir.join("README.md"), "docs").unwrap();
        std::fs::write(dir.join("notes.txt"), "ignored").unwrap();
        std::fs::write(dir.join("broken.md"), "no frontmatter").unwrap();

        let (modes, errors) = load_modes(&dir);
        let names: Vec<_> = modes.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, vec!["A", "B"]);
        assert_eq!(errors.len(), 1);
        assert!(errors[0].path.ends_with("broken.md"));

        std::fs::remove_dir_all(&dir).unwrap();
        assert!(load_modes(&dir).0.is_empty());
    }

    /// Serves one canned HTTP response and returns the base URL.
    fn one_shot_server(status: &str, body: &str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let response = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 8192];
                let _ = stream.read(&mut buf);
                let _ = stream.write_all(response.as_bytes());
            }
        });
        format!("http://{addr}/v1")
    }

    fn dictation_at(url: &str) -> Dictation {
        let mut m = mode("m", "M", &[]);
        m.ollama_url = url.to_string();
        m.timeout = Duration::from_secs(3);
        Dictation {
            mode: Some(m),
            translate: false,
            text: "eh nos vemos mañana".to_string(),
        }
    }

    #[tokio::test]
    async fn applies_reply_and_strips_think_block() {
        let body = r#"{"choices":[{"message":{"role":"assistant","content":"<think>hmm</think>\n Nos vemos mañana. "}}]}"#;
        let url = one_shot_server("200 OK", body);
        let text = apply(&dictation_at(&url)).await;
        assert_eq!(text.unwrap(), "Nos vemos mañana.");
    }

    #[tokio::test]
    async fn fails_when_ollama_is_down() {
        // Bind then drop to get a port nothing listens on.
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let url = format!("http://127.0.0.1:{port}/v1");
        assert!(apply(&dictation_at(&url)).await.is_err());
    }

    #[tokio::test]
    async fn fails_on_http_error_empty_reply_or_nothing_to_send() {
        let url = one_shot_server("500 Internal Server Error", r#"{"error":"boom"}"#);
        assert!(apply(&dictation_at(&url)).await.is_err());

        let body = r#"{"choices":[{"message":{"role":"assistant","content":"   "}}]}"#;
        let url = one_shot_server("200 OK", body);
        assert!(apply(&dictation_at(&url)).await.is_err());

        let mut empty = dictation_at("http://127.0.0.1:9/v1");
        empty.text = "  ".to_string();
        assert!(apply(&empty).await.is_err());
    }

    #[tokio::test]
    async fn times_out_on_a_silent_server() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        // Accept and hold the connection without answering.
        let hold = thread::spawn(move || {
            let conn = listener.accept();
            thread::sleep(Duration::from_secs(3));
            drop(conn);
        });
        let mut d = dictation_at(&url);
        if let Some(m) = d.mode.as_mut() {
            m.timeout = Duration::from_millis(300);
        }
        let err = apply(&d).await.unwrap_err();
        assert!(err.contains("no reply"), "{err}");
        hold.join().unwrap();
    }
}

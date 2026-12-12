use std::cmp::Ordering;
use std::fmt;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const GITHUB_OWNER: &str = "Tokeii0";
pub const GITHUB_REPO: &str = "LovelyPNG";
pub const GITHUB_REPO_URL: &str = "https://github.com/Tokeii0/LovelyPNG";
pub const GITHUB_RELEASES_URL: &str = "https://github.com/Tokeii0/LovelyPNG/releases";

const MAX_API_RESPONSE_BYTES: usize = 4 * 1024 * 1024;
const MAX_DOWNLOAD_ASSET_BYTES: u64 = 512 * 1024 * 1024;

// ---------------------------------------------------------------------------
// SemVer parsing and comparison
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pub pre: Option<String>,
}

impl SemVer {
    /// Parses a SemVer string such as `"0.0.1"`, `"v0.0.2-beta.1"`, or `"V1.2.3+build.42"`.
    /// Strips optional leading `v`/`V`, parses `major.minor.patch`, captures optional
    /// `-prerelease`, and ignores optional `+build` metadata.
    pub fn parse(tag: &str) -> Option<Self> {
        let trimmed = tag.trim();
        let stripped = trimmed
            .strip_prefix('v')
            .or_else(|| trimmed.strip_prefix('V'))
            .unwrap_or(trimmed);

        // Ignore optional `+build` metadata.
        let without_build = stripped.split_once('+').map_or(stripped, |(left, _)| left);

        let (core, pre) = match without_build.split_once('-') {
            Some((left, right)) => {
                if right.is_empty() || right.split('.').any(|seg| seg.is_empty()) {
                    return None;
                }
                (left, Some(right.to_string()))
            }
            None => (without_build, None),
        };

        let mut parts = core.split('.');
        let major_str = parts.next()?;
        let minor_str = parts.next()?;
        let patch_str = parts.next()?;
        if parts.next().is_some() {
            return None;
        }

        let parse_num = |s: &str| -> Option<u64> {
            if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            s.parse::<u64>().ok()
        };

        Some(Self {
            major: parse_num(major_str)?,
            minor: parse_num(minor_str)?,
            patch: parse_num(patch_str)?,
            pre,
        })
    }
}

impl fmt::Display for SemVer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.pre {
            Some(pre) => write!(f, "{}.{}.{}-{pre}", self.major, self.minor, self.patch),
            None => write!(f, "{}.{}.{}", self.major, self.minor, self.patch),
        }
    }
}

impl Ord for SemVer {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.major, self.minor, self.patch)
            .cmp(&(other.major, other.minor, other.patch))
            .then_with(|| compare_prerelease(self.pre.as_deref(), other.pre.as_deref()))
    }
}

impl PartialOrd for SemVer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn compare_prerelease(a: Option<&str>, b: Option<&str>) -> Ordering {
    match (a, b) {
        (None, None) => Ordering::Equal,
        // Stable release has higher precedence than a prerelease of the same version.
        (None, Some(_)) => Ordering::Greater,
        (Some(_), None) => Ordering::Less,
        (Some(a_pre), Some(b_pre)) => {
            let mut a_iter = a_pre.split('.');
            let mut b_iter = b_pre.split('.');
            loop {
                match (a_iter.next(), b_iter.next()) {
                    (None, None) => return Ordering::Equal,
                    (None, Some(_)) => return Ordering::Less,
                    (Some(_), None) => return Ordering::Greater,
                    (Some(a_id), Some(b_id)) => {
                        let a_num = a_id
                            .bytes()
                            .all(|c| c.is_ascii_digit())
                            .then(|| a_id.parse::<u64>().ok())
                            .flatten();
                        let b_num = b_id
                            .bytes()
                            .all(|c| c.is_ascii_digit())
                            .then(|| b_id.parse::<u64>().ok())
                            .flatten();
                        let ord = match (a_num, b_num) {
                            (Some(an), Some(bn)) => an.cmp(&bn),
                            (Some(_), None) => Ordering::Less,
                            (None, Some(_)) => Ordering::Greater,
                            (None, None) => a_id.cmp(b_id),
                        };
                        if ord != Ordering::Equal {
                            return ord;
                        }
                    }
                }
            }
        }
    }
}

/// Returns `true` if `candidate` parses to a strictly higher SemVer than `current`.
pub fn is_newer_version(current: &str, candidate: &str) -> bool {
    match (SemVer::parse(current), SemVer::parse(candidate)) {
        (Some(cur), Some(cand)) => cand > cur,
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// GitHub Releases models & parsing
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReleaseAssetInfo {
    pub name: String,
    pub download_url: String,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReleaseInfo {
    pub tag_name: String,
    pub version: String,
    pub name: String,
    pub body: String,
    pub html_url: String,
    pub published_at: String,
    pub prerelease: bool,
    pub windows_asset: Option<ReleaseAssetInfo>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateCheckOutcome {
    UpToDate {
        current: String,
        release: ReleaseInfo,
    },
    UpdateAvailable {
        current: String,
        release: ReleaseInfo,
    },
    NoReleasesYet {
        current: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelfUpdateAction {
    RestartingViaScript,
    OpenedFolder(PathBuf),
}

#[derive(Debug, Deserialize)]
struct GitHubAssetDto {
    #[serde(default)]
    name: String,
    #[serde(default)]
    browser_download_url: String,
    #[serde(default)]
    size: u64,
}

#[derive(Debug, Deserialize)]
struct GitHubReleaseDto {
    #[serde(default)]
    tag_name: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    body: Option<String>,
    #[serde(default)]
    html_url: String,
    #[serde(default)]
    published_at: Option<String>,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    prerelease: bool,
    #[serde(default)]
    assets: Vec<GitHubAssetDto>,
}

impl GitHubReleaseDto {
    fn into_release_info(self) -> ReleaseInfo {
        let version = SemVer::parse(&self.tag_name)
            .map(|v| v.to_string())
            .unwrap_or_else(|| {
                self.tag_name
                    .trim()
                    .trim_start_matches(['v', 'V'])
                    .to_string()
            });

        let name = self
            .name
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| self.tag_name.clone());

        let html_url = if self.html_url.trim().is_empty() {
            GITHUB_RELEASES_URL.to_string()
        } else {
            self.html_url
        };

        let assets: Vec<ReleaseAssetInfo> = self
            .assets
            .into_iter()
            .filter(|a| !a.name.trim().is_empty() && !a.browser_download_url.trim().is_empty())
            .map(|a| ReleaseAssetInfo {
                name: a.name,
                download_url: a.browser_download_url,
                size_bytes: a.size,
            })
            .collect();

        let windows_asset = select_windows_asset(&assets);

        ReleaseInfo {
            tag_name: self.tag_name,
            version,
            name,
            body: self.body.unwrap_or_default(),
            html_url,
            published_at: self.published_at.unwrap_or_default(),
            prerelease: self.prerelease,
            windows_asset,
        }
    }
}

/// Picks the best Windows x64 `.exe` asset first (preferring names containing `windows`, `win`,
/// `x64`, or `LovelyPNG`), falling back to `.zip` if no suitable `.exe` exists.
pub fn select_windows_asset(assets: &[ReleaseAssetInfo]) -> Option<ReleaseAssetInfo> {
    let mut best: Option<(i32, &ReleaseAssetInfo)> = None;

    for asset in assets {
        let lower = asset.name.to_ascii_lowercase();
        let is_exe = lower.ends_with(".exe");
        let is_zip = lower.ends_with(".zip");
        if !is_exe && !is_zip {
            continue;
        }

        let mentions_other_os = (lower.contains("macos")
            || lower.contains("darwin")
            || lower.contains("linux")
            || lower.contains("ubuntu")
            || lower.contains("apple"))
            && !lower.contains("win");
        if mentions_other_os {
            continue;
        }

        let mut score: i32 = if is_exe { 1000 } else { 100 };

        if lower.contains("windows") || lower.contains("win64") || lower.contains("win") {
            score += 40;
        }
        if lower.contains("x64")
            || lower.contains("x86_64")
            || lower.contains("amd64")
            || lower.contains("win64")
        {
            score += 30;
        }
        if lower.contains("lovelypng")
            || lower.contains("lovely-png")
            || lower.contains("lovely_png")
        {
            score += 20;
        }
        if lower.contains("arm64") || lower.contains("aarch64") {
            score -= 50;
        }
        if lower.contains("x86") && !lower.contains("x86_64") {
            score -= 25;
        }
        if lower.contains("setup") || lower.contains("installer") {
            score -= 15;
        }
        if lower.contains("debug") || lower.contains("symbols") || lower.contains("pdb") {
            score -= 60;
        }

        match best {
            Some((best_score, _)) if score <= best_score => {}
            _ => best = Some((score, asset)),
        }
    }

    best.map(|(_, asset)| asset.clone())
}

fn parse_github_release_json(body: &[u8]) -> Result<ReleaseInfo, String> {
    let dto: GitHubReleaseDto = serde_json::from_slice(body)
        .map_err(|err| format!("Failed to parse GitHub release response: {err}"))?;
    if dto.tag_name.trim().is_empty() {
        return Err("GitHub release response is missing a tag name.".to_string());
    }
    Ok(dto.into_release_info())
}

fn parse_github_releases_list_json(
    body: &[u8],
    include_prereleases: bool,
) -> Result<Option<ReleaseInfo>, String> {
    let list: Vec<GitHubReleaseDto> = serde_json::from_slice(body)
        .map_err(|err| format!("Failed to parse GitHub releases list: {err}"))?;

    let mut candidates: Vec<ReleaseInfo> = list
        .into_iter()
        .filter(|r| !r.draft && !r.tag_name.trim().is_empty())
        .filter(|r| include_prereleases || !r.prerelease)
        .map(GitHubReleaseDto::into_release_info)
        .collect();

    if candidates.is_empty() {
        return Ok(None);
    }

    // Prefer the highest valid SemVer among matching releases; preserve GitHub order on ties.
    let mut best_idx = 0usize;
    let mut best_ver = SemVer::parse(&candidates[0].tag_name);
    for (idx, rel) in candidates.iter().enumerate().skip(1) {
        let cand_ver = SemVer::parse(&rel.tag_name);
        if let (Some(best), Some(cand)) = (&best_ver, &cand_ver) {
            if cand > best {
                best_idx = idx;
                best_ver = cand_ver;
            }
        } else if best_ver.is_none() && cand_ver.is_some() {
            best_idx = idx;
            best_ver = cand_ver;
        }
    }

    Ok(Some(candidates.swap_remove(best_idx)))
}

fn outcome_for_release(current: &str, release: ReleaseInfo) -> UpdateCheckOutcome {
    if is_newer_version(current, &release.version) {
        UpdateCheckOutcome::UpdateAvailable {
            current: current.to_string(),
            release,
        }
    } else {
        UpdateCheckOutcome::UpToDate {
            current: current.to_string(),
            release,
        }
    }
}

// ---------------------------------------------------------------------------
// URL & Proxy helpers (shared and unit-testable across platforms)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedUrl {
    is_https: bool,
    host: String,
    port: u16,
    path_and_query: String,
}

fn parse_http_url(url: &str) -> Result<ParsedUrl, String> {
    let trimmed = url.trim();
    let (is_https, rest) = if let Some(r) = trimmed.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = trimmed.strip_prefix("http://") {
        (false, r)
    } else {
        return Err("Unsupported URL scheme for updater request.".to_string());
    };

    let (authority, path_and_query) = match rest.find(['/', '?', '#']) {
        Some(idx) => {
            let path_part = &rest[idx..];
            let without_fragment = path_part.split('#').next().unwrap_or("/");
            let normalized = if without_fragment.starts_with('/') {
                without_fragment.to_string()
            } else {
                format!("/{without_fragment}")
            };
            (&rest[..idx], normalized)
        }
        None => (rest, "/".to_string()),
    };

    if authority.is_empty() {
        return Err("URL is missing a host name.".to_string());
    }

    let default_port = if is_https { 443 } else { 80 };
    let (host, port) = if let Some(bracket_rest) = authority.strip_prefix('[') {
        let end = bracket_rest
            .find(']')
            .ok_or_else(|| "Invalid IPv6 host in URL.".to_string())?;
        let host = bracket_rest[..end].to_string();
        let after = &bracket_rest[end + 1..];
        let port = if let Some(port_str) = after.strip_prefix(':') {
            port_str
                .parse::<u16>()
                .map_err(|_| "Invalid port number in URL.".to_string())?
        } else if after.is_empty() {
            default_port
        } else {
            return Err("Invalid host authority in URL.".to_string());
        };
        (host, port)
    } else if let Some((h, port_str)) = authority.rsplit_once(':') {
        let port = port_str
            .parse::<u16>()
            .map_err(|_| "Invalid port number in URL.".to_string())?;
        (h.to_string(), port)
    } else {
        (authority.to_string(), default_port)
    };

    if host.is_empty() {
        return Err("URL is missing a host name.".to_string());
    }

    Ok(ParsedUrl {
        is_https,
        host,
        port,
        path_and_query,
    })
}

/// Normalizes an environment proxy value (e.g. `http://127.0.0.1:1090/`) into the
/// `host:port` syntax accepted by WinHTTP `WINHTTP_ACCESS_TYPE_NAMED_PROXY`.
/// Returns `None` for empty values or unsupported schemes (such as `socks5://`).
fn normalize_winhttp_proxy(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("socks") {
        return None;
    }

    let without_scheme = if lower.starts_with("https://") {
        &trimmed[8..]
    } else if lower.starts_with("http://") {
        &trimmed[7..]
    } else {
        trimmed
    };

    // Strip any embedded credentials or trailing path slash.
    let without_creds = without_scheme
        .rsplit_once('@')
        .map_or(without_scheme, |(_, host)| host);
    let host_port = without_creds.split('/').next().unwrap_or("").trim();
    if host_port.is_empty() {
        None
    } else {
        Some(host_port.to_string())
    }
}

fn resolve_env_proxy() -> Option<(String, Option<String>)> {
    let candidates = ["HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"];
    let proxy = candidates
        .iter()
        .find_map(|key| std::env::var(key).ok().and_then(|v| normalize_winhttp_proxy(&v)))?;

    let bypass = std::env::var("NO_PROXY")
        .or_else(|_| std::env::var("no_proxy"))
        .ok()
        .map(|raw| {
            raw.split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join(";")
        })
        .filter(|s| !s.is_empty());

    Some((proxy, bypass))
}

fn sanitize_asset_filename(raw: &str) -> String {
    let leaf = raw.rsplit(['/', '\\']).next().unwrap_or(raw).trim();

    let mut cleaned = String::with_capacity(leaf.len());
    for ch in leaf.chars() {
        let forbidden = matches!(
            ch,
            '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*' | '\0'
        ) || ch.is_control();
        cleaned.push(if forbidden { '_' } else { ch });
    }

    let cleaned = cleaned.trim_matches(['.', ' ']).to_string();
    if cleaned.is_empty() || cleaned == "." || cleaned == ".." {
        "LovelyPNG-update.bin".to_string()
    } else {
        cleaned
    }
}

fn validate_downloaded_file_header(path: &Path) -> Result<(), String> {
    let meta = fs::metadata(path)
        .map_err(|err| format!("Unable to inspect downloaded update file: {err}"))?;
    if meta.len() == 0 {
        return Err("Downloaded update file is empty.".to_string());
    }

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());

    if matches!(ext.as_deref(), Some("exe") | Some("zip")) {
        let mut f = File::open(path)
            .map_err(|err| format!("Unable to verify downloaded update file: {err}"))?;
        let mut magic = [0u8; 2];
        f.read_exact(&mut magic)
            .map_err(|_| "Downloaded update file is truncated or incomplete.".to_string())?;

        if ext.as_deref() == Some("exe") && &magic != b"MZ" {
            return Err(
                "Downloaded executable failed integrity check (invalid Windows PE header)."
                    .to_string(),
            );
        }
        if ext.as_deref() == Some("zip") && &magic != b"PK" {
            return Err(
                "Downloaded archive failed integrity check (invalid ZIP header).".to_string(),
            );
        }
    }

    Ok(())
}

fn map_http_status_error(status: u32, body: &[u8], context: &str) -> String {
    let body_text = String::from_utf8_lossy(body);
    let body_lower = body_text.to_ascii_lowercase();

    match status {
        403 if body_lower.contains("rate limit") => {
            "GitHub API rate limit exceeded. Please try again later.".to_string()
        }
        403 => format!("Access denied by GitHub while {context} (HTTP 403)."),
        404 => format!("Requested resource was not found on GitHub while {context} (HTTP 404)."),
        429 => "GitHub API rate limit exceeded. Please try again later.".to_string(),
        500..=599 => format!(
            "GitHub returned a server error while {context} (HTTP {status}). Please try again later."
        ),
        _ => format!("Unexpected response while {context} (HTTP {status})."),
    }
}

// ---------------------------------------------------------------------------
// Native Windows WinHTTP client
// ---------------------------------------------------------------------------

#[cfg(windows)]
mod winhttp_client {
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::ptr;

    use windows::Win32::Networking::WinHttp::{
        WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
        WINHTTP_ACCESS_TYPE_NAMED_PROXY, WINHTTP_ADDREQ_FLAG_ADD, WINHTTP_ADDREQ_FLAG_REPLACE,
        WINHTTP_FLAG_SECURE, WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2,
        WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_3, WINHTTP_OPEN_REQUEST_FLAGS,
        WINHTTP_OPTION_REDIRECT_POLICY, WINHTTP_OPTION_REDIRECT_POLICY_DISALLOW_HTTPS_TO_HTTP,
        WINHTTP_OPTION_SECURE_PROTOCOLS, WINHTTP_QUERY_CONTENT_LENGTH, WINHTTP_QUERY_FLAG_NUMBER,
        WINHTTP_QUERY_STATUS_CODE, WinHttpAddRequestHeaders, WinHttpCloseHandle, WinHttpConnect,
        WinHttpOpen, WinHttpOpenRequest, WinHttpReadData, WinHttpReceiveResponse,
        WinHttpSendRequest, WinHttpSetOption, WinHttpSetTimeouts, WinHttpQueryHeaders,
    };
    use windows::core::{Error as WinError, PCWSTR};

    use super::{CURRENT_VERSION, parse_http_url, resolve_env_proxy};

    struct WinHttpHandle(*mut c_void);

    impl WinHttpHandle {
        fn new(raw: *mut c_void, err_context: &str) -> Result<Self, String> {
            if raw.is_null() {
                Err(format_winhttp_error(err_context, &WinError::from_win32()))
            } else {
                Ok(Self(raw))
            }
        }

        fn as_raw(&self) -> *mut c_void {
            self.0
        }
    }

    impl Drop for WinHttpHandle {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let _ = WinHttpCloseHandle(self.0);
                }
            }
        }
    }

    fn to_wide_null(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn to_wide_no_null(s: &str) -> Vec<u16> {
        s.encode_utf16().collect()
    }

    fn format_winhttp_error(context: &str, err: &WinError) -> String {
        let code = err.code().0 as u32 & 0xFFFF;
        let reason = match code {
            12002 => "network request timed out",
            12007 => "could not resolve GitHub host name (check network or DNS)",
            12029 => "could not connect to GitHub (check network or proxy settings)",
            12030 => "connection was reset by the remote server",
            12038 | 12044 | 12045 | 12175 => "secure TLS handshake failed",
            12152 => "received an invalid response from the server",
            12178 => "system proxy auto-configuration failed",
            _ => "",
        };

        if reason.is_empty() {
            format!("{context}: {}", err.message())
        } else {
            format!("{context}: {reason} (code {code}).")
        }
    }

    fn open_session(receive_timeout_ms: i32) -> Result<WinHttpHandle, String> {
        let user_agent = to_wide_null(&format!("LovelyPNG/{CURRENT_VERSION}"));

        let handle = unsafe {
            let mut raw = ptr::null_mut();

            if let Some((proxy, bypass)) = resolve_env_proxy() {
                let proxy_w = to_wide_null(&proxy);
                let bypass_w = bypass.as_deref().map(to_wide_null);
                let bypass_ptr = bypass_w
                    .as_ref()
                    .map_or(PCWSTR::null(), |v| PCWSTR(v.as_ptr()));
                raw = WinHttpOpen(
                    PCWSTR(user_agent.as_ptr()),
                    WINHTTP_ACCESS_TYPE_NAMED_PROXY,
                    PCWSTR(proxy_w.as_ptr()),
                    bypass_ptr,
                    0,
                );
            }

            if raw.is_null() {
                raw = WinHttpOpen(
                    PCWSTR(user_agent.as_ptr()),
                    WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                    PCWSTR::null(),
                    PCWSTR::null(),
                    0,
                );
            }

            if raw.is_null() {
                raw = WinHttpOpen(
                    PCWSTR(user_agent.as_ptr()),
                    WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                    PCWSTR::null(),
                    PCWSTR::null(),
                    0,
                );
            }

            WinHttpHandle::new(raw, "Failed to initialize Windows HTTP session")?
        };

        unsafe {
            let _ = WinHttpSetTimeouts(handle.as_raw(), 10_000, 15_000, 30_000, receive_timeout_ms);

            let tls_12_13: u32 =
                WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2 | WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_3;
            let tls_12_only: u32 = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2;
            if WinHttpSetOption(
                Some(handle.as_raw().cast_const()),
                WINHTTP_OPTION_SECURE_PROTOCOLS,
                Some(&tls_12_13.to_ne_bytes()),
            )
            .is_err()
            {
                let _ = WinHttpSetOption(
                    Some(handle.as_raw().cast_const()),
                    WINHTTP_OPTION_SECURE_PROTOCOLS,
                    Some(&tls_12_only.to_ne_bytes()),
                );
            }
        }

        Ok(handle)
    }

    fn query_status_code(request: &WinHttpHandle) -> Result<u32, String> {
        let mut status: u32 = 0;
        let mut len: u32 = size_of::<u32>() as u32;
        let mut index: u32 = 0;
        unsafe {
            WinHttpQueryHeaders(
                request.as_raw(),
                WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                PCWSTR::null(),
                Some((&mut status as *mut u32).cast()),
                &mut len,
                &mut index,
            )
            .map_err(|err| format_winhttp_error("Failed to read HTTP status code", &err))?;
        }
        Ok(status)
    }

    fn query_content_length(request: &WinHttpHandle) -> Option<u64> {
        let mut buf = [0u16; 32];
        let mut byte_len: u32 = (buf.len() * size_of::<u16>()) as u32;
        let mut index: u32 = 0;
        unsafe {
            WinHttpQueryHeaders(
                request.as_raw(),
                WINHTTP_QUERY_CONTENT_LENGTH,
                PCWSTR::null(),
                Some(buf.as_mut_ptr().cast()),
                &mut byte_len,
                &mut index,
            )
            .ok()?;
        }
        let u16_len = (byte_len as usize) / size_of::<u16>();
        let text = String::from_utf16_lossy(&buf[..u16_len.min(buf.len())]);
        text.trim().parse::<u64>().ok()
    }

    pub(super) struct HttpResponseMeta {
        pub status: u32,
        pub content_length: Option<u64>,
    }

    pub(super) enum StreamEvent<'a> {
        Headers(&'a HttpResponseMeta),
        Chunk(&'a [u8]),
    }

    /// Executes an HTTP/HTTPS GET request via WinHTTP (automatically following HTTPS redirects)
    /// and streams headers + response body chunks into `on_event`.
    pub(super) fn get_streaming<F>(
        url: &str,
        extra_headers: &[&str],
        receive_timeout_ms: i32,
        mut on_event: F,
    ) -> Result<HttpResponseMeta, String>
    where
        F: FnMut(StreamEvent<'_>) -> Result<(), String>,
    {
        let parsed = parse_http_url(url)?;
        let session = open_session(receive_timeout_ms)?;

        let host_w = to_wide_null(&parsed.host);
        let connect = unsafe {
            WinHttpHandle::new(
                WinHttpConnect(session.as_raw(), PCWSTR(host_w.as_ptr()), parsed.port, 0),
                "Failed to connect to remote host",
            )?
        };

        let verb_w = to_wide_null("GET");
        let path_w = to_wide_null(&parsed.path_and_query);
        let flags = if parsed.is_https {
            WINHTTP_FLAG_SECURE
        } else {
            WINHTTP_OPEN_REQUEST_FLAGS(0)
        };

        let request = unsafe {
            WinHttpHandle::new(
                WinHttpOpenRequest(
                    connect.as_raw(),
                    PCWSTR(verb_w.as_ptr()),
                    PCWSTR(path_w.as_ptr()),
                    PCWSTR::null(),
                    PCWSTR::null(),
                    ptr::null(),
                    flags,
                ),
                "Failed to open HTTP request",
            )?
        };

        unsafe {
            let redirect_policy: u32 = WINHTTP_OPTION_REDIRECT_POLICY_DISALLOW_HTTPS_TO_HTTP;
            let _ = WinHttpSetOption(
                Some(request.as_raw().cast_const()),
                WINHTTP_OPTION_REDIRECT_POLICY,
                Some(&redirect_policy.to_ne_bytes()),
            );

            for header in extra_headers {
                let header_w = to_wide_no_null(header);
                let _ = WinHttpAddRequestHeaders(
                    request.as_raw(),
                    &header_w,
                    WINHTTP_ADDREQ_FLAG_ADD | WINHTTP_ADDREQ_FLAG_REPLACE,
                );
            }

            WinHttpSendRequest(request.as_raw(), None, None, 0, 0, 0)
                .map_err(|err| format_winhttp_error("Failed to send update request", &err))?;

            WinHttpReceiveResponse(request.as_raw(), ptr::null_mut())
                .map_err(|err| format_winhttp_error("Failed to receive update response", &err))?;
        }

        let meta = HttpResponseMeta {
            status: query_status_code(&request)?,
            content_length: query_content_length(&request),
        };
        on_event(StreamEvent::Headers(&meta))?;

        let mut buf = vec![0u8; 64 * 1024];
        loop {
            let mut bytes_read: u32 = 0;
            unsafe {
                WinHttpReadData(
                    request.as_raw(),
                    buf.as_mut_ptr().cast(),
                    buf.len() as u32,
                    &mut bytes_read,
                )
                .map_err(|err| format_winhttp_error("Failed while reading response data", &err))?;
            }
            if bytes_read == 0 {
                break;
            }
            on_event(StreamEvent::Chunk(&buf[..bytes_read as usize]))?;
        }

        Ok(meta)
    }

    pub(super) fn get_bytes(url: &str, extra_headers: &[&str]) -> Result<(u32, Vec<u8>), String> {
        let mut body = Vec::new();
        let meta = get_streaming(url, extra_headers, 30_000, |event| {
            if let StreamEvent::Chunk(chunk) = event {
                if body.len().saturating_add(chunk.len()) > super::MAX_API_RESPONSE_BYTES {
                    return Err(
                        "GitHub API response exceeded the maximum allowed size.".to_string(),
                    );
                }
                body.extend_from_slice(chunk);
            }
            Ok(())
        })?;
        Ok((meta.status, body))
    }
}

// ---------------------------------------------------------------------------
// Public GitHub update check, download, and self-update functions
// ---------------------------------------------------------------------------

/// Queries GitHub Releases for `Tokeii0/LovelyPNG` and compares against `CURRENT_VERSION`.
#[cfg(windows)]
pub fn check_github_updates(include_prereleases: bool) -> Result<UpdateCheckOutcome, String> {
    let api_headers = [
        "Accept: application/vnd.github+json",
        "X-GitHub-Api-Version: 2022-11-28",
    ];

    if !include_prereleases {
        let latest_url =
            format!("https://api.github.com/repos/{GITHUB_OWNER}/{GITHUB_REPO}/releases/latest");
        let (status, body) = winhttp_client::get_bytes(&latest_url, &api_headers)?;
        match status {
            200 => {
                let release = parse_github_release_json(&body)?;
                return Ok(outcome_for_release(CURRENT_VERSION, release));
            }
            404 => {
                // Fall through to `/releases?per_page=5` so repos without a "latest" tag
                // cleanly report `NoReleasesYet` (or find a published stable release).
            }
            _ => {
                return Err(map_http_status_error(status, &body, "checking for updates"));
            }
        }
    }

    let list_url =
        format!("https://api.github.com/repos/{GITHUB_OWNER}/{GITHUB_REPO}/releases?per_page=5");
    let (status, body) = winhttp_client::get_bytes(&list_url, &api_headers)?;
    match status {
        200 => match parse_github_releases_list_json(&body, include_prereleases)? {
            Some(release) => Ok(outcome_for_release(CURRENT_VERSION, release)),
            None => Ok(UpdateCheckOutcome::NoReleasesYet {
                current: CURRENT_VERSION.to_string(),
            }),
        },
        404 => Ok(UpdateCheckOutcome::NoReleasesYet {
            current: CURRENT_VERSION.to_string(),
        }),
        _ => Err(map_http_status_error(status, &body, "checking for updates")),
    }
}

#[cfg(not(windows))]
pub fn check_github_updates(_include_prereleases: bool) -> Result<UpdateCheckOutcome, String> {
    Err("Built-in update checks are currently supported on Windows only.".to_string())
}

/// Streams a GitHub release asset into `%TEMP%\LovelyPNG-update\<sanitized_filename>`, reporting
/// `(downloaded_bytes, total_bytes)` progress and validating `.exe` (`MZ`) / `.zip` (`PK`) headers.
#[cfg(windows)]
pub fn download_release_asset(
    asset: &ReleaseAssetInfo,
    on_progress: impl Fn(u64, Option<u64>),
) -> Result<PathBuf, String> {
    if asset.download_url.trim().is_empty() {
        return Err("Release asset does not have a download URL.".to_string());
    }

    let update_dir = std::env::temp_dir()
        .join("LovelyPNG-update")
        .join(std::process::id().to_string());
    fs::create_dir_all(&update_dir)
        .map_err(|err| format!("Failed to create temporary update directory: {err}"))?;

    let safe_name = sanitize_asset_filename(&asset.name);
    let final_path = update_dir.join(&safe_name);
    let part_path = update_dir.join(format!("{safe_name}.part"));

    let mut file = File::create(&part_path)
        .map_err(|err| format!("Failed to create temporary download file: {err}"))?;

    let fallback_total = (asset.size_bytes > 0).then_some(asset.size_bytes);
    let mut total_bytes = fallback_total;
    let mut downloaded: u64 = 0;
    let mut error_body = Vec::new();
    let mut is_ok_status = false;

    let headers = ["Accept: application/octet-stream"];
    let result = winhttp_client::get_streaming(&asset.download_url, &headers, 120_000, |event| {
        match event {
            winhttp_client::StreamEvent::Headers(meta) => {
                is_ok_status = (200..300).contains(&meta.status);
                if let Some(len) = meta.content_length.filter(|&n| n > 0) {
                    total_bytes = Some(len);
                }
                if is_ok_status {
                    on_progress(0, total_bytes);
                }
            }
            winhttp_client::StreamEvent::Chunk(chunk) => {
                if !is_ok_status {
                    if error_body.len() < 4096 {
                        let take = (4096 - error_body.len()).min(chunk.len());
                        error_body.extend_from_slice(&chunk[..take]);
                    }
                    return Ok(());
                }

                let next_size = downloaded.saturating_add(chunk.len() as u64);
                if next_size > MAX_DOWNLOAD_ASSET_BYTES {
                    return Err(
                        "Downloaded asset exceeded the maximum allowed size.".to_string(),
                    );
                }

                file.write_all(chunk)
                    .map_err(|err| format!("Failed writing downloaded update to disk: {err}"))?;
                downloaded = next_size;
                on_progress(downloaded, total_bytes);
            }
        }
        Ok(())
    });

    let meta = match result {
        Ok(m) => m,
        Err(err) => {
            drop(file);
            let _ = fs::remove_file(&part_path);
            return Err(err);
        }
    };

    if !(200..300).contains(&meta.status) {
        drop(file);
        let _ = fs::remove_file(&part_path);
        return Err(map_http_status_error(
            meta.status,
            &error_body,
            "downloading the update",
        ));
    }

    if let Err(err) = file.flush() {
        drop(file);
        let _ = fs::remove_file(&part_path);
        return Err(format!("Failed to flush downloaded update file: {err}"));
    }
    drop(file);

    // Move to final path first (or validate header before moving so extension check matches).
    if let Err(err) = validate_downloaded_file_header_for_name(&part_path, &safe_name) {
        let _ = fs::remove_file(&part_path);
        return Err(err);
    }

    if final_path.exists() {
        let _ = fs::remove_file(&final_path);
    }
    fs::rename(&part_path, &final_path).map_err(|err| {
        let _ = fs::remove_file(&part_path);
        format!("Failed to finalize downloaded update file: {err}")
    })?;

    on_progress(downloaded, total_bytes.or(Some(downloaded)));
    Ok(final_path)
}

#[cfg(not(windows))]
pub fn download_release_asset(
    _asset: &ReleaseAssetInfo,
    _on_progress: impl Fn(u64, Option<u64>),
) -> Result<PathBuf, String> {
    Err("Built-in update downloads are currently supported on Windows only.".to_string())
}

fn validate_downloaded_file_header_for_name(
    file_path: &Path,
    logical_name: &str,
) -> Result<(), String> {
    let meta = fs::metadata(file_path)
        .map_err(|err| format!("Unable to inspect downloaded update file: {err}"))?;
    if meta.len() == 0 {
        return Err("Downloaded update file is empty.".to_string());
    }

    let lower = logical_name.to_ascii_lowercase();
    let needs_exe = lower.ends_with(".exe");
    let needs_zip = lower.ends_with(".zip");
    if needs_exe || needs_zip {
        let mut f = File::open(file_path)
            .map_err(|err| format!("Unable to verify downloaded update file: {err}"))?;
        let mut magic = [0u8; 2];
        f.read_exact(&mut magic)
            .map_err(|_| "Downloaded update file is truncated or incomplete.".to_string())?;

        if needs_exe && &magic != b"MZ" {
            return Err(
                "Downloaded executable failed integrity check (invalid Windows PE header)."
                    .to_string(),
            );
        }
        if needs_zip && &magic != b"PK" {
            return Err(
                "Downloaded archive failed integrity check (invalid ZIP header).".to_string(),
            );
        }
    }

    Ok(())
}

/// Applies a downloaded Windows update:
/// - For `.exe`: writes and launches a detached `%TEMP%\LovelyPNG-update\apply_update.cmd`
///   script that waits for the current process to exit, replaces `current_exe()`, relaunches
///   the updated binary, and deletes itself, returning `SelfUpdateAction::RestartingViaScript`.
/// - For `.zip` or other files: opens Windows Explorer selecting the downloaded file and
///   returns `SelfUpdateAction::OpenedFolder`.
#[cfg(windows)]
pub fn launch_windows_self_update(downloaded_path: &Path) -> Result<SelfUpdateAction, String> {
    use std::os::windows::process::CommandExt;
    use std::process::Command;

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;

    if !downloaded_path.exists() {
        return Err("Downloaded update file no longer exists on disk.".to_string());
    }
    validate_downloaded_file_header(downloaded_path)?;

    let is_exe = downloaded_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("exe"));

    if !is_exe {
        let arg = format!("/select,\"{}\"", downloaded_path.display());
        Command::new("explorer.exe")
            .raw_arg(arg)
            .spawn()
            .map_err(|err| format!("Failed to open Explorer for downloaded update: {err}"))?;
        return Ok(SelfUpdateAction::OpenedFolder(downloaded_path.to_path_buf()));
    }

    let current_exe = std::env::current_exe()
        .map_err(|err| format!("Could not locate the running executable path: {err}"))?;
    let pid = std::process::id();

    let update_dir = std::env::temp_dir()
        .join("LovelyPNG-update")
        .join(std::process::id().to_string());
    fs::create_dir_all(&update_dir)
        .map_err(|err| format!("Failed to create temporary update directory: {err}"))?;
    let script_path = update_dir.join("apply_update.cmd");

    let script_body = build_windows_update_script(pid, downloaded_path, &current_exe);
    fs::write(&script_path, script_body)
        .map_err(|err| format!("Failed to write update helper script: {err}"))?;

    Command::new("cmd")
        .args(["/C", &script_path.to_string_lossy()])
        .creation_flags(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP)
        .spawn()
        .map_err(|err| format!("Failed to launch update helper script: {err}"))?;

    Ok(SelfUpdateAction::RestartingViaScript)
}

#[cfg(not(windows))]
pub fn launch_windows_self_update(_downloaded_path: &Path) -> Result<SelfUpdateAction, String> {
    Err("Self-update is only supported on Windows.".to_string())
}

fn escape_batch_value(path: &Path) -> String {
    path.to_string_lossy().replace('%', "%%")
}

fn build_windows_update_script(pid: u32, downloaded_path: &Path, target_exe: &Path) -> String {
    let src = escape_batch_value(downloaded_path);
    let dst = escape_batch_value(target_exe);
    format!(
        "@echo off\r\n\
setlocal\r\n\
set \"PID={pid}\"\r\n\
set \"SRC={src}\"\r\n\
set \"DST={dst}\"\r\n\
set /a WAIT_TRIES=0\r\n\
:wait_loop\r\n\
tasklist /FI \"PID eq %PID%\" /NH 2>nul | find \"%PID%\" >nul\r\n\
if errorlevel 1 goto copy_phase\r\n\
set /a WAIT_TRIES+=1\r\n\
if %WAIT_TRIES% GEQ 20 goto copy_phase\r\n\
ping -n 2 127.0.0.1 >nul\r\n\
goto wait_loop\r\n\
:copy_phase\r\n\
set /a COPY_TRIES=0\r\n\
:copy_loop\r\n\
copy /Y \"%SRC%\" \"%DST%\" >nul 2>&1\r\n\
if not errorlevel 1 goto launch_app\r\n\
set /a COPY_TRIES+=1\r\n\
if %COPY_TRIES% GEQ 12 goto cleanup\r\n\
ping -n 2 127.0.0.1 >nul\r\n\
goto copy_loop\r\n\
:launch_app\r\n\
start \"\" \"%DST%\"\r\n\
del /F /Q \"%SRC%\" >nul 2>&1\r\n\
:cleanup\r\n\
(goto) 2>nul & del /F /Q \"%~f0\" >nul 2>&1\r\n"
    )
}

// ---------------------------------------------------------------------------
// JSON settings persistence
// ---------------------------------------------------------------------------

fn default_theme() -> String {
    "light".to_string()
}

fn default_lang() -> String {
    "zh".to_string()
}

fn default_safety_mode() -> String {
    "guided".to_string()
}

const fn default_auto_check_updates() -> bool {
    true
}

const fn default_check_prereleases() -> bool {
    false
}

fn default_ai_model_preset() -> String {
    "distilled_int8".to_string()
}

const fn default_ai_use_cn_mirror() -> bool {
    false
}

const fn default_ai_tta_enabled() -> bool {
    true
}

const fn default_ai_custom_model_path() -> Option<String> {
    None
}

const fn default_ai_custom_logit_index() -> usize {
    0
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PersistedSettings {
    #[serde(default = "default_theme")]
    pub theme: String,
    #[serde(default = "default_lang")]
    pub lang: String,
    #[serde(default = "default_safety_mode")]
    pub safety_mode: String,
    #[serde(default = "default_auto_check_updates")]
    pub auto_check_updates: bool,
    #[serde(default = "default_check_prereleases")]
    pub check_prereleases: bool,
    #[serde(default = "default_ai_model_preset")]
    pub ai_model_preset: String,
    #[serde(default = "default_ai_use_cn_mirror")]
    pub ai_use_cn_mirror: bool,
    #[serde(default = "default_ai_tta_enabled")]
    pub ai_tta_enabled: bool,
    #[serde(default)]
    pub ai_backend: crate::onnx_ai::InferenceBackend,
    #[serde(default = "default_ai_custom_model_path")]
    pub ai_custom_model_path: Option<String>,
    #[serde(default = "default_ai_custom_logit_index")]
    pub ai_custom_logit_index: usize,
}

impl Default for PersistedSettings {
    fn default() -> Self {
        Self {
            theme: default_theme(),
            lang: default_lang(),
            safety_mode: default_safety_mode(),
            auto_check_updates: default_auto_check_updates(),
            check_prereleases: default_check_prereleases(),
            ai_model_preset: default_ai_model_preset(),
            ai_use_cn_mirror: default_ai_use_cn_mirror(),
            ai_tta_enabled: default_ai_tta_enabled(),
            ai_backend: Default::default(),
            ai_custom_model_path: default_ai_custom_model_path(),
            ai_custom_logit_index: default_ai_custom_logit_index(),
        }
    }
}

/// Returns the user settings JSON path (`%APPDATA%\LovelyPNG\settings.json` on Windows,
/// with graceful fallbacks when `APPDATA` is unavailable).
pub fn settings_file_path() -> PathBuf {
    if let Ok(appdata) = std::env::var("APPDATA") {
        if !appdata.trim().is_empty() {
            return PathBuf::from(appdata)
                .join("LovelyPNG")
                .join("settings.json");
        }
    }
    if let Ok(local_appdata) = std::env::var("LOCALAPPDATA") {
        if !local_appdata.trim().is_empty() {
            return PathBuf::from(local_appdata)
                .join("LovelyPNG")
                .join("settings.json");
        }
    }
    if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        if !home.trim().is_empty() {
            return PathBuf::from(home).join(".lovelypng").join("settings.json");
        }
    }
    std::env::temp_dir().join("LovelyPNG").join("settings.json")
}

/// Loads persisted settings from `settings_file_path()`, falling back cleanly to defaults
/// if the file does not exist or cannot be parsed.
pub fn load_persisted_settings() -> PersistedSettings {
    load_persisted_settings_from(&settings_file_path())
}

fn load_persisted_settings_from(path: &Path) -> PersistedSettings {
    let Ok(bytes) = fs::read(path) else {
        return PersistedSettings::default();
    };
    serde_json::from_slice(&bytes).unwrap_or_default()
}

/// Atomically persists settings JSON to `settings_file_path()` using a temporary file + rename.
pub fn save_persisted_settings(settings: &PersistedSettings) -> Result<(), String> {
    save_persisted_settings_to(&settings_file_path(), settings)
}

fn save_persisted_settings_to(path: &Path, settings: &PersistedSettings) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|err| format!("Failed to create settings directory: {err}"))?;
    }

    let payload = serde_json::to_string_pretty(settings)
        .map_err(|err| format!("Failed to serialize settings JSON: {err}"))?;

    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("settings.json");
    let tmp_path = path.with_file_name(format!("{file_name}.tmp.{}", std::process::id()));

    {
        let mut tmp_file = File::create(&tmp_path)
            .map_err(|err| format!("Failed to create temporary settings file: {err}"))?;
        tmp_file
            .write_all(payload.as_bytes())
            .and_then(|_| tmp_file.sync_all())
            .map_err(|err| {
                let _ = fs::remove_file(&tmp_path);
                format!("Failed to write temporary settings file: {err}")
            })?;
    }

    if fs::rename(&tmp_path, path).is_ok() {
        return Ok(());
    }

    // On Windows, `fs::rename` does not overwrite an existing destination file.
    // Move the existing file aside to a `.bak` path before renaming the new temp file in place.
    let bak_path = path.with_file_name(format!("{file_name}.bak.{}", std::process::id()));
    let moved_backup = if path.exists() {
        let _ = fs::remove_file(&bak_path);
        fs::rename(path, &bak_path).is_ok()
    } else {
        false
    };

    match fs::rename(&tmp_path, path) {
        Ok(()) => {
            if moved_backup {
                let _ = fs::remove_file(&bak_path);
            }
            Ok(())
        }
        Err(err) => {
            let _ = fs::remove_file(&tmp_path);
            if moved_backup {
                let _ = fs::rename(&bak_path, path);
            }
            Err(format!("Failed to save settings file: {err}"))
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn current_version_is_bumped_to_0_0_6() {
        assert_eq!(CURRENT_VERSION, "0.0.6");
        assert!(is_newer_version("0.0.5", CURRENT_VERSION));
        assert_eq!(GITHUB_OWNER, "Tokeii0");
        assert_eq!(GITHUB_REPO, "LovelyPNG");
        assert_eq!(GITHUB_REPO_URL, "https://github.com/Tokeii0/LovelyPNG");
        assert_eq!(
            GITHUB_RELEASES_URL,
            "https://github.com/Tokeii0/LovelyPNG/releases"
        );
    }

    #[test]
    fn semver_parsing_handles_prefixes_prerelease_and_build() {
        assert_eq!(
            SemVer::parse("0.0.1"),
            Some(SemVer {
                major: 0,
                minor: 0,
                patch: 1,
                pre: None,
            })
        );
        assert_eq!(
            SemVer::parse("v0.0.2-beta.1+sha.abc123"),
            Some(SemVer {
                major: 0,
                minor: 0,
                patch: 2,
                pre: Some("beta.1".to_string()),
            })
        );
        assert_eq!(
            SemVer::parse("  V1.2.3+20261209  "),
            Some(SemVer {
                major: 1,
                minor: 2,
                patch: 3,
                pre: None,
            })
        );
        assert_eq!(SemVer::parse("invalid"), None);
        assert_eq!(SemVer::parse("1.2"), None);
        assert_eq!(SemVer::parse("1.2.3-"), None);
        assert_eq!(SemVer::parse("1.2.3.4"), None);
    }

    #[test]
    fn semver_comparison_and_is_newer_version() {
        assert!(is_newer_version("0.0.1", "0.0.2"));
        assert!(is_newer_version("0.0.1", "0.1.0"));
        assert!(is_newer_version("0.0.2-beta.1", "0.0.2"));
        assert!(is_newer_version("0.0.2-beta.2", "0.0.2-beta.10"));
        assert!(is_newer_version("0.0.1", "v0.0.2-alpha.1"));
        assert!(!is_newer_version("0.0.1", "v0.0.1"));
        assert!(!is_newer_version("0.0.2", "0.0.2-beta.1"));
        assert!(!is_newer_version("0.1.0", "0.0.6"));
        assert!(!is_newer_version("0.0.1", "not-a-version"));
    }

    #[test]
    fn selects_best_windows_x64_exe_then_zip_fallback() {
        let assets = vec![
            ReleaseAssetInfo {
                name: "LovelyPNG-linux-x86_64.tar.gz".to_string(),
                download_url: "https://example.com/linux.tar.gz".to_string(),
                size_bytes: 1000,
            },
            ReleaseAssetInfo {
                name: "LovelyPNG-windows-x64.zip".to_string(),
                download_url: "https://example.com/win.zip".to_string(),
                size_bytes: 2000,
            },
            ReleaseAssetInfo {
                name: "LovelyPNG-windows-arm64.exe".to_string(),
                download_url: "https://example.com/win-arm64.exe".to_string(),
                size_bytes: 2500,
            },
            ReleaseAssetInfo {
                name: "LovelyPNG-windows-x64.exe".to_string(),
                download_url: "https://example.com/win-x64.exe".to_string(),
                size_bytes: 3000,
            },
        ];

        let picked = select_windows_asset(&assets).expect("should pick windows x64 exe");
        assert_eq!(picked.name, "LovelyPNG-windows-x64.exe");

        let zip_only = vec![
            ReleaseAssetInfo {
                name: "LovelyPNG-macos-arm64.zip".to_string(),
                download_url: "https://example.com/macos.zip".to_string(),
                size_bytes: 1500,
            },
            ReleaseAssetInfo {
                name: "LovelyPNG-win-x64.zip".to_string(),
                download_url: "https://example.com/win.zip".to_string(),
                size_bytes: 2200,
            },
        ];
        let picked_zip = select_windows_asset(&zip_only).expect("should fall back to windows zip");
        assert_eq!(picked_zip.name, "LovelyPNG-win-x64.zip");

        let no_win = vec![ReleaseAssetInfo {
            name: "LovelyPNG-linux-x86_64.AppImage".to_string(),
            download_url: "https://example.com/linux.AppImage".to_string(),
            size_bytes: 1200,
        }];
        assert_eq!(select_windows_asset(&no_win), None);
    }

    #[test]
    fn parses_github_release_json_and_releases_list() {
        let single_json = br#"{
            "tag_name": "v0.0.2",
            "name": "LovelyPNG 0.0.2",
            "body": "Bug fixes and updater support.",
            "html_url": "https://github.com/Tokeii0/LovelyPNG/releases/tag/v0.0.2",
            "published_at": "2026-12-09T00:00:00Z",
            "draft": false,
            "prerelease": false,
            "assets": [
                {
                    "name": "LovelyPNG-0.0.2-windows-x64.exe",
                    "browser_download_url": "https://github.com/Tokeii0/LovelyPNG/releases/download/v0.0.2/LovelyPNG-0.0.2-windows-x64.exe",
                    "size": 12345678
                }
            ]
        }"#;

        let rel = parse_github_release_json(single_json).expect("valid release JSON");
        assert_eq!(rel.tag_name, "v0.0.2");
        assert_eq!(rel.version, "0.0.2");
        assert_eq!(rel.name, "LovelyPNG 0.0.2");
        assert!(!rel.prerelease);
        assert_eq!(
            rel.windows_asset.as_ref().map(|a| a.name.as_str()),
            Some("LovelyPNG-0.0.2-windows-x64.exe")
        );
        assert!(matches!(
            outcome_for_release("0.0.1", rel),
            UpdateCheckOutcome::UpdateAvailable { .. }
        ));

        let list_json = br#"[
            {
                "tag_name": "v0.0.3-rc.1",
                "name": "",
                "body": null,
                "html_url": "https://github.com/Tokeii0/LovelyPNG/releases/tag/v0.0.3-rc.1",
                "published_at": "2026-12-10T00:00:00Z",
                "draft": false,
                "prerelease": true,
                "assets": []
            },
            {
                "tag_name": "v0.0.4",
                "name": "Draft",
                "draft": true,
                "prerelease": false,
                "assets": []
            },
            {
                "tag_name": "v0.0.1",
                "name": "Initial",
                "draft": false,
                "prerelease": false,
                "assets": []
            }
        ]"#;

        let stable_only = parse_github_releases_list_json(list_json, false)
            .expect("valid list")
            .expect("stable release present");
        assert_eq!(stable_only.version, "0.0.1");
        assert!(matches!(
            outcome_for_release("0.0.1", stable_only),
            UpdateCheckOutcome::UpToDate { .. }
        ));

        let with_pre = parse_github_releases_list_json(list_json, true)
            .expect("valid list")
            .expect("prerelease selected");
        assert_eq!(with_pre.version, "0.0.3-rc.1");
        assert_eq!(with_pre.name, "v0.0.3-rc.1");
        assert!(with_pre.prerelease);
    }

    #[test]
    fn url_and_proxy_normalization_works() {
        let parsed = parse_http_url(
            "https://api.github.com/repos/Tokeii0/LovelyPNG/releases?per_page=5",
        )
        .expect("parse github url");
        assert!(parsed.is_https);
        assert_eq!(parsed.host, "api.github.com");
        assert_eq!(parsed.port, 443);
        assert_eq!(
            parsed.path_and_query,
            "/repos/Tokeii0/LovelyPNG/releases?per_page=5"
        );

        assert_eq!(
            normalize_winhttp_proxy("http://127.0.0.1:1090/"),
            Some("127.0.0.1:1090".to_string())
        );
        assert_eq!(
            normalize_winhttp_proxy("127.0.0.1:7890"),
            Some("127.0.0.1:7890".to_string())
        );
        assert_eq!(normalize_winhttp_proxy("socks5://127.0.0.1:1080"), None);
        assert_eq!(normalize_winhttp_proxy("   "), None);
    }

    #[test]
    fn filename_sanitization_and_magic_header_validation() {
        assert_eq!(
            sanitize_asset_filename("../../evil:name*.exe"),
            "evil_name_.exe"
        );
        assert_eq!(sanitize_asset_filename("..."), "LovelyPNG-update.bin");

        let dir = std::env::temp_dir().join(format!(
            "lovelypng-updater-test-magic-{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&dir);

        let exe_ok = dir.join("ok.exe");
        fs::write(&exe_ok, b"MZ\x90\x00").unwrap();
        assert!(validate_downloaded_file_header(&exe_ok).is_ok());

        let exe_bad = dir.join("bad.exe");
        fs::write(&exe_bad, b"<html>not an exe</html>").unwrap();
        assert!(validate_downloaded_file_header(&exe_bad).is_err());

        let zip_ok = dir.join("ok.zip");
        fs::write(&zip_ok, b"PK\x03\x04").unwrap();
        assert!(validate_downloaded_file_header(&zip_ok).is_ok());

        let zip_bad = dir.join("bad.zip");
        fs::write(&zip_bad, b"NOPE").unwrap();
        assert!(validate_downloaded_file_header(&zip_bad).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn persisted_settings_round_trip_and_partial_json_defaults() {
        let dir = std::env::temp_dir().join(format!(
            "lovelypng-settings-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let path = dir.join("settings.json");

        // Missing file loads defaults cleanly.
        assert_eq!(
            load_persisted_settings_from(&path),
            PersistedSettings::default()
        );

        let custom = PersistedSettings {
            theme: "dark".to_string(),
            lang: "en".to_string(),
            safety_mode: "free_experiment".to_string(),
            auto_check_updates: false,
            check_prereleases: true,
            ai_model_preset: "smogy_int8".to_string(),
            ai_use_cn_mirror: true,
            ai_tta_enabled: false,
            ai_backend: crate::onnx_ai::InferenceBackend::DirectMl,
            ai_custom_model_path: Some(r"C:\models\detector.onnx".to_string()),
            ai_custom_logit_index: 1,
        };
        save_persisted_settings_to(&path, &custom).expect("save settings");
        assert_eq!(load_persisted_settings_from(&path), custom);

        // Overwrite existing file cleanly.
        let updated = PersistedSettings {
            theme: "light".to_string(),
            ..custom
        };
        save_persisted_settings_to(&path, &updated).expect("overwrite settings");
        assert_eq!(load_persisted_settings_from(&path), updated);

        // Partial older JSON fills missing fields (including new ai_* fields) from defaults.
        fs::write(&path, r#"{"theme":"dark"}"#).unwrap();
        let partial = load_persisted_settings_from(&path);
        assert_eq!(partial.theme, "dark");
        assert_eq!(partial.lang, "zh");
        assert_eq!(partial.safety_mode, "guided");
        assert!(partial.auto_check_updates);
        assert!(!partial.check_prereleases);
        assert_eq!(partial.ai_model_preset, "distilled_int8");
        assert!(!partial.ai_use_cn_mirror);
        assert!(partial.ai_tta_enabled);
        assert_eq!(partial.ai_custom_model_path, None);
        assert_eq!(partial.ai_custom_logit_index, 0);

        // Legacy v0.0.2 settings.json (with all 5 old fields, zero ai_* fields) keeps old values
        // intact while populating new ONNX defaults cleanly without resetting.
        fs::write(
            &path,
            r#"{
                "theme": "dark",
                "lang": "en",
                "safety_mode": "expert_warn",
                "auto_check_updates": false,
                "check_prereleases": true
            }"#,
        )
        .unwrap();
        let legacy = load_persisted_settings_from(&path);
        assert_eq!(legacy.theme, "dark");
        assert_eq!(legacy.lang, "en");
        assert_eq!(legacy.safety_mode, "expert_warn");
        assert!(!legacy.auto_check_updates);
        assert!(legacy.check_prereleases);
        assert_eq!(legacy.ai_model_preset, "distilled_int8");
        assert!(!legacy.ai_use_cn_mirror);
        assert!(legacy.ai_tta_enabled);
        assert_eq!(legacy.ai_custom_model_path, None);
        assert_eq!(legacy.ai_custom_logit_index, 0);

        // Corrupted JSON falls back cleanly to defaults.
        fs::write(&path, "{not valid json").unwrap();
        assert_eq!(
            load_persisted_settings_from(&path),
            PersistedSettings::default()
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn batch_script_escapes_percent_and_contains_pid_and_paths() {
        let script = build_windows_update_script(
            4242,
            Path::new(r"C:\Temp\LovelyPNG%1.exe"),
            Path::new(r"C:\Program Files\LovelyPNG\LovelyPNG.exe"),
        );
        assert!(script.contains("set \"PID=4242\""));
        assert!(script.contains(r"C:\Temp\LovelyPNG%%1.exe"));
        assert!(script.contains(r"C:\Program Files\LovelyPNG\LovelyPNG.exe"));
        assert!(script.contains("copy /Y \"%SRC%\" \"%DST%\""));
        assert!(script.contains("start \"\" \"%DST%\""));
    }
}

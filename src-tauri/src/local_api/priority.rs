//! Request priority classification for local API callers.
//!
//! Direct Handy dictation is always prioritized ahead of all HTTP traffic by
//! [`crate::engine_gate::EngineGate`]. Among HTTP callers, a request is demoted
//! to [`RequestPriority::Low`] when either:
//!
//! - The caller explicitly sends `X-Handy-Priority: low` (or `background`), or
//! - The request's `User-Agent` matches any configured low-priority pattern
//!   (case-insensitive substring match, e.g. `screenpipe`).

use crate::engine_gate::RequestPriority;

/// Header name callers can send to explicitly request low priority.
pub const PRIORITY_HEADER: &str = "x-handy-priority";

/// Classifies an incoming HTTP request's priority from its headers and the
/// user's configured low-priority `User-Agent` patterns.
pub fn classify_request_priority(
    headers: &[(String, String)],
    low_priority_user_agents: &[String],
) -> RequestPriority {
    if let Some(value) = find_header(headers, PRIORITY_HEADER) {
        let normalized = value.trim().to_ascii_lowercase();
        if matches!(normalized.as_str(), "low" | "background") {
            return RequestPriority::Low;
        }
    }

    if let Some(user_agent) = find_header(headers, "user-agent") {
        let ua_lower = user_agent.to_ascii_lowercase();
        for pattern in low_priority_user_agents {
            let trimmed = pattern.trim();
            if !trimmed.is_empty() && ua_lower.contains(&trimmed.to_ascii_lowercase()) {
                return RequestPriority::Low;
            }
        }
    }

    RequestPriority::Normal
}

fn find_header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(name))
        .map(|(_, v)| v.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_to_normal_when_unmatched() {
        let headers = vec![("User-Agent".to_string(), "curl/8.5.0".to_string())];
        let patterns = vec!["screenpipe".to_string()];
        assert_eq!(
            classify_request_priority(&headers, &patterns),
            RequestPriority::Normal
        );
    }

    #[test]
    fn demotes_matching_user_agent_case_insensitively() {
        let headers = vec![("User-Agent".to_string(), "ScreenPipe/0.3.14".to_string())];
        let patterns = vec!["screenpipe".to_string()];
        assert_eq!(
            classify_request_priority(&headers, &patterns),
            RequestPriority::Low
        );
    }

    #[test]
    fn demotes_explicit_low_priority_header() {
        let headers = vec![("X-Handy-Priority".to_string(), "LOW".to_string())];
        assert_eq!(
            classify_request_priority(&headers, &[]),
            RequestPriority::Low
        );
    }

    #[test]
    fn ignores_blank_patterns() {
        let headers = vec![("User-Agent".to_string(), "anything".to_string())];
        let patterns = vec!["   ".to_string(), String::new()];
        assert_eq!(
            classify_request_priority(&headers, &patterns),
            RequestPriority::Normal
        );
    }

    #[test]
    fn configured_user_agent_cannot_escalate_past_user_rule() {
        let headers = vec![
            ("User-Agent".to_string(), "screenpipe/1.0".to_string()),
            ("X-Handy-Priority".to_string(), "normal".to_string()),
        ];
        let patterns = vec!["screenpipe".to_string()];
        assert_eq!(
            classify_request_priority(&headers, &patterns),
            RequestPriority::Low
        );
    }
}

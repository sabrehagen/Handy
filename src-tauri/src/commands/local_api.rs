use crate::local_api::{LocalApiManager, LocalApiStatus};
use crate::settings::{get_settings, write_settings};
use std::sync::Arc;
use tauri::{AppHandle, State};

/// Minimum allowed unprivileged TCP port for the local API server.
const MIN_LOCAL_API_PORT: u16 = 1024;

#[tauri::command]
#[specta::specta]
pub fn change_local_api_enabled_setting(
    app: AppHandle,
    local_api: State<'_, Arc<LocalApiManager>>,
    enabled: bool,
) -> Result<(), String> {
    let mut settings = get_settings(&app);
    local_api.apply_config(
        &app,
        enabled,
        settings.local_api_port,
        settings.local_api_low_priority_user_agents.clone(),
    )?;
    settings.local_api_enabled = enabled;
    write_settings(&app, settings);
    Ok(())
}

#[tauri::command]
#[specta::specta]
pub fn change_local_api_port_setting(
    app: AppHandle,
    local_api: State<'_, Arc<LocalApiManager>>,
    port: u16,
) -> Result<(), String> {
    if port < MIN_LOCAL_API_PORT {
        return Err(format!(
            "Port must be between {} and 65535.",
            MIN_LOCAL_API_PORT
        ));
    }

    let mut settings = get_settings(&app);
    let previous_port = settings.local_api_port;
    if settings.local_api_enabled && port != previous_port {
        if let Err(err) = local_api.apply_config(
            &app,
            true,
            port,
            settings.local_api_low_priority_user_agents.clone(),
        ) {
            // Best-effort restore of the previous port so a failed port change
            // does not leave an active API server stopped.
            let _ = local_api.apply_config(
                &app,
                true,
                previous_port,
                settings.local_api_low_priority_user_agents.clone(),
            );
            return Err(err);
        }
    }

    settings.local_api_port = port;
    write_settings(&app, settings);
    Ok(())
}

#[tauri::command]
#[specta::specta]
pub fn change_local_api_low_priority_user_agents_setting(
    app: AppHandle,
    local_api: State<'_, Arc<LocalApiManager>>,
    user_agents: Vec<String>,
) -> Result<(), String> {
    let mut normalized = Vec::new();
    for entry in user_agents {
        let trimmed = entry.trim();
        if !trimmed.is_empty()
            && !normalized
                .iter()
                .any(|existing: &String| existing.eq_ignore_ascii_case(trimmed))
        {
            normalized.push(trimmed.to_string());
        }
    }

    let mut settings = get_settings(&app);
    settings.local_api_low_priority_user_agents = normalized.clone();
    write_settings(&app, settings.clone());

    if settings.local_api_enabled {
        local_api.apply_config(&app, true, settings.local_api_port, normalized)?;
    }
    Ok(())
}

#[tauri::command]
#[specta::specta]
pub fn get_local_api_status(
    app: AppHandle,
    local_api: State<'_, Arc<LocalApiManager>>,
) -> LocalApiStatus {
    local_api.status(&app)
}

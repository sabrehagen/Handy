//! Opt-in loopback OpenAI-compatible HTTP API server managed by Handy.

pub mod http;
pub mod priority;
pub mod server;

use crate::engine_gate::{EngineGate, GateBusy};
use crate::local_api::server::{
    ApiBackend, ApiHealthSnapshot, ApiModelEntry, ApiModelsSnapshot, LocalApiConfig, RunningServer,
};
use crate::managers::model::ModelManager;
use crate::managers::transcription::{
    ExternalTranscriptionError, ExternalTranscriptionRequest, ExternalTranscriptionResult,
    TranscriptionManager,
};
use crate::settings::get_settings;
use log::{info, warn};
use serde::Serialize;
use specta::Type;
use std::sync::{Arc, Mutex, MutexGuard};
use tauri::{AppHandle, Manager};

/// Current runtime state of the local OpenAI-compatible HTTP API server.
#[derive(Clone, Debug, Serialize, Type)]
pub struct LocalApiStatus {
    pub enabled: bool,
    pub running: bool,
    pub port: u16,
    pub base_url: String,
    pub error: Option<String>,
}

struct ManagerState {
    server: Option<RunningServer>,
    last_error: Option<String>,
}

/// Manages the lifecycle of Handy's loopback HTTP API server.
pub struct LocalApiManager {
    gate: Arc<EngineGate>,
    state: Mutex<ManagerState>,
}

impl LocalApiManager {
    pub fn new(gate: Arc<EngineGate>) -> Self {
        Self {
            gate,
            state: Mutex::new(ManagerState {
                server: None,
                last_error: None,
            }),
        }
    }

    fn lock(&self) -> MutexGuard<'_, ManagerState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Reconciles the running server with persisted [`crate::settings::AppSettings`].
    ///
    /// Starts, stops, rebinds, or updates the low-priority `User-Agent` list in
    /// place as needed.
    pub fn reconcile(&self, app: &AppHandle) -> Result<LocalApiStatus, String> {
        let settings = get_settings(app);
        self.apply_config(
            app,
            settings.local_api_enabled,
            settings.local_api_port,
            settings.local_api_low_priority_user_agents,
        )
    }

    /// Applies an explicit desired configuration (used both at startup and by
    /// settings commands so failed binds can roll back cleanly).
    pub fn apply_config(
        &self,
        app: &AppHandle,
        enabled: bool,
        port: u16,
        low_priority_user_agents: Vec<String>,
    ) -> Result<LocalApiStatus, String> {
        let mut state = self.lock();

        if !enabled {
            if let Some(server) = state.server.take() {
                info!("Stopping local API server on port {}", server.port());
                server.stop();
            }
            state.last_error = None;
            return Ok(LocalApiStatus {
                enabled: false,
                running: false,
                port,
                base_url: format!("http://127.0.0.1:{}", port),
                error: None,
            });
        }

        if let Some(existing) = state.server.as_ref() {
            if existing.port() == port {
                existing.update_low_priority_user_agents(low_priority_user_agents);
                state.last_error = None;
                return Ok(LocalApiStatus {
                    enabled: true,
                    running: true,
                    port,
                    base_url: format!("http://127.0.0.1:{}", port),
                    error: None,
                });
            }
        }

        // Port changed: stop the old listener before binding the new port.
        if let Some(old_server) = state.server.take() {
            info!(
                "Rebinding local API server from port {} to {}",
                old_server.port(),
                port
            );
            old_server.stop();
        }

        let backend = Arc::new(TauriApiBackend { app: app.clone() });
        let config = LocalApiConfig::new(port, low_priority_user_agents);
        match RunningServer::start(config, Arc::clone(&self.gate), backend) {
            Ok(server) => {
                let bound_port = server.port();
                state.server = Some(server);
                state.last_error = None;
                Ok(LocalApiStatus {
                    enabled: true,
                    running: true,
                    port: bound_port,
                    base_url: format!("http://127.0.0.1:{}", bound_port),
                    error: None,
                })
            }
            Err(err) => {
                warn!("Local API server failed to start: {}", err);
                state.last_error = Some(err.clone());
                Err(err)
            }
        }
    }

    pub fn status(&self, app: &AppHandle) -> LocalApiStatus {
        let settings = get_settings(app);
        let state = self.lock();
        let running_port = state.server.as_ref().map(RunningServer::port);
        let port = running_port.unwrap_or(settings.local_api_port);
        LocalApiStatus {
            enabled: settings.local_api_enabled,
            running: running_port.is_some(),
            port,
            base_url: format!("http://127.0.0.1:{}", port),
            error: state.last_error.clone(),
        }
    }
}

struct TauriApiBackend {
    app: AppHandle,
}

impl ApiBackend for TauriApiBackend {
    fn models(&self) -> ApiModelsSnapshot {
        let settings = get_settings(&self.app);
        let tm = self.app.state::<Arc<TranscriptionManager>>();
        let mm = self.app.state::<Arc<ModelManager>>();

        let active_id = tm
            .get_current_model()
            .filter(|id| !id.is_empty())
            .unwrap_or(settings.selected_model);
        if active_id.is_empty() {
            return ApiModelsSnapshot::default();
        }

        let is_downloaded = mm
            .get_model_info(&active_id)
            .is_some_and(|info| info.is_downloaded);
        if !is_downloaded {
            return ApiModelsSnapshot::default();
        }

        ApiModelsSnapshot {
            models: vec![ApiModelEntry {
                id: active_id,
                object: "model",
                created: 0,
                owned_by: "handy",
                ready: true,
                loaded: tm.is_model_loaded(),
            }],
        }
    }

    fn health(&self) -> ApiHealthSnapshot {
        let settings = get_settings(&self.app);
        let tm = self.app.state::<Arc<TranscriptionManager>>();
        let model = tm
            .get_current_model()
            .filter(|id| !id.is_empty())
            .or_else(|| (!settings.selected_model.is_empty()).then_some(settings.selected_model));
        ApiHealthSnapshot {
            model,
            model_loaded: tm.is_model_loaded(),
        }
    }

    fn transcribe(
        &self,
        audio: Vec<f32>,
        req: ExternalTranscriptionRequest,
        yield_between_chunks: &mut dyn FnMut() -> Result<(), GateBusy>,
    ) -> Result<ExternalTranscriptionResult, ExternalTranscriptionError> {
        let tm = self.app.state::<Arc<TranscriptionManager>>();
        tm.transcribe_external(audio, req, yield_between_chunks)
    }
}

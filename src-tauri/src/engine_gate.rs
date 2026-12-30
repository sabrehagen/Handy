//! Transport-independent priority gate for Handy's single transcription engine.
//!
//! Handy owns at most one `transcribe-cpp` model worker at a time. Interactive
//! dictation always takes priority over external API requests and background
//! jobs:
//!
//! 1. Direct Handy dictation (in-process)
//! 2. Normal external API requests (default HTTP clients)
//! 3. Low-priority external API requests (e.g. `X-Handy-Priority: low` or a
//!    configured low-priority `User-Agent`) and background jobs
//!
//! External callers wait in a bounded priority queue while dictation or another
//! external transcription holds the engine, falling back to [`GateBusy`] (HTTP
//! `429 Too Many Requests` + `Retry-After`) if the queue is full or the wait
//! cap expires.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Default maximum time an external caller waits in the queue before receiving
/// a busy (`429 Retry-After`) response.
pub const DEFAULT_MAX_WAIT: Duration = Duration::from_secs(20);

/// Default maximum number of waiting external callers in the queue.
pub const DEFAULT_MAX_QUEUE_DEPTH: usize = 16;

/// Suggested `Retry-After` delay (seconds) returned when the engine is busy.
pub const DEFAULT_RETRY_AFTER_SECS: u64 = 2;

/// Priority tier for a caller competing for Handy's transcription worker.
///
/// Lower discriminant values represent higher priority.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum RequestPriority {
    /// Interactive Handy dictation (highest priority).
    Dictation = 0,
    /// Standard external API requests.
    Normal = 1,
    /// Deprioritized external API requests and background jobs.
    Low = 2,
}

/// Reason an external caller could not acquire the transcription engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GateBusy {
    /// The queue already has the maximum number of waiting requests.
    QueueFull { retry_after_secs: u64 },
    /// Waiting in the queue exceeded the caller's wait budget.
    TimedOut {
        retry_after_secs: u64,
        dictation_active: bool,
    },
    /// The caller's cancel flag (e.g. server shutdown) fired while waiting.
    Cancelled,
}

impl GateBusy {
    pub fn retry_after_secs(&self) -> u64 {
        match self {
            Self::QueueFull { retry_after_secs } => *retry_after_secs,
            Self::TimedOut {
                retry_after_secs, ..
            } => *retry_after_secs,
            Self::Cancelled => DEFAULT_RETRY_AFTER_SECS,
        }
    }

    pub fn message(&self) -> &'static str {
        match self {
            Self::QueueFull { .. } => "Handy transcription queue is full; please retry shortly.",
            Self::TimedOut {
                dictation_active: true,
                ..
            } => "Handy is busy with interactive dictation; please retry shortly.",
            Self::TimedOut {
                dictation_active: false,
                ..
            } => "Handy transcription engine is busy; please retry shortly.",
            Self::Cancelled => "Handy local API server is shutting down.",
        }
    }
}

/// Observable snapshot of the gate for health endpoints and diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GateSnapshot {
    pub dictation_active: bool,
    pub active_external: bool,
    pub queue_depth: usize,
}

#[derive(Debug, Clone, Copy)]
struct Waiter {
    id: u64,
    priority: RequestPriority,
}

struct GateState {
    dictation_active: bool,
    active_external: bool,
    next_id: u64,
    /// Ordered by `(priority, id)` ascending (highest priority first, FIFO
    /// within the same priority tier).
    queue: Vec<Waiter>,
}

/// Coordinates exclusive external access to Handy's transcription worker while
/// giving interactive dictation strict priority.
pub struct EngineGate {
    state: Mutex<GateState>,
    wake: Condvar,
    max_queue_depth: usize,
}

impl Default for EngineGate {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_QUEUE_DEPTH)
    }
}

impl EngineGate {
    pub fn new(max_queue_depth: usize) -> Self {
        Self {
            state: Mutex::new(GateState {
                dictation_active: false,
                active_external: false,
                next_id: 1,
                queue: Vec::new(),
            }),
            wake: Condvar::new(),
            max_queue_depth: max_queue_depth.max(1),
        }
    }

    fn lock(&self) -> MutexGuard<'_, GateState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Updates whether interactive Handy dictation is currently active
    /// (recording, streaming, transcribing, or delivering).
    ///
    /// Called from [`crate::tray::set_tray_state`] whenever tray state changes.
    pub fn set_dictation_active(&self, active: bool) {
        let notify = {
            let mut state = self.lock();
            if state.dictation_active == active {
                false
            } else {
                state.dictation_active = active;
                !active
            }
        };
        if notify {
            self.wake.notify_all();
        }
    }

    /// Whether interactive dictation is currently active or waiting to use the
    /// engine. Multi-chunk external transcriptions check this between chunks so
    /// dictation never waits behind a long file.
    pub fn is_dictation_active(&self) -> bool {
        self.lock().dictation_active
    }

    /// Current gate telemetry.
    pub fn snapshot(&self) -> GateSnapshot {
        let state = self.lock();
        GateSnapshot {
            dictation_active: state.dictation_active,
            active_external: state.active_external,
            queue_depth: state.queue.len(),
        }
    }

    /// Wakes all waiting callers (for example after setting a server stop flag).
    pub fn wake_all(&self) {
        self.wake.notify_all();
    }

    /// Acquires exclusive external access to the transcription engine according
    /// to `priority`, waiting up to `max_wait`.
    ///
    /// While `dictation_active` is true, external callers wait until dictation
    /// completes or `max_wait` expires. When the engine becomes free, the
    /// highest-priority waiter (FIFO within the same tier) is granted next.
    pub fn acquire(
        self: &Arc<Self>,
        priority: RequestPriority,
        max_wait: Duration,
        cancel: Option<&AtomicBool>,
    ) -> Result<EngineLease, GateBusy> {
        let deadline = Instant::now() + max_wait;
        let mut state = self.lock();

        if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Err(GateBusy::Cancelled);
        }

        // Fast path: engine is completely idle and nobody is waiting ahead.
        if !state.dictation_active && !state.active_external && state.queue.is_empty() {
            state.active_external = true;
            return Ok(EngineLease {
                gate: Arc::clone(self),
                priority,
            });
        }

        if state.queue.len() >= self.max_queue_depth {
            return Err(GateBusy::QueueFull {
                retry_after_secs: DEFAULT_RETRY_AFTER_SECS,
            });
        }

        let waiter_id = state.next_id;
        state.next_id = state.next_id.wrapping_add(1).max(1);
        insert_waiter(
            &mut state.queue,
            Waiter {
                id: waiter_id,
                priority,
            },
        );

        loop {
            if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                remove_waiter(&mut state.queue, waiter_id);
                self.wake.notify_all();
                return Err(GateBusy::Cancelled);
            }

            let is_front = state.queue.first().is_some_and(|w| w.id == waiter_id);
            if !state.dictation_active && !state.active_external && is_front {
                state.queue.remove(0);
                state.active_external = true;
                return Ok(EngineLease {
                    gate: Arc::clone(self),
                    priority,
                });
            }

            let now = Instant::now();
            if now >= deadline {
                let dictation_active = state.dictation_active;
                remove_waiter(&mut state.queue, waiter_id);
                self.wake.notify_all();
                return Err(GateBusy::TimedOut {
                    retry_after_secs: DEFAULT_RETRY_AFTER_SECS,
                    dictation_active,
                });
            }

            let remaining = deadline.saturating_duration_since(now);
            let wait_slice = if cancel.is_some() {
                remaining.min(Duration::from_millis(250))
            } else {
                remaining
            };

            let (next_state, _) = self
                .wake
                .wait_timeout(state, wait_slice)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state = next_state;
        }
    }

    fn release_external(&self) {
        {
            let mut state = self.lock();
            state.active_external = false;
        }
        self.wake.notify_all();
    }
}

/// RAII lease granting exclusive external use of Handy's transcription engine.
///
/// Releasing (dropping) the lease immediately wakes the next highest-priority
/// waiter.
pub struct EngineLease {
    gate: Arc<EngineGate>,
    priority: RequestPriority,
}

impl EngineLease {
    pub fn priority(&self) -> RequestPriority {
        self.priority
    }

    /// Returns `true` if interactive dictation became active while this lease
    /// was held, signaling that multi-chunk external work should yield.
    pub fn should_yield_to_dictation(&self) -> bool {
        self.gate.is_dictation_active()
    }
}

impl Drop for EngineLease {
    fn drop(&mut self) {
        self.gate.release_external();
    }
}

fn insert_waiter(queue: &mut Vec<Waiter>, waiter: Waiter) {
    let pos = queue
        .iter()
        .position(|existing| (waiter.priority, waiter.id) < (existing.priority, existing.id))
        .unwrap_or(queue.len());
    queue.insert(pos, waiter);
}

fn remove_waiter(queue: &mut Vec<Waiter>, id: u64) {
    if let Some(pos) = queue.iter().position(|w| w.id == id) {
        queue.remove(pos);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::thread;

    #[test]
    fn grants_immediately_when_idle() {
        let gate = Arc::new(EngineGate::default());
        let lease = gate
            .acquire(RequestPriority::Normal, Duration::from_secs(1), None)
            .expect("idle gate should grant immediately");
        assert_eq!(lease.priority(), RequestPriority::Normal);
        assert!(gate.snapshot().active_external);
        drop(lease);
        assert!(!gate.snapshot().active_external);
    }

    #[test]
    fn dictation_blocks_external_until_finished() {
        let gate = Arc::new(EngineGate::default());
        gate.set_dictation_active(true);

        let gate_bg = Arc::clone(&gate);
        let handle = thread::spawn(move || {
            let start = Instant::now();
            let lease = gate_bg
                .acquire(RequestPriority::Normal, Duration::from_secs(2), None)
                .expect("should succeed once dictation ends");
            let elapsed = start.elapsed();
            drop(lease);
            elapsed
        });

        thread::sleep(Duration::from_millis(60));
        assert_eq!(gate.snapshot().queue_depth, 1);
        gate.set_dictation_active(false);

        let elapsed = handle.join().unwrap();
        assert!(elapsed >= Duration::from_millis(50));
        assert!(elapsed < Duration::from_secs(1));
    }

    #[test]
    fn returns_timed_out_busy_when_dictation_outlasts_wait_cap() {
        let gate = Arc::new(EngineGate::default());
        gate.set_dictation_active(true);

        let err = gate
            .acquire(RequestPriority::Low, Duration::from_millis(50), None)
            .err()
            .expect("should time out while dictation stays active");

        assert_eq!(
            err,
            GateBusy::TimedOut {
                retry_after_secs: DEFAULT_RETRY_AFTER_SECS,
                dictation_active: true,
            }
        );
        assert_eq!(gate.snapshot().queue_depth, 0);
    }

    #[test]
    fn rejects_immediately_when_queue_is_full() {
        let gate = Arc::new(EngineGate::new(1));
        let _held = gate
            .acquire(RequestPriority::Normal, Duration::from_secs(1), None)
            .unwrap();

        let gate_w1 = Arc::clone(&gate);
        let started = Arc::new(Barrier::new(2));
        let started_w1 = Arc::clone(&started);
        let w1 = thread::spawn(move || {
            started_w1.wait();
            gate_w1.acquire(RequestPriority::Low, Duration::from_millis(200), None)
        });

        started.wait();
        // Wait until w1 enters the queue.
        let deadline = Instant::now() + Duration::from_secs(1);
        while gate.snapshot().queue_depth < 1 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(gate.snapshot().queue_depth, 1);

        let err = gate
            .acquire(RequestPriority::Normal, Duration::from_secs(1), None)
            .err()
            .expect("second waiter should hit max_queue_depth=1");
        assert_eq!(
            err,
            GateBusy::QueueFull {
                retry_after_secs: DEFAULT_RETRY_AFTER_SECS,
            }
        );

        drop(_held);
        assert!(w1.join().unwrap().is_ok());
    }

    #[test]
    fn normal_priority_runs_ahead_of_queued_low_priority() {
        let gate = Arc::new(EngineGate::default());
        gate.set_dictation_active(true);

        let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));

        let gate_low = Arc::clone(&gate);
        let order_low = Arc::clone(&order);
        let low_handle = thread::spawn(move || {
            let _lease = gate_low
                .acquire(RequestPriority::Low, Duration::from_secs(2), None)
                .expect("low priority should eventually run");
            order_low.lock().unwrap().push("low");
            thread::sleep(Duration::from_millis(20));
        });

        // Ensure low priority is queued first.
        let deadline = Instant::now() + Duration::from_secs(1);
        while gate.snapshot().queue_depth < 1 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(gate.snapshot().queue_depth, 1);

        let gate_norm = Arc::clone(&gate);
        let order_norm = Arc::clone(&order);
        let norm_handle = thread::spawn(move || {
            let _lease = gate_norm
                .acquire(RequestPriority::Normal, Duration::from_secs(2), None)
                .expect("normal priority should run first");
            order_norm.lock().unwrap().push("normal");
            thread::sleep(Duration::from_millis(20));
        });

        // Ensure both are queued before releasing dictation.
        let deadline = Instant::now() + Duration::from_secs(1);
        while gate.snapshot().queue_depth < 2 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(gate.snapshot().queue_depth, 2);

        gate.set_dictation_active(false);
        low_handle.join().unwrap();
        norm_handle.join().unwrap();

        assert_eq!(*order.lock().unwrap(), vec!["normal", "low"]);
    }

    #[test]
    fn cancel_flag_wakes_waiter_immediately() {
        let gate = Arc::new(EngineGate::default());
        gate.set_dictation_active(true);
        let cancel = Arc::new(AtomicBool::new(false));

        let gate_bg = Arc::clone(&gate);
        let cancel_bg = Arc::clone(&cancel);
        let handle = thread::spawn(move || {
            gate_bg.acquire(
                RequestPriority::Low,
                Duration::from_secs(10),
                Some(&cancel_bg),
            )
        });

        let deadline = Instant::now() + Duration::from_secs(1);
        while gate.snapshot().queue_depth < 1 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }

        cancel.store(true, Ordering::Release);
        gate.wake_all();

        let err = handle.join().unwrap().err().expect("should be cancelled");
        assert_eq!(err, GateBusy::Cancelled);
        assert_eq!(gate.snapshot().queue_depth, 0);
    }
}

// SPDX-License-Identifier: GPL-3.0-only

use std::{
    sync::{Mutex, OnceLock},
    time::{Duration, Instant},
};

use calloop::{
    LoopHandle,
    timer::{TimeoutAction, Timer},
};
use smithay::input::Seat;

use crate::{
    shell::{CosmicMapped, grabs::SeatMoveGrabState},
    state::State,
};

const TICK_MS: u64 = 8;

struct DimConfig {
    target: f32,
    // Duration of fading background windows from 1.0 down to `target` while grab is active.
    fade_in: Duration,
    // Duration of restoring background windows from `target` back to 1.0 after grab ends.
    fade_out: Duration,
}

fn config() -> &'static DimConfig {
    static CONFIG: OnceLock<DimConfig> = OnceLock::new();
    CONFIG.get_or_init(|| {
        let target = std::env::var("COSMIC_DRAG_DIM_ALPHA")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .map(|v| v.clamp(0.0, 1.0))
            .unwrap_or(0.30);
        let fade_in_ms = std::env::var("COSMIC_DRAG_DIM_IN_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(200);
        let fade_out_ms = std::env::var("COSMIC_DRAG_DIM_OUT_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(240);
        DimConfig {
            target,
            fade_in: Duration::from_millis(fade_in_ms),
            fade_out: Duration::from_millis(fade_out_ms),
        }
    })
}

struct DimState {
    grabbing: bool,
    last_grabbed: Option<CosmicMapped>,
    last_change: Instant,
    from_factor: f32,
    seat: Option<Seat<State>>,
    timer_running: bool,
}

impl Default for DimState {
    fn default() -> Self {
        Self {
            grabbing: false,
            last_grabbed: None,
            last_change: Instant::now(),
            from_factor: 1.0,
            seat: None,
            timer_running: false,
        }
    }
}

fn state() -> &'static Mutex<DimState> {
    static STATE: OnceLock<Mutex<DimState>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(DimState::default()))
}

fn factor_at(s: &DimState, now: Instant, goal: f32) -> f32 {
    let cfg = config();
    let dur = if s.grabbing { cfg.fade_in } else { cfg.fade_out };
    if dur.is_zero() {
        return goal;
    }
    let elapsed = now.saturating_duration_since(s.last_change).as_secs_f64() / dur.as_secs_f64();
    let t = elapsed.clamp(0.0, 1.0);
    // Quintic smootherstep easing: zero velocity and acceleration at both ends.
    let tf = t as f32;
    let eased = tf * tf * tf * (tf * (tf * 6.0 - 15.0) + 10.0);
    s.from_factor + (goal - s.from_factor) * eased
}

fn grab_window_of(seat: &Seat<State>) -> Option<CosmicMapped> {
    seat.user_data()
        .get::<SeatMoveGrabState>()
        .and_then(|g| g.lock().ok())
        .and_then(|guard| guard.as_ref().map(|s| s.element()))
}

/// Synchronizes grab state transition and returns (current_factor, goal, still_animating).
fn step_locked(s: &mut DimState, now: Instant) -> (f32, bool, bool) {
    let cfg = config();
    let grab_window = s.seat.as_ref().and_then(grab_window_of);
    let grabbing_now = grab_window.is_some() && cfg.target < 0.999;

    if s.grabbing != grabbing_now {
        let goal_now = if grabbing_now { cfg.target } else { 1.0 };
        let cur = factor_at(s, now, goal_now);
        s.from_factor = cur;
        s.last_change = now;
        s.grabbing = grabbing_now;
    }

    if grabbing_now {
        if let Some(w) = grab_window {
            s.last_grabbed = Some(w);
        }
    }

    let goal = if s.grabbing { cfg.target } else { 1.0 };
    let factor = factor_at(s, now, goal);
    let animating = (factor - goal).abs() > 1e-4;

    if !animating {
        // Snap to exact goal value so render frames are bit-exact once settled.
        s.from_factor = goal;
        s.last_change = now;
        if !s.grabbing {
            s.last_grabbed = None;
        }
    }

    (factor, s.grabbing, animating)
}

#[derive(Clone)]
pub struct DragDimFrame {
    pub grabbing: bool,
    pub factor: f32,
    pub grabbed: Option<CosmicMapped>,
}

impl DragDimFrame {
    pub fn inactive() -> Self {
        Self {
            grabbing: false,
            factor: 1.0,
            grabbed: None,
        }
    }

    pub fn enabled(&self) -> bool {
        config().target < 0.999
    }

    #[inline]
    pub fn alpha_for(&self, mapped: &CosmicMapped) -> f32 {
        if !self.enabled() || self.factor >= 0.999 {
            return 1.0;
        }
        if let Some(grabbed) = &self.grabbed {
            if grabbed == mapped || grabbed.key() == mapped.key() {
                return 1.0;
            }
        }
        self.factor
    }
}

impl Default for DragDimFrame {
    fn default() -> Self {
        Self::inactive()
    }
}

pub fn note_seat(seat: &Seat<State>) {
    let mut s = state().lock().unwrap();
    s.seat = Some(seat.clone());
}

pub fn current_frame(seat: &Seat<State>) -> DragDimFrame {
    if config().target >= 0.999 {
        return DragDimFrame::inactive();
    }
    let now = Instant::now();
    let mut s = state().lock().unwrap();
    s.seat = Some(seat.clone());
    let (factor, grabbing, animating) = step_locked(&mut s, now);

    if !grabbing && !animating && (factor - 1.0).abs() < 1e-4 {
        return DragDimFrame::inactive();
    }

    DragDimFrame {
        grabbing,
        factor,
        grabbed: s.last_grabbed.clone(),
    }
}

pub fn has_active_dim_anim() -> bool {
    let cfg = config();
    if cfg.target >= 0.999 {
        return false;
    }
    let now = Instant::now();
    let s = state().lock().unwrap();
    let goal = if s.grabbing { cfg.target } else { 1.0 };
    let cur = factor_at(&s, now, goal);
    (cur - goal).abs() > 1e-4
}

/// Starts (or keeps) a periodic calloop timer that advances the dim interpolation and
/// explicitly schedules output renders, independent of mouse motion events.
pub fn kick_timer(evlh: &LoopHandle<'static, State>) {
    let cfg = config();
    if cfg.target >= 0.999 {
        return;
    }

    {
        let mut s = state().lock().unwrap();
        if s.timer_running {
            return;
        }
        s.timer_running = true;
    }

    let mut handle = evlh.clone();
    let inserted = handle.insert_source(
        Timer::from_duration(Duration::from_millis(TICK_MS)),
        |_, _, comp_state: &mut State| {
            let now = Instant::now();
            let (animating, factor, goal) = {
                let mut s = state().lock().unwrap();
                let (f, _, a) = step_locked(&mut s, now);
                let g = if s.grabbing { config().target } else { 1.0 };
                (a, f, g)
            };

            // Render one more frame when settling so exact goal value is drawn on screen.
            let outputs: Vec<_> = comp_state
                .common
                .shell
                .read()
                .outputs()
                .cloned()
                .collect::<Vec<_>>();
            for output in &outputs {
                comp_state.backend.schedule_render(&output);
            }
            let _ = (factor, goal);

            if animating {
                TimeoutAction::ToDuration(Duration::from_millis(TICK_MS))
            } else {
                let mut s = state().lock().unwrap();
                s.timer_running = false;
                TimeoutAction::Drop
            }
        },
    );

    if inserted.is_err() {
        state().lock().unwrap().timer_running = false;
    }
}

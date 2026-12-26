use std::{
    borrow::{Borrow, BorrowMut},
    cell::RefCell,
    sync::{LazyLock, Mutex},
    time::{Duration, Instant},
};

struct CachedDockIcon {
    rect: Rectangle<i32, Local>,
    tex: GlesTexture,
    size: Size<i32, Physical>,
    captured_at: Instant,
}

thread_local! {
    static CACHED_DOCK_ICON: RefCell<Option<CachedDockIcon>> = const { RefCell::new(None) };
    static PENDING_MORPH_OVERLAYS: RefCell<Vec<RescaleRenderElement<TextureRenderElement<GlesTexture>>>> = const { RefCell::new(Vec::new()) };
}

pub fn push_pending_morph_overlay(elem: RescaleRenderElement<TextureRenderElement<GlesTexture>>) {
    PENDING_MORPH_OVERLAYS.with(|cell| cell.borrow_mut().push(elem));
}

pub fn take_pending_morph_overlays() -> Vec<RescaleRenderElement<TextureRenderElement<GlesTexture>>> {
    PENDING_MORPH_OVERLAYS.with(|cell| std::mem::take(&mut *cell.borrow_mut()))
}

fn cache_dock_icon_snapshot(rect: Rectangle<i32, Local>, tex: GlesTexture, size: Size<i32, Physical>) {
    CACHED_DOCK_ICON.with(|cell| {
        *cell.borrow_mut() = Some(CachedDockIcon {
            rect,
            tex,
            size,
            captured_at: Instant::now(),
        });
    });
}

fn get_cached_dock_icon(target_rect: Rectangle<i32, Local>) -> Option<(GlesTexture, Size<i32, Physical>)> {
    CACHED_DOCK_ICON.with(|cell| {
        let borrow = cell.borrow();
        let cached = borrow.as_ref()?;
        if cached.captured_at.elapsed() > Duration::from_secs(3) {
            return None;
        }
        // Accept cached icon if its center is near target_rect (within 96px)
        let dx = (cached.rect.loc.x - target_rect.loc.x).abs();
        let dy = (cached.rect.loc.y - target_rect.loc.y).abs();
        if dx <= 96 && dy <= 64 {
            Some((cached.tex.clone(), cached.size))
        } else {
            None
        }
    })
}

use smithay::{
    backend::{
        allocator::Fourcc,
        renderer::{
            Bind, Color32F, Frame, Offscreen, Renderer,
            element::{
                Kind, RenderElement,
                surface::{WaylandSurfaceRenderElement, render_elements_from_surface_tree},
                texture::{TextureRenderBuffer, TextureRenderElement},
                utils::RescaleRenderElement,
            },
            gles::{
                GlesError, GlesRenderer, GlesTexProgram, GlesTexture, Uniform, UniformName,
                UniformType, ffi,
            },
            utils::draw_render_elements,
        },
    },
    desktop::{LayerSurface, layer_map_for_output},
    output::Output,
    utils::{Buffer, Physical, Point, Rectangle, Scale, Size, Transform},
};

use crate::{
    backend::render::{
        animations::blur_open,
        element::AsGlowRenderer,
    },
    shell::CosmicMappedRenderElement,
    utils::{geometry::{Local, PointLocalExt, RectExt, RectLocalExt, SizeExt}, prelude::OutputExt},
};

pub static WINDOW_MORPH_SHADER: &str = include_str!("../shaders/window_morph.frag");
pub static DOCK_SQUISH_SHADER: &str = include_str!("../shaders/dock_squish.frag");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MorphMode {
    Minimize,
    Unminimize,
    DockOpen,
}

#[derive(Debug, Clone)]
struct DockPressState {
    icon_rect: Rectangle<i32, Local>,
    pressed_at: Instant,
    released_at: Option<Instant>,
    consumed: bool,
    /// Set for pinned left-side Dock app launches: icon detaches (scale=0) and regrows in place!
    regrow_at: Option<Instant>,
}

static DOCK_PRESS_STATE: LazyLock<Mutex<Option<DockPressState>>> = LazyLock::new(|| Mutex::new(None));

pub fn record_dock_press(icon_rect: Rectangle<i32, Local>) {
    if let Ok(mut guard) = DOCK_PRESS_STATE.lock() {
        *guard = Some(DockPressState {
            icon_rect,
            pressed_at: Instant::now(),
            released_at: None,
            consumed: false,
            regrow_at: None,
        });
    }
}

pub fn record_dock_release() {
    if let Ok(mut guard) = DOCK_PRESS_STATE.lock() {
        if let Some(st) = guard.as_mut() {
            if st.released_at.is_none() {
                st.released_at = Some(Instant::now());
            }
        }
    }
}

/// For pinned Dock apps (left side): claim the launch rect and trigger in-place icon detach + regrow.
pub fn take_recent_dock_launch() -> Option<Rectangle<i32, Local>> {
    if let Ok(mut guard) = DOCK_PRESS_STATE.lock() {
        if let Some(st) = guard.as_mut() {
            if !st.consumed && st.pressed_at.elapsed() < Duration::from_millis(2500) {
                st.consumed = true;
                st.regrow_at = Some(Instant::now());
                return Some(st.icon_rect);
            }
        }
    }
    None
}

/// For minimized background apps (right side): consume press without regrowing an icon in place.
pub fn consume_dock_press_no_regrow() {
    if let Ok(mut guard) = DOCK_PRESS_STATE.lock() {
        if let Some(st) = guard.as_mut() {
            st.consumed = true;
            st.regrow_at = None;
        }
    }
}

static LAST_UNMINIMIZE_AT: LazyLock<Mutex<Option<Instant>>> = LazyLock::new(|| Mutex::new(None));
static LAST_MINIMIZE_AT: LazyLock<Mutex<Option<Instant>>> = LazyLock::new(|| Mutex::new(None));

/// Called when a minimized window begins flying out of the Dock so the Dock holds its width briefly
/// while the icon flies out, then smoothly contracts.
pub fn notify_window_unminimized() {
    if let Ok(mut guard) = LAST_UNMINIMIZE_AT.lock() {
        *guard = Some(Instant::now());
    }
}

/// Called when a window begins minimizing into the Dock so the Dock expands smoothly first
/// and fades in the newly opened slot as the window lands.
pub fn notify_window_minimized() {
    if let Ok(mut guard) = LAST_MINIMIZE_AT.lock() {
        *guard = Some(Instant::now());
    }
}

#[derive(Debug, Clone)]
struct DockResizeState {
    last_target: Rectangle<i32, Local>,
    from_rect: Rectangle<i32, Local>,
    to_rect: Rectangle<i32, Local>,
    started_at: Instant,
    delay_secs: f32,
    dur_secs: f32,
    expanding: bool,
    reveal_start_local_x: f32,
    active: bool,
}

#[derive(Debug, Clone, Copy)]
struct DockResizeEval {
    rect: Rectangle<i32, Local>,
    reveal_local_x: f32,
    reveal_alpha: f32,
}

static DOCK_RESIZE_STATE: LazyLock<Mutex<Option<DockResizeState>>> = LazyLock::new(|| Mutex::new(None));

fn eval_dock_resize_progress(st: &DockResizeState) -> (f32, bool) {
    let elapsed = st.started_at.elapsed().as_secs_f32();
    if elapsed >= st.delay_secs + st.dur_secs {
        return (1.0, true);
    }
    if elapsed <= st.delay_secs {
        return (0.0, false);
    }
    let u = ((elapsed - st.delay_secs) / st.dur_secs).clamp(0.0, 1.0);
    let t = if st.expanding {
        // Expanding: brisk ease-out cubic so Dock opens space ahead of the landing window
        1.0 - (1.0 - u).powi(3)
    } else {
        // Contracting: smooth ease-in-out cubic so Dock gently pulls in after icon flies out
        if u < 0.5 {
            4.0 * u * u * u
        } else {
            1.0 - (-2.0 * u + 2.0).powi(3) / 2.0
        }
    };
    (t, false)
}

fn eval_dock_resize_rect(visible_rect: Rectangle<i32, Local>) -> Option<DockResizeEval> {
    let mut guard = DOCK_RESIZE_STATE.lock().ok()?;
    let now = Instant::now();
    match guard.as_mut() {
        None => {
            *guard = Some(DockResizeState {
                last_target: visible_rect,
                from_rect: visible_rect,
                to_rect: visible_rect,
                started_at: now,
                delay_secs: 0.0,
                dur_secs: 0.36,
                expanding: false,
                reveal_start_local_x: 99999.0,
                active: false,
            });
            None
        }
        Some(st) => {
            let dw = (visible_rect.size.w - st.last_target.size.w).abs();
            let dh = (visible_rect.size.h - st.last_target.size.h).abs();
            if dh >= 6 {
                st.last_target = visible_rect;
                st.from_rect = visible_rect;
                st.to_rect = visible_rect;
                st.active = false;
                return None;
            }
            if dw >= 4 && dw <= 320 {
                let cur = if st.active {
                    let (t, _) = eval_dock_resize_progress(st);
                    let lerp = |a: i32, b: i32| (a as f32 + (b - a) as f32 * t).round() as i32;
                    Rectangle::new(
                        Point::from((lerp(st.from_rect.loc.x, st.to_rect.loc.x), visible_rect.loc.y)),
                        Size::from((lerp(st.from_rect.size.w, st.to_rect.size.w).max(8), visible_rect.size.h)),
                    )
                } else {
                    st.last_target
                };
                let expanding = visible_rect.size.w > cur.size.w;
                let recent_unmin = LAST_UNMINIMIZE_AT
                    .lock()
                    .ok()
                    .and_then(|g| *g)
                    .is_some_and(|t| t.elapsed() < Duration::from_millis(650));
                let recent_min = LAST_MINIMIZE_AT
                    .lock()
                    .ok()
                    .and_then(|g| *g)
                    .is_some_and(|t| t.elapsed() < Duration::from_millis(650));

                let (delay_secs, dur_secs) = if expanding {
                    // Expand immediately so the Dock opens room first, then window lands in
                    (0.0, if recent_min { 0.36 } else { 0.34 })
                } else if recent_unmin {
                    // Unminimize: icon flies out first (180ms hold), then Dock smoothly contracts (420ms)
                    (0.18, 0.42)
                } else {
                    // App closed: smooth contraction
                    (0.0, 0.38)
                };

                tracing::info!(
                    from_w = cur.size.w,
                    to_w = visible_rect.size.w,
                    expanding,
                    delay_secs,
                    dur_secs,
                    "Dock bar resize animation started"
                );

                st.reveal_start_local_x = if expanding {
                    (cur.size.w as f32 - 8.0).max(0.0)
                } else {
                    99999.0
                };
                st.from_rect = cur;
                st.to_rect = visible_rect;
                st.last_target = visible_rect;
                st.started_at = now;
                st.delay_secs = delay_secs;
                st.dur_secs = dur_secs;
                st.expanding = expanding;
                st.active = true;
            } else {
                st.last_target = visible_rect;
                if st.active {
                    st.to_rect = visible_rect;
                }
            }

            if !st.active {
                return None;
            }
            let (t, done) = eval_dock_resize_progress(st);
            if done {
                st.active = false;
                return None;
            }
            let lerp = |a: i32, b: i32| (a as f32 + (b - a) as f32 * t).round() as i32;
            let rect = Rectangle::new(
                Point::from((lerp(st.from_rect.loc.x, st.to_rect.loc.x), visible_rect.loc.y)),
                Size::from((lerp(st.from_rect.size.w, st.to_rect.size.w).max(8), visible_rect.size.h)),
            );
            let reveal_alpha = if st.expanding {
                smoothstep(0.32, 0.95, t)
            } else {
                1.0
            };
            Some(DockResizeEval {
                rect,
                reveal_local_x: st.reveal_start_local_x,
                reveal_alpha,
            })
        }
    }
}

fn has_active_dock_resize() -> bool {
    if let Ok(guard) = DOCK_RESIZE_STATE.lock() {
        if let Some(st) = guard.as_ref() {
            return st.active
                && st.started_at.elapsed().as_secs_f32() < (st.delay_secs + st.dur_secs + 0.08);
        }
    }
    false
}

/// Returns true while the Dock icon jelly-squish or Dock bar resize is actively animating.
pub fn has_active_dock_fx() -> bool {
    eval_dock_squish_scale().is_some() || has_active_dock_resize()
}

/// Evaluates the live jelly-squish scale for a pressed Dock icon:
/// - While pressed: smoothly squishes 1.0 -> 0.74 over ~130ms (lush, tactile jelly feel)
/// - On release (unconsumed): springs back 0.74 -> 1.09 -> 1.00 over 440ms
/// - Once consumed by Open/Unminimize: settles over 180ms as the flying window launches out
pub fn eval_dock_squish_scale() -> Option<(Rectangle<i32, Local>, f32)> {
    let guard = DOCK_PRESS_STATE.lock().ok()?;
    let st = guard.as_ref()?;
    let press_t = st.pressed_at.elapsed().as_secs_f32();
    let squished = 1.0 - 0.22 * (1.0 - (-press_t * 14.0).exp());

    if st.consumed {
        // Left-side pinned app launch: icon detaches (scale=0 for 120ms) then elastically regrows 0 -> 1.08 -> 1.00!
        if let Some(regrow_start) = st.regrow_at {
            let rt = regrow_start.elapsed().as_secs_f32();
            let hold = 0.12;
            let grow_dur = 0.42;
            if rt < hold {
                return Some((st.icon_rect, 0.0));
            }
            let gt = rt - hold;
            if gt >= grow_dur {
                return None;
            }
            let u = (gt / grow_dur).clamp(0.0, 1.0);
            let s = (1.0 - exp_decay(u, 5.2)).clamp(0.0, 1.0);
            return Some((st.icon_rect, s));
        }
        // Right-side minimized app restore: icon disappears into the flying window (no regrow)
        return None;
    }

    match st.released_at {
        None => {
            if press_t > 4.0 {
                return None;
            }
            Some((st.icon_rect, squished))
        }
        Some(rel) => {
            let rt = rel.elapsed().as_secs_f32();
            let dur = 0.34;
            if rt >= dur {
                return None;
            }
            let u = (rt / dur).clamp(0.0, 1.0);
            // Smoothly return from squished (~0.78) back to exact 1.00 (never enlarge > 1.0)
            let s = (1.0 - (1.0 - squished) * exp_decay(u, 5.0)).clamp(0.0, 1.0);
            Some((st.icon_rect, s))
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SpringMinimizeConfig {
    pub duration: Duration,
    pub snap: f32,
    pub bounce: f32,
    pub taper: f32,
    pub max_radius_ratio: f32,
}

pub static SPRING_MINIMIZE_CONFIG: LazyLock<SpringMinimizeConfig> = LazyLock::new(|| {
    let duration_ms = std::env::var("COSMIC_MINIMIZE_ANIM_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(580)
        .clamp(180, 2000);
    let snap = std::env::var("COSMIC_MINIMIZE_ANIM_SNAP")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(4.8)
        .clamp(1.5, 10.0);
    let bounce = std::env::var("COSMIC_MINIMIZE_ANIM_BOUNCE")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(4.8)
        .clamp(3.2, 10.0);
    let taper = std::env::var("COSMIC_MINIMIZE_ANIM_TAPER")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.0)
        .clamp(0.0, 0.30);
    let max_radius_ratio = std::env::var("COSMIC_MINIMIZE_ANIM_RADIUS")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.38)
        .clamp(0.05, 0.50);

    SpringMinimizeConfig {
        duration: Duration::from_millis(duration_ms),
        snap,
        bounce,
        taper,
        max_radius_ratio,
    }
});

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn exp_decay(u: f32, k: f32) -> f32 {
    let u = u.clamp(0.0, 1.0);
    let ek = (-k).exp();
    (((-k * u).exp() - ek) / (1.0 - ek).max(1e-5)).clamp(0.0, 1.0)
}

#[inline]
fn unmin_spring_decay(u: f32, k: f32) -> f32 {
    let u = u.clamp(0.0, 1.0);
    (-k * u).exp() * (1.5 * std::f32::consts::PI * u).cos()
}

pub fn eval_spring_rect(
    from: Rectangle<i32, Local>,
    to: Rectangle<i32, Local>,
    initial_velocity: (f32, f32),
    elapsed_secs: f32,
    mode: MorphMode,
) -> Rectangle<i32, Local> {
    let cfg = *SPRING_MINIMIZE_CONFIG;
    let dur = match mode {
        MorphMode::DockOpen => blur_open::OPEN_ANIM_CONFIG.duration.as_secs_f32().max(0.05),
        _ => cfg.duration.as_secs_f32().max(0.05),
    };
    let u = (elapsed_secs / dur).clamp(0.0, 1.0);

    let from_cx = from.loc.x as f32 + from.size.w as f32 * 0.5;
    let from_cy = from.loc.y as f32 + from.size.h as f32 * 0.5;
    let to_cx = to.loc.x as f32 + to.size.w as f32 * 0.5;
    let to_cy = to.loc.y as f32 + to.size.h as f32 * 0.5;

    match mode {
        MorphMode::Minimize => {
            // Phase 1 (0.00 -> 0.76): fast-start -> progressive slowdown into Dock icon
            // Phase 2 (0.76 -> 1.00): micro jelly-impact rebound right at the Dock icon slot!
            let travel_end = 0.68_f32;
            if u <= travel_end {
                let tu = (u / travel_end).clamp(0.0, 1.0);
                let d = exp_decay(tu, cfg.snap);
                let w = cfg.snap / (dur * travel_end);
                let vel_term = elapsed_secs.max(0.0) * (-w * elapsed_secs.max(0.0)).exp();
                let cx = to_cx + (from_cx - to_cx) * d + initial_velocity.0 * vel_term;
                let cy = to_cy + (from_cy - to_cy) * d + initial_velocity.1 * vel_term;
                let rw = (to.size.w as f32 + (from.size.w as f32 - to.size.w as f32) * d).max(4.0);
                let rh = (to.size.h as f32 + (from.size.h as f32 - to.size.h as f32) * d).max(4.0);
                Rectangle::new(
                    Point::from(((cx - rw * 0.5).round() as i32, (cy - rh * 0.5).round() as i32)),
                    Size::from((rw.round() as i32, rh.round() as i32)),
                )
            } else {
                let lu = ((u - travel_end) / (1.0 - travel_end)).clamp(0.0, 1.0);
                // Soft cushion impact & return: 1.00 -> 0.85 -> 1.00 (never enlarges icon > 1.0)
                let impact_scale =
                    (1.0 - 0.15 * (std::f32::consts::PI * lu).sin()).clamp(0.5, 1.0);
                let rw = (to.size.w as f32 * impact_scale).max(4.0);
                let rh = (to.size.h as f32 * impact_scale).max(4.0);
                Rectangle::new(
                    Point::from(((to_cx - rw * 0.5).round() as i32, (to_cy - rh * 0.5).round() as i32)),
                    Size::from((rw.round() as i32, rh.round() as i32)),
                )
            }
        }
        MorphMode::Unminimize | MorphMode::DockOpen => {
            // Start from slightly squished icon (0.84) so it seamlessly flows out of the jelly press rebound
            let start_w = from.size.w as f32 * 0.76;
            let start_h = from.size.h as f32 * 0.76;
            let bounce_k = if mode == MorphMode::DockOpen {
                (cfg.bounce + 0.3).clamp(3.2, 10.0)
            } else {
                cfg.bounce
            };
            let d = unmin_spring_decay(u, bounce_k);
            let cx = to_cx + (from_cx - to_cx) * d;
            let cy = to_cy + (from_cy - to_cy) * d;
            let rw = (to.size.w as f32 + (start_w - to.size.w as f32) * d).max(4.0);
            let rh = (to.size.h as f32 + (start_h - to.size.h as f32) * d).max(4.0);
            Rectangle::new(
                Point::from(((cx - rw * 0.5).round() as i32, (cy - rh * 0.5).round() as i32)),
                Size::from((rw.round() as i32, rh.round() as i32)),
            )
        }
    }
}

pub fn eval_minimize_alpha(u: f32) -> f32 {
    // Keep full opacity through the icon micro-rebound; subtle fade only in last 3% for seamless handoff
    1.0 - smoothstep(0.96, 1.0, u)
}

pub fn eval_unminimize_alpha(_u: f32) -> f32 {
    1.0
}

pub fn eval_unminimize_focus_alpha(u: f32) -> f32 {
    smoothstep(0.45, 0.85, u)
}

#[derive(Debug, Clone)]
pub struct WindowMorphShader {
    program: GlesTexProgram,
}

impl WindowMorphShader {
    pub fn compile(renderer: &mut GlesRenderer) -> Result<WindowMorphShader, GlesError> {
        let program = renderer.compile_custom_texture_shader(
            WINDOW_MORPH_SHADER,
            &[
                UniformName::new("tex_size", UniformType::_2f),
                UniformName::new("travel_dir", UniformType::_2f),
                UniformName::new("taper_amount", UniformType::_1f),
                UniformName::new("corner_radius", UniformType::_1f),
            ],
        )?;
        Ok(WindowMorphShader { program })
    }

    pub fn get<R: AsGlowRenderer>(renderer: &R) -> Option<Self> {
        Borrow::<GlesRenderer>::borrow(renderer.glow_renderer())
            .egl_context()
            .user_data()
            .get::<WindowMorphShader>()
            .cloned()
    }
}

#[derive(Debug, Clone)]
pub struct DockSquishShader {
    program: GlesTexProgram,
}

impl DockSquishShader {
    pub fn compile(renderer: &mut GlesRenderer) -> Result<DockSquishShader, GlesError> {
        let program = renderer.compile_custom_texture_shader(
            DOCK_SQUISH_SHADER,
            &[
                UniformName::new("dock_size", UniformType::_2f),
                UniformName::new("out_size", UniformType::_2f),
                UniformName::new("icon_rect", UniformType::_4f),
                UniformName::new("squish_scale", UniformType::_1f),
                UniformName::new("reveal_x", UniformType::_1f),
                UniformName::new("reveal_alpha", UniformType::_1f),
                UniformName::new("corner_radius", UniformType::_1f),
            ],
        )?;
        Ok(DockSquishShader { program })
    }

    pub fn get<R: AsGlowRenderer>(renderer: &R) -> Option<Self> {
        Borrow::<GlesRenderer>::borrow(renderer.glow_renderer())
            .egl_context()
            .user_data()
            .get::<DockSquishShader>()
            .cloned()
    }
}

/// Renders a Dock LayerSurface with exact coordinate alignment, supporting BOTH:
/// 1) Live jelly-squish on the clicked icon cell (`icon_rect`)
/// 2) Smooth spring-eased Dock bar expansion/contraction when icons are added or removed
/// Returns None if neither effect is active for this layer (zero overhead normal rendering).
fn read_dock_border_radius_override() -> Option<f32> {
    let home = std::env::var_os("HOME")?;
    let path = std::path::Path::new(&home)
        .join(".config/cosmic/com.system76.CosmicPanel.Dock/v1/border_radius_override");
    let text = std::fs::read_to_string(path).ok()?;
    let trimmed = text.trim();
    let inner = trimmed.strip_prefix("Some(")?.strip_suffix(')')?;
    inner.trim().parse::<f32>().ok()
}

pub fn render_squished_dock_layer<R>(
    renderer: &mut R,
    layer: &LayerSurface,
    surface_origin_local: Point<i32, Local>,
    visible_rect_local: Rectangle<i32, Local>,
    dock_corner_radius_logical: f32,
    output_size_h: i32,
    output_scale: f64,
) -> Option<RescaleRenderElement<TextureRenderElement<GlesTexture>>>
where
    R: AsGlowRenderer,
    R::TextureId: Send + Clone + 'static,
{
    // Strictly match the bottom Dock pill bar (exclude tooltips, popups, OSD, notifications)
    let ns_is_dock = layer.namespace().to_ascii_lowercase().contains("dock");
    let is_dock = (ns_is_dock || visible_rect_local.loc.y > output_size_h - 160)
        && visible_rect_local.size.w >= 160
        && visible_rect_local.size.h >= 40
        && visible_rect_local.size.h <= 120;
    if !is_dock {
        return None;
    }

    let resize_eval = eval_dock_resize_rect(visible_rect_local);
    let squish_info = eval_dock_squish_scale().filter(|(rect, _)| visible_rect_local.overlaps(*rect));
    if resize_eval.is_none() && squish_info.is_none() {
        return None;
    }

    let shader = DockSquishShader::get(renderer)?;
    let dock_phys_size = visible_rect_local
        .size
        .as_logical()
        .to_physical_precise_round(output_scale);
    if dock_phys_size.w <= 0 || dock_phys_size.h <= 0 {
        return None;
    }

    // CRITICAL: offset the surface tree by (surface_origin - visible_rect.loc) so transparent
    // popup/tooltip padding above the Dock pill is stripped and tex_dock aligns 1:1 with visible_rect!
    let surf_offset_phys = Point::<i32, Local>::from((
        surface_origin_local.x - visible_rect_local.loc.x,
        surface_origin_local.y - visible_rect_local.loc.y,
    ))
    .as_logical()
    .to_physical_precise_round(output_scale);

    let elems: Vec<WaylandSurfaceRenderElement<R>> = render_elements_from_surface_tree(
        renderer,
        layer.wl_surface(),
        surf_offset_phys,
        output_scale,
        1.0,
        Kind::Unspecified,
    );
    if elems.is_empty() {
        return None;
    }

    let dock_buf_size = dock_phys_size.to_logical(1).to_buffer(1, Transform::Normal);
    let full_rect = Rectangle::from_size(dock_phys_size);
    let mut tex_dock = Offscreen::<GlesTexture>::create_buffer(renderer, Fourcc::Abgr8888, dock_buf_size)
        .ok()?;
    {
        let mut fb = renderer.bind(&mut tex_dock).ok()?;
        let mut frame = renderer.render(&mut fb, dock_phys_size, Transform::Normal).ok()?;
        frame.clear(Color32F::TRANSPARENT, &[full_rect]).ok()?;
        draw_render_elements(&mut frame, output_scale, &elems, &[full_rect]).ok()?;
        let _ = frame.finish().ok()?;
        std::mem::drop(fb);
    }

    let target_rect = resize_eval.map(|e| e.rect).unwrap_or(visible_rect_local);
    let out_phys_size = target_rect
        .size
        .as_logical()
        .to_physical_precise_round(output_scale);
    let out_buf_size = out_phys_size.to_logical(1).to_buffer(1, Transform::Normal);
    let out_full_rect = Rectangle::from_size(out_phys_size);

    let (rel_icon_uniform, squish_scale) = if let Some((icon_rect, s)) = squish_info {
        let rel_icon: Rectangle<i32, Physical> = Rectangle::<i32, Local>::new(
            Point::from((
                icon_rect.loc.x - visible_rect_local.loc.x,
                icon_rect.loc.y - visible_rect_local.loc.y,
            )),
            icon_rect.size,
        )
        .as_logical()
        .to_physical_precise_round(output_scale);
        // Snapshot the crisp un-squished icon pixels from tex_dock while it's still on the Dock!
        if rel_icon.size.w > 4 && rel_icon.size.h > 4 {
            let ic_buf_size = rel_icon.size.to_logical(1).to_buffer(1, Transform::Normal);
            let ic_full = Rectangle::from_size(rel_icon.size);
            let gles_snap: &mut GlesRenderer = renderer.glow_renderer_mut().borrow_mut();
            if let Ok(mut snap_tex) = gles_snap.create_buffer(Fourcc::Abgr8888, ic_buf_size) {
                if let Ok(mut fb) = gles_snap.bind(&mut snap_tex) {
                    if let Ok(mut frame) = gles_snap.render(&mut fb, rel_icon.size, Transform::Normal) {
                        let _ = frame.clear(Color32F::TRANSPARENT, &[ic_full]);
                        let _ = frame.render_texture_from_to(
                            &tex_dock,
                            Rectangle::<f64, Buffer>::new((rel_icon.loc.x as f64, rel_icon.loc.y as f64).into(), (rel_icon.size.w as f64, rel_icon.size.h as f64).into()),
                            ic_full,
                            &[ic_full],
                            &[ic_full],
                            Transform::Normal,
                            1.0,
                            None,
                            &[],
                        );
                        let _ = frame.finish();
                    }
                }
                cache_dock_icon_snapshot(icon_rect, snap_tex, rel_icon.size);
            }
        }
        (
            [
                rel_icon.loc.x as f32,
                rel_icon.loc.y as f32,
                rel_icon.size.w as f32,
                rel_icon.size.h as f32,
            ],
            s,
        )
    } else {
        ([-1000.0, -1000.0, 1.0, 1.0], 1.0)
    };

    let gles: &mut GlesRenderer = renderer.glow_renderer_mut().borrow_mut();
    let mut tex_out = gles.create_buffer(Fourcc::Abgr8888, out_buf_size).ok()?;
    {
        let mut fb = gles.bind(&mut tex_out).ok()?;
        let mut frame = gles.render(&mut fb, out_phys_size, Transform::Normal).ok()?;
        frame.clear(Color32F::TRANSPARENT, &[out_full_rect]).ok()?;
        let reveal_x_phys = resize_eval
            .map(|e| (e.reveal_local_x as f64 * output_scale) as f32)
            .unwrap_or(99999.0);
        let reveal_alpha = resize_eval.map(|e| e.reveal_alpha).unwrap_or(1.0);
        let squish_uniforms = [
            Uniform::new("dock_size", [dock_phys_size.w as f32, dock_phys_size.h as f32]),
            Uniform::new("out_size", [out_phys_size.w as f32, out_phys_size.h as f32]),
            Uniform::new("icon_rect", rel_icon_uniform),
            Uniform::new("squish_scale", squish_scale),
            Uniform::new("reveal_x", reveal_x_phys),
            Uniform::new("reveal_alpha", reveal_alpha),
            Uniform::new(
                "corner_radius",
                if dock_corner_radius_logical > 0.5 {
                    (dock_corner_radius_logical as f64 * output_scale) as f32
                } else if let Some(cfg_r) = read_dock_border_radius_override() {
                    (cfg_r as f64 * output_scale) as f32
                } else {
                    out_phys_size.h as f32 * 0.5
                },
            ),
        ];
        frame
            .render_texture_from_to(
                &tex_dock,
                Rectangle::from_size(dock_buf_size.to_f64()),
                out_full_rect,
                &[out_full_rect],
                &[out_full_rect],
                Transform::Normal,
                1.0,
                Some(&shader.program),
                &squish_uniforms[..],
            )
            .ok()?;
        let _ = frame.finish().ok()?;
        std::mem::drop(fb);
    }

    let tex_buf = TextureRenderBuffer::from_texture(
        renderer.glow_renderer(),
        tex_out,
        1,
        Transform::Normal,
        None,
    );
    let loc_phys = target_rect
        .loc
        .as_logical()
        .to_physical_precise_round(output_scale);
    let tex_elem = TextureRenderElement::from_texture_render_buffer(
        Point::<f64, Physical>::from((loc_phys.x as f64, loc_phys.y as f64)),
        &tex_buf,
        Some(1.0),
        None,
        None,
        Kind::Unspecified,
    );

    Some(RescaleRenderElement::from_element(
        tex_elem,
        loc_phys,
        Scale::from(1.0),
    ))
}

/// Captures the exact live Dock icon pixels at `icon_rect` from the Dock LayerSurface.
fn capture_dock_icon_texture<R>(
    renderer: &mut R,
    output: &Output,
    icon_rect: Rectangle<i32, Local>,
    output_scale: f64,
) -> Option<(GlesTexture, Size<i32, Physical>)>
where
    R: AsGlowRenderer,
    R::TextureId: Send + Clone + 'static,
{
    let out_h = output.geometry().size.h;
    let map = layer_map_for_output(output);
    let (layer_surface, surface_origin) = map.layers().find_map(|layer| {
        let geo = map.layer_geometry(layer)?.as_local();
        let is_dock = geo.loc.y > out_h - 140
            && geo.size.w >= 180
            && geo.size.h >= 40
            && geo.size.h <= 110;
        if is_dock && geo.overlaps(icon_rect) {
            let inner_loc = layer.geometry().loc;
            let origin = Point::<i32, Local>::from((geo.loc.x - inner_loc.x, geo.loc.y - inner_loc.y));
            Some((layer.wl_surface().clone(), origin))
        } else {
            None
        }
    })?;
    std::mem::drop(map);

    let icon_phys_size = icon_rect
        .size
        .as_logical()
        .to_physical_precise_round(output_scale);
    if icon_phys_size.w <= 2 || icon_phys_size.h <= 2 {
        return None;
    }

    let offset_phys = Point::<i32, Local>::from((
        surface_origin.x - icon_rect.loc.x,
        surface_origin.y - icon_rect.loc.y,
    ))
    .as_logical()
    .to_physical_precise_round(output_scale);

    let elems: Vec<WaylandSurfaceRenderElement<R>> = render_elements_from_surface_tree(
        renderer,
        &layer_surface,
        offset_phys,
        output_scale,
        1.0,
        Kind::Unspecified,
    );
    if elems.is_empty() {
        return None;
    }

    let icon_buf_size = icon_phys_size.to_logical(1).to_buffer(1, Transform::Normal);
    let full_rect = Rectangle::from_size(icon_phys_size);
    let mut tex_icon = Offscreen::<GlesTexture>::create_buffer(renderer, Fourcc::Abgr8888, icon_buf_size)
        .ok()?;
    {
        let mut fb = renderer.bind(&mut tex_icon).ok()?;
        let mut frame = renderer.render(&mut fb, icon_phys_size, Transform::Normal).ok()?;
        frame.clear(Color32F::TRANSPARENT, &[full_rect]).ok()?;
        draw_render_elements(&mut frame, output_scale, &elems, &[full_rect]).ok()?;
        let _ = frame.finish().ok()?;
        std::mem::drop(fb);
    }

    Some((tex_icon, icon_phys_size))
}

pub fn render_morphed_window<R>(
    renderer: &mut R,
    output: &Output,
    elements: &[CosmicMappedRenderElement<R>],
    src_phys_size: Size<i32, Physical>,
    cur_phys_geo: Rectangle<i32, Physical>,
    from_local: Rectangle<i32, Local>,
    to_local: Rectangle<i32, Local>,
    output_scale: f64,
    u: f32,
    alpha: f32,
    mode: MorphMode,
) -> Option<RescaleRenderElement<TextureRenderElement<GlesTexture>>>
where
    R: AsGlowRenderer,
    R::TextureId: Send + Clone + 'static,
    CosmicMappedRenderElement<R>: RenderElement<R>,
{
    if src_phys_size.w <= 0
        || src_phys_size.h <= 0
        || cur_phys_geo.size.w <= 2
        || cur_phys_geo.size.h <= 2
        || elements.is_empty()
        || alpha <= 0.002
    {
        return None;
    }

    let shader = WindowMorphShader::get(renderer)?;
    let cfg = *SPRING_MINIMIZE_CONFIG;
    let is_expanding = matches!(mode, MorphMode::Unminimize | MorphMode::DockOpen);

    let dock_icon_rect = if is_expanding { from_local } else { to_local };
    let captured_icon = if is_expanding {
        get_cached_dock_icon(dock_icon_rect)
            .or_else(|| capture_dock_icon_texture(renderer, output, dock_icon_rect, output_scale))
    } else {
        capture_dock_icon_texture(renderer, output, dock_icon_rect, output_scale)
            .or_else(|| get_cached_dock_icon(dock_icon_rect))
    };

    let (anchor_from, anchor_to) = if is_expanding {
        (to_local, from_local)
    } else {
        (from_local, to_local)
    };
    let dx = (anchor_to.loc.x as f32 + anchor_to.size.w as f32 * 0.5)
        - (anchor_from.loc.x as f32 + anchor_from.size.w as f32 * 0.5);
    let dy = (anchor_to.loc.y as f32 + anchor_to.size.h as f32 * 0.5)
        - (anchor_from.loc.y as f32 + anchor_from.size.h as f32 * 0.5);
    let dist = (dx * dx + dy * dy).sqrt();
    let travel_dir = if dist > 1.0 {
        [dx / dist, dy / dist]
    } else {
        [0.0, 1.0]
    };

    let d_norm = match mode {
        MorphMode::Minimize => exp_decay((u / 0.68).clamp(0.0, 1.0), cfg.snap),
        MorphMode::Unminimize => unmin_spring_decay(u, cfg.bounce).clamp(0.0, 1.0),
        MorphMode::DockOpen => unmin_spring_decay(u, (cfg.bounce + 0.3).clamp(3.2, 10.0)).clamp(0.0, 1.0),
    };
    let spring_prog = (1.0 - d_norm).clamp(0.0, 1.0);
    let morph_p = if is_expanding { 1.0 - spring_prog } else { spring_prog };

    let taper_env = 4.0 * morph_p * (1.0 - morph_p);
    let taper_amount = cfg.taper * taper_env;

    let min_dim = cur_phys_geo.size.w.min(cur_phys_geo.size.h) as f32;
    let base_r = (12.0 * output_scale as f32).min(min_dim * 0.25);
    let max_r = min_dim * cfg.max_radius_ratio;
    let corner_radius = base_r + (max_r - base_r) * morph_p;

    // Solid Porter-Duff crossfade: base layer stays 100% opaque while top layer blends smoothly over it,
    // completely eliminating the semi-transparent ghosting dip in the middle of the morph!
    let mix_t = match mode {
        MorphMode::Unminimize => smoothstep(0.10, 0.36, u),
        MorphMode::DockOpen => smoothstep(0.10, 0.36, u),
        MorphMode::Minimize => smoothstep(0.34, 0.66, u),
    };
    let (icon_alpha, win_alpha) = if captured_icon.is_some() {
        if is_expanding {
            // Base = icon (100% solid until window fully covers it), Top = window (0 -> 1)
            (if mix_t < 0.995 { alpha } else { 0.0 }, mix_t * alpha)
        } else {
            // Minimize: Base = window (100% solid until icon fully covers it), Top = icon (0 -> 1)
            (mix_t * alpha, if mix_t < 0.995 { alpha } else { 0.0 })
        }
    } else {
        (0.0, alpha)
    };

    let src_buf_size = src_phys_size.to_logical(1).to_buffer(1, Transform::Normal);
    let src_full_rect = Rectangle::from_size(src_phys_size);
    let mut tex_sharp = Offscreen::<GlesTexture>::create_buffer(renderer, Fourcc::Abgr8888, src_buf_size)
        .ok()?;
    {
        let mut fb = renderer.bind(&mut tex_sharp).ok()?;
        let mut frame = renderer.render(&mut fb, src_phys_size, Transform::Normal).ok()?;
        frame.clear(Color32F::TRANSPARENT, &[src_full_rect]).ok()?;
        draw_render_elements(&mut frame, output_scale, elements, &[src_full_rect]).ok()?;
        let _ = frame.finish().ok()?;
        std::mem::drop(fb);
    }

    let out_size = cur_phys_geo.size;
    let out_buf_size = out_size.to_logical(1).to_buffer(1, Transform::Normal);
    let out_full_rect = Rectangle::from_size(out_size);
    let gles: &mut GlesRenderer = renderer.glow_renderer_mut().borrow_mut();

    // For DockOpen, seamlessly bridge into the blur-to-focus open animation!
    let tex_window = if mode == MorphMode::DockOpen && win_alpha > 0.005 {
        let blur_norm = blur_open::eval_open_blur_norm(u) * 0.65;
        blur_open::blur_gles_texture(gles, tex_sharp, src_phys_size, blur_norm, output_scale)
    } else {
        tex_sharp
    };

    let mut tex_out = gles.create_buffer(Fourcc::Abgr8888, out_buf_size).ok()?;
    {
        let mut fb = gles.bind(&mut tex_out).ok()?;
        let mut frame = gles.render(&mut fb, out_size, Transform::Normal).ok()?;
        frame.clear(Color32F::TRANSPARENT, &[out_full_rect]).ok()?;
        frame.with_context(|gl| unsafe {
            gl.TexParameteri(ffi::TEXTURE_2D, ffi::TEXTURE_WRAP_S, ffi::CLAMP_TO_EDGE as i32);
            gl.TexParameteri(ffi::TEXTURE_2D, ffi::TEXTURE_WRAP_T, ffi::CLAMP_TO_EDGE as i32);
        }).ok()?;

        let draw_icon = |frame: &mut smithay::backend::renderer::gles::GlesFrame<'_, '_>, a: f32| {
            if let Some((ref tex_icon, icon_phys_size)) = captured_icon {
                if a > 0.003 {
                    let icon_buf_size = icon_phys_size.to_logical(1).to_buffer(1, Transform::Normal);
                    let _ = frame.render_texture_from_to(
                        tex_icon,
                        Rectangle::from_size(icon_buf_size.to_f64()),
                        out_full_rect,
                        &[out_full_rect],
                        &[],
                        Transform::Normal,
                        a.clamp(0.0, 1.0),
                        Some(&shader.program),
                        &[
                            Uniform::new("tex_size", [out_size.w as f32, out_size.h as f32]),
                            Uniform::new("travel_dir", travel_dir),
                            Uniform::new("taper_amount", taper_amount),
                            Uniform::new("corner_radius", corner_radius),
                        ],
                    );
                }
            }
        };
        let draw_win = |frame: &mut smithay::backend::renderer::gles::GlesFrame<'_, '_>, a: f32| {
            if a > 0.003 {
                let _ = frame.render_texture_from_to(
                    &tex_window,
                    Rectangle::from_size(src_buf_size.to_f64()),
                    out_full_rect,
                    &[out_full_rect],
                    &[],
                    Transform::Normal,
                    a.clamp(0.0, 1.0),
                    Some(&shader.program),
                    &[
                        Uniform::new("tex_size", [out_size.w as f32, out_size.h as f32]),
                        Uniform::new("travel_dir", travel_dir),
                        Uniform::new("taper_amount", taper_amount),
                        Uniform::new("corner_radius", corner_radius),
                    ],
                );
            }
        };

        if is_expanding {
            // Base = solid icon, Top = window fading in over it
            draw_icon(&mut frame, icon_alpha);
            draw_win(&mut frame, win_alpha);
        } else {
            // Minimize: Base = solid window, Top = icon fading in over it
            draw_win(&mut frame, win_alpha);
            draw_icon(&mut frame, icon_alpha);
        }

        let _ = frame.finish().ok()?;
        std::mem::drop(fb);
    }

    let tex_buf = TextureRenderBuffer::from_texture(
        renderer.glow_renderer(),
        tex_out,
        1,
        Transform::Normal,
        None,
    );
    let loc = Point::<f64, Physical>::from((cur_phys_geo.loc.x as f64, cur_phys_geo.loc.y as f64));
    let tex_elem = TextureRenderElement::from_texture_render_buffer(
        loc,
        &tex_buf,
        Some(1.0),
        None,
        None,
        Kind::Unspecified,
    );

    Some(RescaleRenderElement::from_element(
        tex_elem,
        cur_phys_geo.loc,
        Scale::from(1.0),
    ))
}

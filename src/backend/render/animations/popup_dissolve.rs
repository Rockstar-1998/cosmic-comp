use std::{
    borrow::BorrowMut,
    cell::RefCell,
    collections::{HashMap, HashSet},
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

use smithay::{
    backend::{
        allocator::Fourcc,
        renderer::{
            Color32F, Frame, Offscreen,
            element::{
                Kind,
                surface::{WaylandSurfaceRenderElement, render_elements_from_surface_tree},
                texture::{TextureRenderBuffer, TextureRenderElement},
                utils::RescaleRenderElement,
            },
            gles::{GlesRenderer, GlesTexture},
            utils::draw_render_elements,
        },
    },
    desktop::LayerSurface,
    reexports::wayland_server::{Resource, backend::ObjectId, protocol::wl_surface::WlSurface},
    utils::{Physical, Point, Rectangle, Scale, Size, Transform},
    wayland::shell::{wlr_layer::Layer, xdg::PopupSurface},
};

use crate::{
    backend::render::{animations::blur_open, element::AsGlowRenderer},
    utils::geometry::{Local, PointLocalExt, SizeExt},
};

// Top-bar / panel popup dissolve timings (flat design preserved)
const POPUP_OPEN_MS: u64 = 220;
const POPUP_CLOSE_MS: u64 = 170;

// Centered overlay launchers (App Library & Launcher) ? measured from macOS Tahoe 110fps recordings:
// Open: center-anchored underdamped spring 1.095 -> 0.993 (-0.7% subtle undershoot) -> 1.000
// Close: center-anchored outward expand 1.000 -> 1.045/1.065 + rapid blur dissolve
const APPLIB_OPEN_MS: u64 = 300;
const APPLIB_CLOSE_MS: u64 = 150;
const LAUNCHER_OPEN_MS: u64 = 270;
const LAUNCHER_CLOSE_MS: u64 = 160;

static POPUP_ANIM_ACTIVE: AtomicBool = AtomicBool::new(false);

pub fn has_active_popup_anim() -> bool {
    POPUP_ANIM_ACTIVE.load(Ordering::Relaxed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OverlayKind {
    AppLibrary,
    Launcher,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SurfaceAnimKind {
    PanelPopup { anchor_top: bool },
    CenteredOverlay(OverlayKind),
}

impl SurfaceAnimKind {
    fn open_duration(self) -> Duration {
        match self {
            Self::PanelPopup { .. } => Duration::from_millis(POPUP_OPEN_MS),
            Self::CenteredOverlay(OverlayKind::AppLibrary) => Duration::from_millis(APPLIB_OPEN_MS),
            Self::CenteredOverlay(OverlayKind::Launcher) => Duration::from_millis(LAUNCHER_OPEN_MS),
        }
    }

    fn close_duration(self) -> Duration {
        match self {
            Self::PanelPopup { .. } => Duration::from_millis(POPUP_CLOSE_MS),
            Self::CenteredOverlay(OverlayKind::AppLibrary) => Duration::from_millis(APPLIB_CLOSE_MS),
            Self::CenteredOverlay(OverlayKind::Launcher) => Duration::from_millis(LAUNCHER_CLOSE_MS),
        }
    }
}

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

/// Physical underdamped spring displacement starting at x(0) = 1.0, v(0) = 0.0.
/// With zeta = 0.639, first undershoot is -0.0737 (so 1.095 -> 0.993 -> 1.000).
#[inline]
fn damped_spring_offset(elapsed_s: f32, duration_s: f32, zeta: f32, omega_n: f32) -> f32 {
    let u = (elapsed_s / duration_s).clamp(0.0, 1.0);
    if u >= 1.0 {
        return 0.0;
    }
    let one_minus_z2_sqrt = (1.0 - zeta * zeta).sqrt();
    let wd = omega_n * one_minus_z2_sqrt;
    let decay = (-zeta * omega_n * elapsed_s).exp();
    let raw = decay * ((wd * elapsed_s).cos() + (zeta / one_minus_z2_sqrt) * (wd * elapsed_s).sin());
    let tail_fade = 1.0 - smoothstep(0.85, 1.0, u);
    raw * tail_fade
}

struct LiveSurfaceAnim {
    opened_at: Instant,
    snapshot: Option<(GlesTexture, Rectangle<i32, Physical>)>,
    last_snapshot_at: Option<Instant>,
    kind: SurfaceAnimKind,
    output_scale: f64,
}

struct ClosingSurfaceAnim {
    tex: GlesTexture,
    rect_phys: Rectangle<i32, Physical>,
    started_at: Instant,
    kind: SurfaceAnimKind,
    output_scale: f64,
}

struct PopupAnimState {
    live: HashMap<ObjectId, LiveSurfaceAnim>,
    seen_this_frame: HashSet<ObjectId>,
    closing: Vec<ClosingSurfaceAnim>,
}

thread_local! {
    static STATE: RefCell<PopupAnimState> = RefCell::new(PopupAnimState {
        live: HashMap::new(),
        seen_this_frame: HashSet::new(),
        closing: Vec::new(),
    });
}

pub fn begin_frame() {
    STATE.with(|cell| {
        cell.borrow_mut().seen_this_frame.clear();
    });
}

fn capture_surface_texture<R>(
    renderer: &mut R,
    wl_surface: &WlSurface,
    surface_origin_local: Point<i32, Local>,
    visible_rect_local: Rectangle<i32, Local>,
    output_scale: f64,
) -> Option<(GlesTexture, Rectangle<i32, Physical>)>
where
    R: AsGlowRenderer,
    R::TextureId: Send + Clone + 'static,
{
    let phys_size = visible_rect_local
        .size
        .as_logical()
        .to_physical_precise_round(output_scale);
    if phys_size.w < 32 || phys_size.h < 32 {
        return None;
    }

    let surf_offset_phys = Point::<i32, Local>::from((
        surface_origin_local.x - visible_rect_local.loc.x,
        surface_origin_local.y - visible_rect_local.loc.y,
    ))
    .as_logical()
    .to_physical_precise_round(output_scale);

    let elems: Vec<WaylandSurfaceRenderElement<R>> = render_elements_from_surface_tree(
        renderer,
        wl_surface,
        surf_offset_phys,
        output_scale,
        1.0,
        Kind::Unspecified,
    );
    if elems.is_empty() {
        return None;
    }

    let buf_size = phys_size.to_logical(1).to_buffer(1, Transform::Normal);
    let full_rect = Rectangle::from_size(phys_size);
    let mut tex = Offscreen::<GlesTexture>::create_buffer(renderer, Fourcc::Abgr8888, buf_size).ok()?;
    {
        let mut fb = renderer.bind(&mut tex).ok()?;
        let mut frame = renderer.render(&mut fb, phys_size, Transform::Normal).ok()?;
        frame.clear(Color32F::TRANSPARENT, &[full_rect]).ok()?;
        draw_render_elements(&mut frame, output_scale, &elems, &[full_rect]).ok()?;
        let _ = frame.finish().ok()?;
        std::mem::drop(fb);
    }

    let loc_phys = visible_rect_local
        .loc
        .as_logical()
        .to_physical_precise_round(output_scale);
    Some((tex, Rectangle::new(loc_phys, phys_size)))
}

fn make_scaled_elem<R: AsGlowRenderer>(
    renderer: &R,
    tex: GlesTexture,
    rect_phys: Rectangle<i32, Physical>,
    scale_factor: f64,
    dy_phys: f64,
    alpha: f32,
    kind: SurfaceAnimKind,
) -> RescaleRenderElement<TextureRenderElement<GlesTexture>> {
    let tex_buf = TextureRenderBuffer::from_texture(
        renderer.glow_renderer(),
        tex,
        1,
        Transform::Normal,
        None,
    );
    let origin = match kind {
        SurfaceAnimKind::PanelPopup { anchor_top } => Point::<i32, Physical>::from((
            rect_phys.loc.x + rect_phys.size.w / 2,
            if anchor_top {
                rect_phys.loc.y
            } else {
                rect_phys.loc.y + rect_phys.size.h
            },
        )),
        SurfaceAnimKind::CenteredOverlay(_) => Point::<i32, Physical>::from((
            rect_phys.loc.x + rect_phys.size.w / 2,
            rect_phys.loc.y + rect_phys.size.h / 2,
        )),
    };
    let loc = Point::<f64, Physical>::from((
        rect_phys.loc.x as f64,
        rect_phys.loc.y as f64 + dy_phys,
    ));
    let tex_elem = TextureRenderElement::from_texture_render_buffer(
        loc,
        &tex_buf,
        Some(alpha.clamp(0.0, 1.0)),
        None,
        None,
        Kind::Unspecified,
    );
    RescaleRenderElement::from_element(tex_elem, origin, Scale::from(scale_factor))
}

fn classify_overlay_layer(
    layer: &LayerSurface,
    visible_rect_local: Rectangle<i32, Local>,
    output_size: Size<i32, Local>,
) -> Option<OverlayKind> {
    if !matches!(layer.layer(), Layer::Top | Layer::Overlay) {
        return None;
    }
    // Wait until the layer surface actually has a real non-trivial size (e.g. skip cosmic-launcher's 1x1 init)
    if visible_rect_local.size.w < 64 || visible_rect_local.size.h < 64 {
        return None;
    }

    let ns = layer.namespace().to_ascii_lowercase();
    const EXCLUDED: &[&str] = &[
        "dummy",
        "panel",
        "dock",
        "background",
        "wallpaper",
        "notification",
        "osd",
        "workspace",
        "lock",
        "tooltip",
        "popup",
        "cosmic-bg",
        "greeter",
    ];
    if EXCLUDED.iter().any(|k| ns.contains(k)) {
        return None;
    }

    if ns.contains("launcher") {
        return Some(OverlayKind::Launcher);
    }
    if ns.contains("app-library") || ns.contains("app_library") || ns.contains("library") {
        return Some(OverlayKind::AppLibrary);
    }

    let w = visible_rect_local.size.w;
    let h = visible_rect_local.size.h;
    let out_w = output_size.w.max(1);
    let out_h = output_size.h.max(1);
    let is_card_sized = w >= 360 && h >= 220 && w < out_w - 40 && h < out_h - 40;
    let cx = visible_rect_local.loc.x + w / 2;
    let is_centered_x = (cx - out_w / 2).abs() <= (out_w / 8);
    if is_card_sized && is_centered_x {
        if h >= 420 {
            Some(OverlayKind::AppLibrary)
        } else {
            Some(OverlayKind::Launcher)
        }
    } else {
        None
    }
}

fn render_opening_surface<R>(
    renderer: &mut R,
    wl_surface: &WlSurface,
    surface_origin_local: Point<i32, Local>,
    visible_rect_local: Rectangle<i32, Local>,
    kind: SurfaceAnimKind,
    output_scale: f64,
) -> Option<RescaleRenderElement<TextureRenderElement<GlesTexture>>>
where
    R: AsGlowRenderer,
    R::TextureId: Send + Clone + 'static,
{
    let id = wl_surface.id();
    let open_dur = kind.open_duration();

    // Check existing state without starting the timer until the surface actually has drawable content
    let existing = STATE.with(|cell| {
        let st = &mut *cell.borrow_mut();
        if let Some(entry) = st.live.get_mut(&id) {
            st.seen_this_frame.insert(id.clone());
            entry.kind = kind;
            entry.output_scale = output_scale;
            let el = entry.opened_at.elapsed();
            let snap_interval = match kind {
                SurfaceAnimKind::PanelPopup { .. } => Duration::from_millis(250),
                SurfaceAnimKind::CenteredOverlay(_) => Duration::from_millis(450),
            };
            let need_snap = entry.snapshot.is_none()
                || entry
                    .last_snapshot_at
                    .map(|t| t.elapsed() > snap_interval)
                    .unwrap_or(true);
            Some((el, need_snap))
        } else {
            None
        }
    });

    let (elapsed, need_snapshot) = match existing {
        Some(v) => v,
        None => {
            // First frame with real drawable buffer: capture first, then start animation clock
            let (tex_sharp, rect_phys) = capture_surface_texture(
                renderer,
                wl_surface,
                surface_origin_local,
                visible_rect_local,
                output_scale,
            )?;
            STATE.with(|cell| {
                let mut st = cell.borrow_mut();
                st.seen_this_frame.insert(id.clone());
                st.live.insert(
                    id.clone(),
                    LiveSurfaceAnim {
                        opened_at: Instant::now(),
                        snapshot: Some((tex_sharp.clone(), rect_phys)),
                        last_snapshot_at: Some(Instant::now()),
                        kind,
                        output_scale,
                    },
                );
            });
            let (scale_factor, dy_phys, alpha) = match kind {
                SurfaceAnimKind::PanelPopup { anchor_top } => {
                    (0.96, (if anchor_top { -6.0 } else { 6.0 }) * output_scale, 0.05)
                }
                SurfaceAnimKind::CenteredOverlay(OverlayKind::AppLibrary) => (1.095, 0.0, 0.12),
                SurfaceAnimKind::CenteredOverlay(OverlayKind::Launcher) => (1.095, 0.0, 0.45),
            };
            return Some(make_scaled_elem(
                renderer,
                tex_sharp,
                rect_phys,
                scale_factor,
                dy_phys,
                alpha,
                kind,
            ));
        }
    };

    if elapsed < open_dur {
        let captured = capture_surface_texture(
            renderer,
            wl_surface,
            surface_origin_local,
            visible_rect_local,
            output_scale,
        );
        let (tex_sharp, rect_phys) = match captured {
            Some((tex, rect)) => {
                STATE.with(|cell| {
                    if let Some(entry) = cell.borrow_mut().live.get_mut(&id) {
                        entry.snapshot = Some((tex.clone(), rect));
                        entry.last_snapshot_at = Some(Instant::now());
                    }
                });
                (tex, rect)
            }
            None => STATE.with(|cell| {
                cell.borrow()
                    .live
                    .get(&id)
                    .and_then(|e| e.snapshot.clone())
            })?,
        };

        let elapsed_s = elapsed.as_secs_f32();
        let dur_s = open_dur.as_secs_f32();
        let u = (elapsed_s / dur_s).clamp(0.0, 1.0);

        let (scale_factor, dy_phys, alpha, blur_norm) = match kind {
            SurfaceAnimKind::PanelPopup { anchor_top } => {
                let d = exp_decay(u, 5.2);
                let s = (1.0 - 0.04 * d) as f64;
                let dy = (if anchor_top { -6.0 } else { 6.0 }) * (d as f64) * output_scale;
                let a = (1.0 - exp_decay(u, 4.5)).clamp(0.0, 1.0);
                let b = (1.0 - smoothstep(0.0, 0.72, u)) * 0.32;
                (s, dy, a, b)
            }
            SurfaceAnimKind::CenteredOverlay(OverlayKind::AppLibrary) => {
                // 1.095 -> 0.993 (-0.7% subtle undershoot at ~155ms) -> 1.000 at 300ms
                // Crisp open (no heavy fullscreen blur allocs per frame, matches macOS Tahoe)
                let spring = damped_spring_offset(elapsed_s, dur_s, 0.639, 26.35);
                let s = (1.0 + 0.095 * spring) as f64;
                let a_u = (u / 0.38).clamp(0.0, 1.0);
                let a = (0.12 + 0.88 * (1.0 - exp_decay(a_u, 4.2))).clamp(0.0, 1.0);
                (s, 0.0, a, 0.0)
            }
            SurfaceAnimKind::CenteredOverlay(OverlayKind::Launcher) => {
                // 1.095 -> 0.993 (-0.7% subtle undershoot at ~140ms) -> 1.000 at 270ms
                let spring = damped_spring_offset(elapsed_s, dur_s, 0.639, 29.10);
                let s = (1.0 + 0.095 * spring) as f64;
                let a_u = (u / 0.22).clamp(0.0, 1.0);
                let a = (0.45 + 0.55 * (1.0 - exp_decay(a_u, 4.5))).clamp(0.0, 1.0);
                (s, 0.0, a, 0.0)
            }
        };

        let pixel_count = (rect_phys.size.w as i64) * (rect_phys.size.h as i64);
        let tex_final = if blur_norm > 0.01 && pixel_count <= 2_200_000 {
            let gles: &mut GlesRenderer = renderer.glow_renderer_mut().borrow_mut();
            blur_open::blur_gles_texture(gles, tex_sharp, rect_phys.size, blur_norm, output_scale)
        } else {
            tex_sharp
        };

        return Some(make_scaled_elem(
            renderer,
            tex_final,
            rect_phys,
            scale_factor,
            dy_phys,
            alpha,
            kind,
        ));
    }

    // Settled: periodically refresh snapshot so closing can animate smoothly after unmap
    if need_snapshot {
        if let Some((snap_tex, rect_phys)) = capture_surface_texture(
            renderer,
            wl_surface,
            surface_origin_local,
            visible_rect_local,
            output_scale,
        ) {
            STATE.with(|cell| {
                if let Some(entry) = cell.borrow_mut().live.get_mut(&id) {
                    entry.snapshot = Some((snap_tex, rect_phys));
                    entry.last_snapshot_at = Some(Instant::now());
                }
            });
        }
    }

    None
}

/// Renders an opening panel popup with flat dissolve + subtle micro-scale (0.96 -> 1.00).
pub fn render_opening_popup<R>(
    renderer: &mut R,
    popup: &PopupSurface,
    surface_origin_local: Point<i32, Local>,
    visible_rect_local: Rectangle<i32, Local>,
    output_size_h: i32,
    output_scale: f64,
) -> Option<RescaleRenderElement<TextureRenderElement<GlesTexture>>>
where
    R: AsGlowRenderer,
    R::TextureId: Send + Clone + 'static,
{
    if visible_rect_local.size.w < 120 || visible_rect_local.size.h < 80 {
        return None;
    }

    let anchor_top = (visible_rect_local.loc.y + visible_rect_local.size.h / 2) < (output_size_h / 2);
    render_opening_surface(
        renderer,
        popup.wl_surface(),
        surface_origin_local,
        visible_rect_local,
        SurfaceAnimKind::PanelPopup { anchor_top },
        output_scale,
    )
}

/// Renders an opening centered overlay LayerSurface (COSMIC App Library / Launcher)
/// with the 1.095 -> 0.993 -> 1.000 underdamped spring settle, preserving flat design.
pub fn render_opening_overlay_layer<R>(
    renderer: &mut R,
    layer: &LayerSurface,
    surface_origin_local: Point<i32, Local>,
    visible_rect_local: Rectangle<i32, Local>,
    output_size: Size<i32, Local>,
    output_scale: f64,
) -> Option<RescaleRenderElement<TextureRenderElement<GlesTexture>>>
where
    R: AsGlowRenderer,
    R::TextureId: Send + Clone + 'static,
{
    let overlay_kind = classify_overlay_layer(layer, visible_rect_local, output_size)?;
    render_opening_surface(
        renderer,
        layer.wl_surface(),
        surface_origin_local,
        visible_rect_local,
        SurfaceAnimKind::CenteredOverlay(overlay_kind),
        output_scale,
    )
}

/// Promotes any disappeared live popups/overlays into closing animations and returns
/// render elements for all currently closing surfaces.
pub fn finish_frame_closing_elements<R: AsGlowRenderer>(
    renderer: &mut R,
) -> Vec<RescaleRenderElement<TextureRenderElement<GlesTexture>>> {
    let mut closing_snapshot: Vec<(GlesTexture, Rectangle<i32, Physical>, f32, SurfaceAnimKind, f64)> =
        Vec::new();

    STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        let disappeared: Vec<ObjectId> = st
            .live
            .keys()
            .filter(|id| !st.seen_this_frame.contains(*id))
            .cloned()
            .collect();

        for id in disappeared {
            if let Some(live) = st.live.remove(&id) {
                if let Some((tex, rect_phys)) = live.snapshot {
                    st.closing.push(ClosingSurfaceAnim {
                        tex,
                        rect_phys,
                        started_at: Instant::now(),
                        kind: live.kind,
                        output_scale: live.output_scale,
                    });
                }
            }
        }

        st.closing
            .retain(|c| c.started_at.elapsed() < c.kind.close_duration());

        for c in &st.closing {
            let u = (c.started_at.elapsed().as_secs_f32()
                / c.kind.close_duration().as_secs_f32())
            .clamp(0.0, 1.0);
            closing_snapshot.push((c.tex.clone(), c.rect_phys, u, c.kind, c.output_scale));
        }

        let any_opening = st
            .live
            .values()
            .any(|l| l.opened_at.elapsed() < l.kind.open_duration());
        let active = any_opening || !st.closing.is_empty();
        POPUP_ANIM_ACTIVE.store(active, Ordering::Relaxed);
    });

    let mut out = Vec::with_capacity(closing_snapshot.len());
    for (tex, rect_phys, u, kind, output_scale) in closing_snapshot {
        let (scale_factor, dy_phys, alpha, blur_norm) = match kind {
            SurfaceAnimKind::PanelPopup { anchor_top } => {
                let d = 1.0 - exp_decay(u, 4.5);
                let s = (1.0 - 0.04 * d) as f64;
                let dy = (if anchor_top { -6.0 } else { 6.0 }) * (d as f64) * output_scale;
                let a = (1.0 - smoothstep(0.0, 1.0, u)).clamp(0.0, 1.0);
                (s, dy, a, 0.0f32)
            }
            SurfaceAnimKind::CenteredOverlay(OverlayKind::AppLibrary) => {
                let d = 1.0 - exp_decay(u, 3.2);
                let s = (1.0 + 0.065 * d) as f64;
                let a = (1.0 - smoothstep(0.05, 1.0, u)).clamp(0.0, 1.0);
                let b = smoothstep(0.0, 0.55, u) * 0.72;
                (s, 0.0, a, b)
            }
            SurfaceAnimKind::CenteredOverlay(OverlayKind::Launcher) => {
                let d = 1.0 - exp_decay(u, 3.2);
                let s = (1.0 + 0.065 * d) as f64;
                let a = (1.0 - smoothstep(0.05, 1.0, u)).clamp(0.0, 1.0);
                let b = smoothstep(0.0, 0.55, u) * 0.65;
                (s, 0.0, a, b)
            }
        };

        let pixel_count = (rect_phys.size.w as i64) * (rect_phys.size.h as i64);
        let tex_final = if blur_norm > 0.01 && pixel_count <= 2_400_000 {
            let gles: &mut GlesRenderer = renderer.glow_renderer_mut().borrow_mut();
            blur_open::blur_gles_texture(gles, tex, rect_phys.size, blur_norm, output_scale)
        } else {
            tex
        };

        out.push(make_scaled_elem(
            renderer,
            tex_final,
            rect_phys,
            scale_factor,
            dy_phys,
            alpha,
            kind,
        ));
    }

    out
}

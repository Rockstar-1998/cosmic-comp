use std::{
    borrow::{Borrow, BorrowMut},
    collections::HashMap,
    sync::{Arc, LazyLock, Mutex},
    time::{Duration, Instant},
};

use smithay::{
    backend::{
        allocator::Fourcc,
        renderer::{
            Bind, Color32F, Frame, Offscreen, Renderer, Texture,
            element::{
                Kind, RenderElement,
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
    utils::{IsAlive, Physical, Point, Rectangle, Scale, Size, Transform},
};

use crate::{backend::render::element::AsGlowRenderer, shell::{CosmicMapped, CosmicMappedRenderElement, CosmicSurface}};

pub static WINDOW_BLUR_DOWN_SHADER: &str = include_str!("../shaders/window_blur_down.frag");
pub static WINDOW_BLUR_UP_SHADER: &str = include_str!("../shaders/window_blur_up.frag");

#[derive(Debug, Clone, Copy)]
pub struct OpenAnimConfig {
    pub duration: Duration,
    pub max_blur_offset: f32,
    pub opacity_lead: f32,
    pub blur_hold: f32,
    pub blur_snap: f32,
    pub start_scale: f64,
    pub scale_end: f32,
    pub passes: usize,
}

pub static OPEN_ANIM_CONFIG: LazyLock<OpenAnimConfig> = LazyLock::new(|| {
    let duration_ms = std::env::var("COSMIC_OPEN_ANIM_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(680)
        .clamp(60, 2500);
    let max_blur_offset = std::env::var("COSMIC_OPEN_ANIM_BLUR")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(8.5)
        .clamp(0.0, 18.0);
    let opacity_lead = std::env::var("COSMIC_OPEN_ANIM_OP_LEAD")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.72)
        .clamp(0.20, 1.0);
    let blur_hold = std::env::var("COSMIC_OPEN_ANIM_HOLD")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.06)
        .clamp(0.0, 0.55);
    let blur_snap = std::env::var("COSMIC_OPEN_ANIM_SNAP")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(4.2)
        .clamp(1.0, 12.0);
    let start_scale = std::env::var("COSMIC_OPEN_ANIM_SCALE")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(0.02)
        .clamp(0.01, 1.0);
    let scale_end = std::env::var("COSMIC_OPEN_ANIM_SCALE_END")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.78)
        .clamp(0.40, 1.0);
    let passes = std::env::var("COSMIC_OPEN_ANIM_PASSES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(3)
        .clamp(1, 4);

    OpenAnimConfig {
        duration: Duration::from_millis(duration_ms),
        max_blur_offset,
        opacity_lead,
        blur_hold,
        blur_snap,
        start_scale,
        scale_end,
        passes,
    }
});

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn exp_decay(t: f32, k: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    let e_end = (-k).exp();
    (((-k * t).exp() - e_end) / (1.0 - e_end)).clamp(0.0, 1.0)
}

pub fn eval_open_alpha(u: f32) -> f32 {
    let cfg = *OPEN_ANIM_CONFIG;
    let t = (u / cfg.opacity_lead.max(1e-4)).clamp(0.0, 1.0);
    1.0 - exp_decay(t, 5.5)
}

pub fn eval_open_blur_norm(u: f32) -> f32 {
    let cfg = *OPEN_ANIM_CONFIG;
    let t = ((u - cfg.blur_hold) / (1.0 - cfg.blur_hold).max(1e-4)).clamp(0.0, 1.0);
    exp_decay(t, cfg.blur_snap)
}

pub fn eval_open_scale(u: f32) -> f64 {
    let cfg = *OPEN_ANIM_CONFIG;
    let t = (u / cfg.scale_end.max(1e-4)).clamp(0.0, 1.0);
    let ease = (1.0 - exp_decay(t, 6.5)) as f64;
    cfg.start_scale + (1.0 - cfg.start_scale) * ease
}

pub fn eval_focus_indicator_alpha(u: f32) -> f32 {
    smoothstep(0.78, 1.0, u)
}

#[derive(Debug, Clone)]
pub struct WindowBlurShaders {
    down: GlesTexProgram,
    up: GlesTexProgram,
}

impl WindowBlurShaders {
    pub fn compile(renderer: &mut GlesRenderer) -> Result<WindowBlurShaders, GlesError> {
        let down = renderer.compile_custom_texture_shader(
            WINDOW_BLUR_DOWN_SHADER,
            &[
                UniformName::new("half_pixel", UniformType::_2f),
                UniformName::new("offset", UniformType::_1f),
            ],
        )?;
        let up = renderer.compile_custom_texture_shader(
            WINDOW_BLUR_UP_SHADER,
            &[
                UniformName::new("half_pixel", UniformType::_2f),
                UniformName::new("offset", UniformType::_1f),
            ],
        )?;
        Ok(WindowBlurShaders { down, up })
    }

    pub fn get<R: AsGlowRenderer>(renderer: &R) -> Option<Self> {
        Borrow::<GlesRenderer>::borrow(renderer.glow_renderer())
            .egl_context()
            .user_data()
            .get::<WindowBlurShaders>()
            .cloned()
    }
}

fn clear_rects(
    target: Size<i32, Physical>,
    full: Size<i32, Physical>,
    offset: f64,
) -> [Rectangle<i32, Physical>; 4] {
    let margin = offset.ceil() as i32 + 2;
    let (w, h) = (
        (target.w + margin).min(full.w),
        (target.h + margin).min(full.h),
    );
    let (mw, mh) = (margin.min(full.w), margin.min(full.h));
    [
        Rectangle::from_size((w, h).into()),
        Rectangle::new((full.w - mw, 0).into(), (mw, h).into()),
        Rectangle::new((0, full.h - mh).into(), (w, mh).into()),
        Rectangle::new((full.w - mw, full.h - mh).into(), (mw, mh).into()),
    ]
}

fn run_alpha_dual_kawase(
    renderer: &mut GlesRenderer,
    shaders: &WindowBlurShaders,
    src_initial: &GlesTexture,
    ping: &mut GlesTexture,
    pong: &mut GlesTexture,
    offset: f64,
    passes: usize,
) -> Result<bool, GlesError> {
    let tex_size = src_initial.size();
    let full_phys = tex_size.to_logical(1, Transform::Normal).to_physical(1);
    let mut textures = [ping, pong];
    let mut swapped = false;
    let mut actual_passes = 0usize;

    for i in 0..passes {
        let adjusted_tex_size = tex_size.downscale(1 << i);
        let target_tex_size = tex_size
            .downscale(1 << (i + 1))
            .to_logical(1, Transform::Normal)
            .to_physical(1);
        if target_tex_size.w <= 0 || target_tex_size.h <= 0 {
            break;
        }
        let half_pixel = [
            0.5 / (adjusted_tex_size.w as f32),
            0.5 / (adjusted_tex_size.h as f32),
        ];

        let (src_tex, target_tex): (&GlesTexture, &mut GlesTexture) = if i == 0 {
            (src_initial, textures[1])
        } else {
            let [a, b] = &mut textures;
            (&**a, *b)
        };

        let mut fb = renderer.bind(target_tex)?;
        let mut frame = renderer.render(&mut fb, full_phys, Transform::Normal)?;
        frame.clear(
            Color32F::TRANSPARENT,
            &clear_rects(target_tex_size, full_phys, offset),
        )?;
        frame.with_context(|gl| unsafe {
            gl.TexParameteri(
                ffi::TEXTURE_2D,
                ffi::TEXTURE_WRAP_S,
                ffi::CLAMP_TO_EDGE as i32,
            );
            gl.TexParameteri(
                ffi::TEXTURE_2D,
                ffi::TEXTURE_WRAP_T,
                ffi::CLAMP_TO_EDGE as i32,
            );
        })?;
        frame.render_texture_from_to(
            src_tex,
            Rectangle::from_size(adjusted_tex_size.to_f64()),
            Rectangle::from_size(target_tex_size),
            &[Rectangle::from_size(target_tex_size)],
            &[Rectangle::from_size(target_tex_size)],
            Transform::Normal,
            1.0,
            Some(&shaders.down),
            &[
                Uniform::new("half_pixel", half_pixel),
                Uniform::new("offset", (offset / (1 << i) as f64) as f32),
            ],
        )?;
        frame.with_context(|gl| unsafe {
            gl.TexParameteri(ffi::TEXTURE_2D, ffi::TEXTURE_WRAP_S, ffi::REPEAT as i32);
            gl.TexParameteri(ffi::TEXTURE_2D, ffi::TEXTURE_WRAP_T, ffi::REPEAT as i32);
        })?;
        let _ = frame.finish()?;
        std::mem::drop(fb);

        textures.swap(0, 1);
        swapped = !swapped;
        actual_passes += 1;
    }

    for i in 0..actual_passes {
        let adjusted_tex_size = tex_size.downscale(1 << (actual_passes - i));
        let target_tex_size = tex_size
            .downscale(1 << (actual_passes - i - 1))
            .to_logical(1, Transform::Normal)
            .to_physical(1);
        if adjusted_tex_size.w <= 0 || adjusted_tex_size.h <= 0 {
            continue;
        }
        let half_pixel = [
            0.5 / (adjusted_tex_size.w as f32),
            0.5 / (adjusted_tex_size.h as f32),
        ];

        let [src_tex, target_tex] = &mut textures;
        let mut fb = renderer.bind(*target_tex)?;
        let mut frame = renderer.render(&mut fb, full_phys, Transform::Normal)?;
        frame.clear(
            Color32F::TRANSPARENT,
            &clear_rects(target_tex_size, full_phys, offset),
        )?;
        frame.with_context(|gl| unsafe {
            gl.TexParameteri(
                ffi::TEXTURE_2D,
                ffi::TEXTURE_WRAP_S,
                ffi::CLAMP_TO_EDGE as i32,
            );
            gl.TexParameteri(
                ffi::TEXTURE_2D,
                ffi::TEXTURE_WRAP_T,
                ffi::CLAMP_TO_EDGE as i32,
            );
        })?;
        frame.render_texture_from_to(
            &**src_tex,
            Rectangle::from_size(adjusted_tex_size.to_f64()),
            Rectangle::from_size(target_tex_size),
            &[Rectangle::from_size(target_tex_size)],
            &[Rectangle::from_size(target_tex_size)],
            Transform::Normal,
            1.0,
            Some(&shaders.up),
            &[
                Uniform::new("half_pixel", half_pixel),
                Uniform::new(
                    "offset",
                    (offset / (1 << (actual_passes - i - 1)) as f64) as f32,
                ),
            ],
        )?;
        frame.with_context(|gl| unsafe {
            gl.TexParameteri(ffi::TEXTURE_2D, ffi::TEXTURE_WRAP_S, ffi::REPEAT as i32);
            gl.TexParameteri(ffi::TEXTURE_2D, ffi::TEXTURE_WRAP_T, ffi::REPEAT as i32);
        })?;
        let _ = frame.finish()?;
        std::mem::drop(fb);

        textures.swap(0, 1);
        swapped = !swapped;
    }

    Ok(!swapped)
}

pub fn render_blurred_window<R>(
    renderer: &mut R,
    elements: &[CosmicMappedRenderElement<R>],
    win_phys_geo: Rectangle<i32, Physical>,
    pad: i32,
    output_scale: f64,
    blur_norm: f32,
    alpha: f32,
    scale: f64,
) -> Option<RescaleRenderElement<TextureRenderElement<GlesTexture>>>
where
    R: AsGlowRenderer,
    R::TextureId: Send + Clone + 'static,
    CosmicMappedRenderElement<R>: RenderElement<R>,
{
    let t0 = std::time::Instant::now();
    let cfg = *OPEN_ANIM_CONFIG;
    if (blur_norm <= 0.002 && (1.0 - scale).abs() <= 0.002)
        || win_phys_geo.size.w <= 0
        || win_phys_geo.size.h <= 0
        || elements.is_empty()
    {
        return None;
    }

    let shaders = WindowBlurShaders::get(renderer)?;
    let offset = (blur_norm * cfg.max_blur_offset) as f64 * output_scale.max(1.0);
    let blur_mix = smoothstep(0.0, 0.26, blur_norm);

    let tex_size_phys: Size<i32, Physical> =
        Size::from((win_phys_geo.size.w + pad * 2, win_phys_geo.size.h + pad * 2));
    let tex_size_buf = tex_size_phys.to_logical(1).to_buffer(1, Transform::Normal);
    let full_rect = Rectangle::from_size(tex_size_phys);

    let mut tex_sharp = Offscreen::<GlesTexture>::create_buffer(renderer, Fourcc::Abgr8888, tex_size_buf)
        .ok()?;

    {
        let mut fb = renderer.bind(&mut tex_sharp).ok()?;
        let mut frame = renderer.render(&mut fb, tex_size_phys, Transform::Normal).ok()?;
        frame.clear(Color32F::TRANSPARENT, &[full_rect]).ok()?;
        draw_render_elements(&mut frame, output_scale, elements, &[full_rect]).ok()?;
        let _ = frame.finish().ok()?;
        std::mem::drop(fb);
    }

    let gles: &mut GlesRenderer = renderer.glow_renderer_mut().borrow_mut();
    let final_tex = if blur_mix <= 0.002 {
        tex_sharp
    } else {
        let mut ping = gles.create_buffer(Fourcc::Abgr8888, tex_size_buf).ok()?;
        let mut pong = gles.create_buffer(Fourcc::Abgr8888, tex_size_buf).ok()?;
        let result_in_ping = run_alpha_dual_kawase(
            gles,
            &shaders,
            &tex_sharp,
            &mut ping,
            &mut pong,
            offset.max(0.25),
            cfg.passes,
        )
        .ok()?;
        let blurred_tex = if result_in_ping { ping } else { pong };

        if blur_mix >= 0.998 {
            blurred_tex
        } else {
            let mut fb = gles.bind(&mut tex_sharp).ok()?;
            let mut frame = gles.render(&mut fb, tex_size_phys, Transform::Normal).ok()?;
            frame
                .render_texture_from_to(
                    &blurred_tex,
                    Rectangle::from_size(tex_size_buf.to_f64()),
                    full_rect,
                    &[full_rect],
                    &[],
                    Transform::Normal,
                    blur_mix,
                    None,
                    &[],
                )
                .ok()?;
            let _ = frame.finish().ok()?;
            std::mem::drop(fb);
            tex_sharp
        }
    };

    let tex_buf = TextureRenderBuffer::from_texture(
        renderer.glow_renderer(),
        final_tex,
        1,
        Transform::Normal,
        None,
    );

    let loc = Point::<f64, Physical>::from((
        (win_phys_geo.loc.x - pad) as f64,
        (win_phys_geo.loc.y - pad) as f64,
    ));
    let tex_elem = TextureRenderElement::from_texture_render_buffer(
        loc,
        &tex_buf,
        Some(alpha.clamp(0.0, 1.0)),
        None,
        None,
        Kind::Unspecified,
    );

    let center_phys = Point::<i32, Physical>::from((
        win_phys_geo.loc.x + win_phys_geo.size.w / 2,
        win_phys_geo.loc.y + win_phys_geo.size.h / 2,
    ));

    if std::env::var_os("COSMIC_OPEN_ANIM_DEBUG").is_some() {
        tracing::warn!(
            elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0,
            blur_norm,
            blur_mix,
            alpha,
            "blur_open frame"
        );
    }

    Some(RescaleRenderElement::from_element(
        tex_elem,
        center_phys,
        Scale::from(scale),
    ))
}

/// Apply dual-kawase blur to an existing offscreen GlesTexture (used for Dock-launch -> Open handoff)
pub fn blur_gles_texture(
    gles: &mut GlesRenderer,
    tex_sharp: GlesTexture,
    tex_size_phys: Size<i32, Physical>,
    blur_norm: f32,
    output_scale: f64,
) -> GlesTexture {
    let cfg = *OPEN_ANIM_CONFIG;
    let blur_mix = smoothstep(0.0, 0.26, blur_norm);
    if blur_mix <= 0.002 || tex_size_phys.w <= 0 || tex_size_phys.h <= 0 {
        return tex_sharp;
    }
    let Some(shaders) = gles
        .egl_context()
        .user_data()
        .get::<WindowBlurShaders>()
        .cloned()
    else {
        return tex_sharp;
    };
    let offset = (blur_norm * cfg.max_blur_offset) as f64 * output_scale.max(1.0);
    let tex_size_buf = tex_size_phys.to_logical(1).to_buffer(1, Transform::Normal);
    let full_rect = Rectangle::from_size(tex_size_phys);

    let (Ok(mut ping), Ok(mut pong)) = (
        gles.create_buffer(Fourcc::Abgr8888, tex_size_buf),
        gles.create_buffer(Fourcc::Abgr8888, tex_size_buf),
    ) else {
        return tex_sharp;
    };
    let Ok(result_in_ping) = run_alpha_dual_kawase(
        gles,
        &shaders,
        &tex_sharp,
        &mut ping,
        &mut pong,
        offset.max(0.25),
        cfg.passes,
    ) else {
        return tex_sharp;
    };
    let (blurred_tex, mut scratch_tex) = if result_in_ping { (ping, pong) } else { (pong, ping) };

    if blur_mix >= 0.998 {
        blurred_tex
    } else {
        // Composite sharp + blurred into scratch_tex without mutating caller's tex_sharp
        let ok = if let Ok(mut fb) = gles.bind(&mut scratch_tex) {
            if let Ok(mut frame) = gles.render(&mut fb, tex_size_phys, Transform::Normal) {
                let _ = frame.clear(Color32F::TRANSPARENT, &[full_rect]);
                let _ = frame.render_texture_from_to(
                    &tex_sharp,
                    Rectangle::from_size(tex_size_buf.to_f64()),
                    full_rect,
                    &[full_rect],
                    &[],
                    Transform::Normal,
                    1.0,
                    None,
                    &[],
                );
                let _ = frame.render_texture_from_to(
                    &blurred_tex,
                    Rectangle::from_size(tex_size_buf.to_f64()),
                    full_rect,
                    &[full_rect],
                    &[],
                    Transform::Normal,
                    blur_mix,
                    None,
                    &[],
                );
                frame.finish().is_ok()
            } else {
                false
            }
        } else {
            false
        };
        if ok { scratch_tex } else { blurred_tex }
    }
}


// --- Reverse blur_open window close animation ---

struct SurfaceBufferGen(std::sync::atomic::AtomicU64);

pub fn note_surface_new_buffer(states: &smithay::wayland::compositor::SurfaceData) {
    use std::sync::atomic::{AtomicU64, Ordering};
    states
        .data_map
        .insert_if_missing_threadsafe(|| SurfaceBufferGen(AtomicU64::new(0)));
    if let Some(counter) = states.data_map.get::<SurfaceBufferGen>() {
        counter.0.fetch_add(1, Ordering::Relaxed);
    }
}

pub fn surface_buffer_gen(surface: &CosmicSurface) -> u64 {
    use smithay::wayland::seat::WaylandFocus;
    use std::sync::atomic::Ordering;
    surface
        .wl_surface()
        .map(|wl| {
            smithay::wayland::compositor::with_states(&wl, |states| {
                states
                    .data_map
                    .get::<SurfaceBufferGen>()
                    .map(|c| c.0.load(Ordering::Relaxed))
                    .unwrap_or(0)
            })
        })
        .unwrap_or(0)
}

struct CachedWindowSnapshot {
    surface: CosmicSurface,
    tex_sharp: GlesTexture,
    win_phys_geo: Rectangle<i32, Physical>,
    pad: i32,
    output_scale: f64,
    commit_gen: u64,
    captured_at: Instant,
}

struct ClosingWindowAnim {
    tex_sharp: GlesTexture,
    win_phys_geo: Rectangle<i32, Physical>,
    pad: i32,
    output_scale: f64,
    started_at: Instant,
}

struct CloseAnimState {
    snapshots: HashMap<usize, CachedWindowSnapshot>,
    closing: Vec<ClosingWindowAnim>,
}

static CLOSE_ANIM_STATE: LazyLock<Mutex<CloseAnimState>> = LazyLock::new(|| {
    Mutex::new(CloseAnimState {
        snapshots: HashMap::new(),
        closing: Vec::new(),
    })
});

#[inline]
pub fn window_anim_id(mapped: &CosmicMapped) -> usize {
    Arc::as_ptr(&mapped.has_played_open_anim) as usize
}

pub fn should_capture_window_snapshot(
    id: usize,
    commit_gen: u64,
    win_phys_geo: Rectangle<i32, Physical>,
) -> bool {
    if win_phys_geo.size.w <= 0 || win_phys_geo.size.h <= 0 {
        return false;
    }
    let Ok(guard) = CLOSE_ANIM_STATE.lock() else {
        return false;
    };
    match guard.snapshots.get(&id) {
        None => true,
        Some(snap) => {
            snap.win_phys_geo != win_phys_geo
                || (commit_gen != 0
                    && commit_gen != snap.commit_gen
                    && snap.captured_at.elapsed() >= Duration::from_millis(250))
        }
    }
}

pub fn capture_window_snapshot<R>(
    renderer: &mut R,
    id: usize,
    surface: CosmicSurface,
    elements: &[CosmicMappedRenderElement<R>],
    win_phys_geo: Rectangle<i32, Physical>,
    pad: i32,
    output_scale: f64,
) where
    R: AsGlowRenderer,
    R::TextureId: Send + Clone + 'static,
    CosmicMappedRenderElement<R>: RenderElement<R>,
{
    if win_phys_geo.size.w <= 0 || win_phys_geo.size.h <= 0 || elements.is_empty() {
        return;
    }
    let tex_size_phys: Size<i32, Physical> =
        Size::from((win_phys_geo.size.w + pad * 2, win_phys_geo.size.h + pad * 2));
    if (tex_size_phys.w as i64) * (tex_size_phys.h as i64) > 8_000_000 {
        return;
    }
    let tex_size_buf = tex_size_phys.to_logical(1).to_buffer(1, Transform::Normal);
    let full_rect = Rectangle::from_size(tex_size_phys);

    let Ok(mut tex_sharp) =
        Offscreen::<GlesTexture>::create_buffer(renderer, Fourcc::Abgr8888, tex_size_buf)
    else {
        return;
    };
    {
        let Ok(mut fb) = renderer.bind(&mut tex_sharp) else {
            return;
        };
        let Ok(mut frame) = renderer.render(&mut fb, tex_size_phys, Transform::Normal) else {
            return;
        };
        if frame.clear(Color32F::TRANSPARENT, &[full_rect]).is_err() {
            return;
        }
        if draw_render_elements(&mut frame, output_scale, elements, &[full_rect]).is_err() {
            return;
        }
        let _ = frame.finish();
        std::mem::drop(fb);
    }

    let commit_gen = surface_buffer_gen(&surface);
    if let Ok(mut guard) = CLOSE_ANIM_STATE.lock() {
        guard.snapshots.insert(
            id,
            CachedWindowSnapshot {
                surface,
                tex_sharp,
                win_phys_geo,
                pad,
                output_scale,
                commit_gen,
                captured_at: Instant::now(),
            },
        );
    }
}

pub fn has_active_close_anim() -> bool {
    let Ok(guard) = CLOSE_ANIM_STATE.lock() else {
        return false;
    };
    !guard.closing.is_empty() || guard.snapshots.values().any(|s| !s.surface.alive())
}

pub fn render_closing_windows<R>(
    renderer: &mut R,
) -> Vec<RescaleRenderElement<TextureRenderElement<GlesTexture>>>
where
    R: AsGlowRenderer,
    R::TextureId: Send + Clone + 'static,
{
    let cfg = *OPEN_ANIM_CONFIG;
    let close_dur_secs = (cfg.duration.as_secs_f32() * 0.62).clamp(0.28, 0.48);

    let Ok(mut guard) = CLOSE_ANIM_STATE.lock() else {
        return Vec::new();
    };

    // Promote destroyed windows only (dragged/minimized windows remain surface.alive() == true)
    let dead_ids: Vec<usize> = guard
        .snapshots
        .iter()
        .filter(|(_, snap)| !snap.surface.alive())
        .map(|(id, _)| *id)
        .collect();
    for id in dead_ids {
        if let Some(snap) = guard.snapshots.remove(&id) {
            guard.closing.push(ClosingWindowAnim {
                tex_sharp: snap.tex_sharp,
                win_phys_geo: snap.win_phys_geo,
                pad: snap.pad,
                output_scale: snap.output_scale,
                started_at: Instant::now(),
            });
        }
    }

    guard
        .closing
        .retain(|c| c.started_at.elapsed().as_secs_f32() < close_dur_secs);

    let mut out = Vec::with_capacity(guard.closing.len());
    let gles: &mut GlesRenderer = renderer.glow_renderer_mut().borrow_mut();

    for c in &guard.closing {
        let u = (c.started_at.elapsed().as_secs_f32() / close_dur_secs).clamp(0.0, 1.0);
        // Exact reverse of blur_open: crisp 1.0 -> increasingly blurred, shrinking inward & fading out
        let blur_norm = (1.0 - exp_decay(u, cfg.blur_snap)).clamp(0.0, 1.0);
        let alpha = exp_decay(u, 3.8).clamp(0.0, 1.0);
        let scale_ease = (1.0 - exp_decay(u, 4.5)) as f64;
        let scale = (1.0 - (1.0 - cfg.start_scale) * scale_ease).clamp(0.01, 1.0);

        let tex_size_phys: Size<i32, Physical> = Size::from((
            c.win_phys_geo.size.w + c.pad * 2,
            c.win_phys_geo.size.h + c.pad * 2,
        ));
        let final_tex = blur_gles_texture(
            gles,
            c.tex_sharp.clone(),
            tex_size_phys,
            blur_norm,
            c.output_scale,
        );
        let tex_buf = TextureRenderBuffer::from_texture(gles, final_tex, 1, Transform::Normal, None);
        let loc = Point::<f64, Physical>::from((
            (c.win_phys_geo.loc.x - c.pad) as f64,
            (c.win_phys_geo.loc.y - c.pad) as f64,
        ));
        let tex_elem = TextureRenderElement::from_texture_render_buffer(
            loc,
            &tex_buf,
            Some(alpha),
            None,
            None,
            Kind::Unspecified,
        );
        let center_phys = Point::<i32, Physical>::from((
            c.win_phys_geo.loc.x + c.win_phys_geo.size.w / 2,
            c.win_phys_geo.loc.y + c.win_phys_geo.size.h / 2,
        ));
        out.push(RescaleRenderElement::from_element(
            tex_elem,
            center_phys,
            Scale::from(scale),
        ));
    }

    out
}

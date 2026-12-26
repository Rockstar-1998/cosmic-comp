precision mediump float;
uniform sampler2D tex;
uniform float alpha;
varying vec2 v_coords;

uniform vec2 dock_size;
uniform vec2 out_size;
uniform vec4 icon_rect;
uniform float squish_scale;
uniform float reveal_x;
uniform float reveal_alpha;
uniform float corner_radius;

void main() {
    vec2 out_px = v_coords * out_size;
    float r = clamp(corner_radius, 0.0, out_size.y * 0.5);
    bool resizing = abs(out_size.x - dock_size.x) > 0.5;

    // Sample pure Dock pill background color from top-center margin (never touches icons or dots)
    vec4 pill_bg = texture2D(tex, vec2(0.5, clamp(3.5 / max(dock_size.y, 1.0), 0.0, 1.0)));

    vec4 final_col;
    if (resizing && out_px.x >= dock_size.x) {
        // Shrinking Dock: extra width beyond new src texture is pure Dock pill background
        final_col = pill_bg;
    } else {
        // Always sample existing icons 1:1 with zero horizontal stretching or cap-copy overlap
        vec2 px = vec2(clamp(out_px.x, 0.0, max(dock_size.x - 1.0, 0.0)), out_px.y);
        vec2 ic = icon_rect.xy + icon_rect.zw * 0.5;
        vec2 ih = icon_rect.zw * 0.5;
        vec2 rel = (px - ic) / max(ih, vec2(1.0));

        if (abs(rel.x) <= 1.0 && abs(rel.y) <= 1.0) {
            vec2 bg_uv = clamp(vec2(px.x, icon_rect.y + 1.5) / dock_size, 0.0, 1.0);
            vec4 bg = texture2D(tex, bg_uv);

            if (squish_scale <= 0.015) {
                final_col = bg;
            } else {
                vec2 src_rel = rel / squish_scale;
                float edge_x = 1.0 - smoothstep(0.90, 1.0, abs(src_rel.x));
                float edge_y = 1.0 - smoothstep(0.90, 1.0, abs(src_rel.y));
                float in_icon = edge_x * edge_y * smoothstep(0.015, 0.14, squish_scale);

                vec2 src_px = ic + clamp(src_rel, -1.0, 1.0) * ih;
                vec4 icon_col = texture2D(tex, clamp(src_px / dock_size, 0.0, 1.0));
                final_col = mix(bg, icon_col, in_icon);
            }
        } else {
            final_col = texture2D(tex, clamp(px / dock_size, 0.0, 1.0));
        }

        // Shrinking Dock: heal the transparent outer corners of src_tex right cap using premul SRC_OVER
        if (resizing && out_size.x > dock_size.x && out_px.x > dock_size.x - r - 2.0) {
            final_col = final_col + pill_bg * (1.0 - final_col.a);
        }
    }

    // Expanding Dock: smoothly fade in newly revealed right-slot icon without touching adjacent icons
    if (reveal_alpha < 0.999 && out_px.x > reveal_x) {
        float fade_t = smoothstep(reveal_x, reveal_x + 12.0, out_px.x);
        float eff_alpha = mix(1.0, clamp(reveal_alpha, 0.0, 1.0), fade_t);
        final_col = mix(pill_bg, final_col, eff_alpha);
    }

    // Apply crisp anti-aliased rounded-rectangle right-edge SDF mask matching Dock corner_radius
    float cap_mask = 1.0;
    if (resizing && out_px.x >= out_size.x - r - 1.5) {
        vec2 half_sz = out_size * 0.5;
        vec2 q = abs(out_px - half_sz) - (half_sz - vec2(r));
        float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
        cap_mask = 1.0 - smoothstep(-0.75, 0.75, d);
    }

    gl_FragColor = final_col * (alpha * cap_mask);
}

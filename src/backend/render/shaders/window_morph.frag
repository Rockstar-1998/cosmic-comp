precision mediump float;
uniform sampler2D tex;
uniform float alpha;
varying vec2 v_coords;

uniform vec2 tex_size;
uniform vec2 travel_dir;
uniform float taper_amount;
uniform float corner_radius;

float sd_rounded_box(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + vec2(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}

void main() {
    vec2 centered = (v_coords - 0.5) * 2.0;

    // Strictly vertical symmetric convex taper toward the Dock (no diagonal shear, no S-wave)
    float t_lead = (travel_dir.y >= 0.0) ? clamp(v_coords.y, 0.0, 1.0) : clamp(1.0 - v_coords.y, 0.0, 1.0);
    float width_scale = 1.0 - taper_amount * (t_lead * t_lead);

    vec2 warped_centered = vec2(centered.x / max(width_scale, 0.45), centered.y);
    vec2 sample_uv = warped_centered * 0.5 + 0.5;

    vec2 half_size = tex_size * 0.5;
    vec2 p_phys = warped_centered * half_size;
    float r = clamp(corner_radius, 0.0, min(half_size.x, half_size.y));
    float dist = sd_rounded_box(p_phys, half_size, r);

    float mask = 1.0 - smoothstep(-0.75, 0.75, dist);
    if (mask <= 0.001) {
        gl_FragColor = vec4(0.0);
        return;
    }

    vec4 col = texture2D(tex, clamp(sample_uv, 0.0, 1.0));
    gl_FragColor = col * (mask * alpha);
}

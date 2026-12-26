precision mediump float;
uniform sampler2D tex;
uniform float alpha;
varying vec2 v_coords;

uniform vec2 half_pixel;
uniform float offset;

void main() {
    vec4 sum = texture2D(tex, v_coords) * 4.0;
    sum += texture2D(tex, v_coords - half_pixel.xy * offset);
    sum += texture2D(tex, v_coords + half_pixel.xy * offset);
    sum += texture2D(tex, v_coords + vec2(half_pixel.x, -half_pixel.y) * offset);
    sum += texture2D(tex, v_coords - vec2(half_pixel.x, -half_pixel.y) * offset);

    gl_FragColor = (sum / 8.0) * alpha;
}

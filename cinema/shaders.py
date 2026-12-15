"""GLSL 330 shaders: lit + shadowed scene, shadow depth, sky, particles, post."""

SCENE_VS = """
#version 330
uniform mat4 u_model;
uniform mat4 u_vp;
uniform mat4 u_light_vp;
in vec3 in_pos;
in vec3 in_nrm;
in vec3 in_col;
out vec3 v_world;
out vec3 v_nrm;
out vec3 v_col;
out vec4 v_light;
out vec3 v_local;
void main() {
    vec4 w = u_model * vec4(in_pos, 1.0);
    v_world = w.xyz;
    v_local = in_pos;
    v_nrm = normalize(mat3(transpose(inverse(u_model))) * in_nrm);
    v_col = in_col;
    v_light = u_light_vp * w;
    gl_Position = u_vp * w;
}
"""

SCENE_FS = """
#version 330
uniform vec3 u_color;
uniform vec3 u_emissive;
uniform float u_alpha;
uniform float u_spec;
uniform float u_shine;
uniform int u_material;      // 0 plain, 1 ground, 2 field, 3 ice, 4 mural wall, 5 bark,
                             // 6 leaves, 7 checker finish, 8 concrete/hazard, 9 scorch
uniform vec3 u_cam;
uniform vec3 u_sun_dir;      // direction TO the sun
uniform vec3 u_sun_col;
uniform vec3 u_sky_top;
uniform vec3 u_sky_bot;
uniform vec3 u_fog_col;
uniform float u_fog;
uniform float u_time;
uniform sampler2D u_shadow;
uniform vec4 u_point_light;  // xyz pos, w intensity (red light glow / explosions)
uniform vec3 u_point_col;
in vec3 v_world;
in vec3 v_nrm;
in vec3 v_col;
in vec4 v_light;
in vec3 v_local;
out vec4 f_color;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), u.x),
               mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), u.x), u.y);
}
float fbm(vec2 p) {
    float s = 0.0, a = 0.5;
    for (int k = 0; k < 5; k++) { s += a * noise(p); p *= 2.03; a *= 0.5; }
    return s;
}

float shadow_at(vec4 lp, float bias) {
    vec3 p = lp.xyz / lp.w * 0.5 + 0.5;
    if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0 || p.z > 1.0) return 1.0;
    vec2 texel = 1.0 / vec2(textureSize(u_shadow, 0));
    float lit = 0.0;
    for (int i = -2; i <= 2; i++)
        for (int j = -2; j <= 2; j++) {
            float d = texture(u_shadow, p.xy + vec2(i, j) * texel).r;
            lit += (p.z - bias <= d) ? 1.0 : 0.0;
        }
    return lit / 25.0;
}

void main() {
    vec3 n = normalize(v_nrm);
    vec3 base = u_color * v_col;
    float spec_k = u_spec;
    float shine = u_shine;
    vec2 wp = v_world.xy;

    if (u_material == 1) {               // packed dirt / sand around the arena
        float g = fbm(wp * 0.35) * 0.6 + fbm(wp * 3.0) * 0.4;
        base = mix(vec3(0.46, 0.36, 0.25), vec3(0.62, 0.50, 0.35), g);
        base *= 0.92 + 0.08 * noise(wp * 20.0);
    } else if (u_material == 2) {        // the playing field
        float g = fbm(wp * 0.5) * 0.5 + fbm(wp * 6.0) * 0.5;
        base = mix(vec3(0.76, 0.64, 0.46), vec3(0.85, 0.74, 0.56), g);
        float lane = abs(fract((wp.x + 8.0) / 1.6) - 0.5);
        base *= 1.0 - 0.025 * smoothstep(0.47, 0.5, lane);
        float tick = abs(fract(wp.y / 2.5) - 0.5);
        base *= 1.0 - 0.03 * smoothstep(0.485, 0.5, tick);
    } else if (u_material == 3) {        // ice
        float c = fbm(wp * 1.3);
        float crack = smoothstep(0.02, 0.0, abs(fbm(wp * 2.2 + 3.1) - 0.5)) * 0.6;
        base = mix(vec3(0.38, 0.66, 0.90), vec3(0.70, 0.88, 1.0), c) + crack * 0.35;
        spec_k = 1.4; shine = 120.0;
    } else if (u_material == 4) {        // painted mural wall: sky + clouds
        float h = clamp(v_world.z / 7.0, 0.0, 1.0);
        vec3 sky = mix(vec3(0.42, 0.68, 0.92), vec3(0.62, 0.82, 0.98), h);
        float cl = smoothstep(0.55, 0.75, fbm(vec2(v_world.y * 0.18, v_world.z * 0.35) + 7.0));
        base = mix(sky, vec3(0.97, 0.97, 1.0), cl);
        base *= 0.94 + 0.06 * noise(v_world.yz * 9.0);
        if (v_world.z < 0.35) base = vec3(0.35, 0.33, 0.32);
    } else if (u_material == 5) {        // bark
        base = mix(vec3(0.30, 0.20, 0.12), vec3(0.42, 0.29, 0.17),
                   noise(vec2(atan(v_local.y, v_local.x) * 6.0, v_local.z * 9.0)));
    } else if (u_material == 6) {        // foliage
        float g = fbm(v_world.xz * 1.6 + v_world.yy * 0.7);
        base = mix(vec3(0.16, 0.36, 0.13), vec3(0.36, 0.58, 0.20), g) * v_col;
    } else if (u_material == 7) {        // checkered finish strip
        float c = mod(floor(wp.x * 2.0) + floor((wp.y - 30.0) * 2.0 + 0.001), 2.0);
        base = mix(vec3(0.05), vec3(0.95), c);
    } else if (u_material == 8) {        // concrete with hazard stripes on the ends
        float g = fbm(v_world.xz * 2.0 + v_world.yy);
        base = mix(vec3(0.52, 0.52, 0.54), vec3(0.66, 0.66, 0.68), g);
        float edge = abs(v_world.x);
        if (edge < 2.3) {
            float s = step(0.5, fract((v_world.x + v_world.z) * 1.6));
            base = mix(vec3(0.95, 0.75, 0.05), vec3(0.08), s);
        }
    } else if (u_material == 9) {        // scorch mark decal (alpha blended)
        float r = length(v_local.xy) * 2.0;
        float a = smoothstep(1.0, 0.2, r) * (0.6 + 0.4 * fbm(v_local.xy * 6.0));
        f_color = vec4(vec3(0.04, 0.03, 0.03), a * u_alpha);
        return;
    }

    vec3 L = normalize(u_sun_dir);
    vec3 V = normalize(u_cam - v_world);
    vec3 H = normalize(L + V);
    float ndl = max(dot(n, L), 0.0);
    float sh = shadow_at(v_light, 0.0006 + 0.0015 * (1.0 - ndl));
    float spec = pow(max(dot(n, H), 0.0), shine) * spec_k * ndl;
    vec3 amb = mix(u_sky_bot, u_sky_top, 0.5 + 0.5 * n.z) * 0.55;
    float rim = pow(1.0 - max(dot(n, V), 0.0), 3.0) * 0.25;
    vec3 col = base * (amb + u_sun_col * ndl * sh) + u_sun_col * spec * sh
               + rim * u_sky_top * base;

    // point light (doll eye glow during red, explosions)
    if (u_point_light.w > 0.0) {
        vec3 d = u_point_light.xyz - v_world;
        float dist = length(d);
        float pl = max(dot(n, d / dist), 0.0) * u_point_light.w / (1.0 + 0.08 * dist * dist);
        col += base * u_point_col * pl;
    }
    col += u_emissive;

    float fd = length(u_cam - v_world);
    float fog = 1.0 - exp(-u_fog * fd * fd * 0.0001);
    col = mix(col, u_fog_col, clamp(fog, 0.0, 1.0));
    f_color = vec4(col, u_alpha);
}
"""

DEPTH_VS = """
#version 330
uniform mat4 u_model;
uniform mat4 u_light_vp;
in vec3 in_pos;
void main() { gl_Position = u_light_vp * u_model * vec4(in_pos, 1.0); }
"""

DEPTH_FS = """
#version 330
void main() { }
"""

SKY_VS = """
#version 330
in vec2 in_xy;
out vec2 v_xy;
void main() { v_xy = in_xy; gl_Position = vec4(in_xy, 0.999, 1.0); }
"""

SKY_FS = """
#version 330
uniform mat4 u_inv_vp;
uniform vec3 u_sun_dir;
uniform vec3 u_sky_top;
uniform vec3 u_sky_bot;
uniform vec3 u_sun_col;
uniform float u_time;
in vec2 v_xy;
out vec4 f_color;
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), u.x),
               mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), u.x), u.y);
}
float fbm(vec2 p) { float s = 0.0, a = 0.5;
    for (int k = 0; k < 6; k++) { s += a * noise(p); p *= 2.1; a *= 0.5; } return s; }
void main() {
    vec4 a = u_inv_vp * vec4(v_xy, -1.0, 1.0);
    vec4 b = u_inv_vp * vec4(v_xy, 1.0, 1.0);
    vec3 dir = normalize(b.xyz / b.w - a.xyz / a.w);
    float h = clamp(dir.z, -0.2, 1.0);
    vec3 col = mix(u_sky_bot, u_sky_top, pow(max(h, 0.0), 0.6));
    float s = max(dot(dir, normalize(u_sun_dir)), 0.0);
    col += u_sun_col * (pow(s, 600.0) * 6.0 + pow(s, 12.0) * 0.25);
    if (dir.z > 0.0) {
        vec2 uv = dir.xy / (dir.z + 0.15) * 1.3 + vec2(u_time * 0.01, 0.0);
        float c = smoothstep(0.5, 0.85, fbm(uv));
        col = mix(col, vec3(1.0, 0.98, 0.96) * (0.85 + 0.3 * s), c * smoothstep(0.0, 0.25, dir.z) * 0.85);
    }
    f_color = vec4(col, 1.0);
}
"""

PARTICLE_VS = """
#version 330
uniform mat4 u_vp;
uniform vec3 u_cam_right;
uniform vec3 u_cam_up;
in vec2 in_corner;
in vec3 i_pos;
in float i_size;
in vec4 i_col;
in float i_rot;
out vec2 v_uv;
out vec4 v_col;
void main() {
    float c = cos(i_rot), s = sin(i_rot);
    vec2 q = vec2(c * in_corner.x - s * in_corner.y, s * in_corner.x + c * in_corner.y);
    vec3 w = i_pos + (u_cam_right * q.x + u_cam_up * q.y) * i_size;
    v_uv = in_corner + 0.5;
    v_col = i_col;
    gl_Position = u_vp * vec4(w, 1.0);
}
"""

PARTICLE_FS = """
#version 330
uniform int u_kind;   // 0 soft glow (additive), 1 smoke puff (alpha), 2 hard spark
in vec2 v_uv;
in vec4 v_col;
out vec4 f_color;
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), u.x),
               mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), u.x), u.y);
}
void main() {
    vec2 d = v_uv - 0.5;
    float r = length(d) * 2.0;
    if (r > 1.0) discard;
    float a;
    if (u_kind == 0) a = pow(1.0 - r, 2.2);
    else if (u_kind == 1) a = smoothstep(1.0, 0.3, r) * (0.55 + 0.45 * noise(v_uv * 5.0 + v_col.rg * 9.0));
    else a = smoothstep(1.0, 0.6, r);
    f_color = vec4(v_col.rgb * (u_kind == 1 ? 1.0 : a), v_col.a * a);
}
"""

QUAD_VS = """
#version 330
in vec2 in_xy;
out vec2 v_uv;
void main() { v_uv = in_xy * 0.5 + 0.5; gl_Position = vec4(in_xy, 0.0, 1.0); }
"""

BRIGHT_FS = """
#version 330
uniform sampler2D u_tex;
uniform float u_threshold;
in vec2 v_uv;
out vec4 f_color;
void main() {
    vec3 c = texture(u_tex, v_uv).rgb;
    float l = max(max(c.r, c.g), c.b);
    f_color = vec4(c * smoothstep(u_threshold, u_threshold + 0.6, l), 1.0);
}
"""

BLUR_FS = """
#version 330
uniform sampler2D u_tex;
uniform vec2 u_dir;
in vec2 v_uv;
out vec4 f_color;
void main() {
    float w[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    vec2 t = u_dir / vec2(textureSize(u_tex, 0));
    vec3 c = texture(u_tex, v_uv).rgb * w[0];
    for (int i = 1; i < 5; i++) {
        c += texture(u_tex, v_uv + t * float(i) * 1.6).rgb * w[i];
        c += texture(u_tex, v_uv - t * float(i) * 1.6).rgb * w[i];
    }
    f_color = vec4(c, 1.0);
}
"""

COMPOSITE_FS = """
#version 330
uniform sampler2D u_scene;
uniform sampler2D u_bloom1;
uniform sampler2D u_bloom2;
uniform float u_exposure;
uniform float u_bloom;
uniform vec3 u_tint;           // multiplicative grade (red-light flash etc.)
uniform float u_vignette;
uniform float u_aberration;
uniform float u_grain;
uniform float u_time;
uniform float u_fade;          // 0 black .. 1 full
uniform float u_desat;
in vec2 v_uv;
out vec4 f_color;
vec3 aces(vec3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}
float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
void main() {
    vec2 c = v_uv - 0.5;
    vec3 col;
    if (u_aberration > 0.0) {
        vec2 off = c * u_aberration;
        col = vec3(texture(u_scene, v_uv + off).r, texture(u_scene, v_uv).g,
                   texture(u_scene, v_uv - off).b);
    } else col = texture(u_scene, v_uv).rgb;
    col += (texture(u_bloom1, v_uv).rgb * 0.6 + texture(u_bloom2, v_uv).rgb * 0.8) * u_bloom;
    col = aces(col * u_exposure);
    col *= u_tint;
    float g = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(col, vec3(g), u_desat);
    col *= 1.0 - u_vignette * dot(c, c) * 1.6;
    col += (hash(v_uv * 1000.0 + u_time) - 0.5) * u_grain;
    col = pow(col, vec3(1.0 / 1.0));
    f_color = vec4(col * u_fade, 1.0);
}
"""

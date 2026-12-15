"""Headless OpenGL renderer (moderngl): shadow-mapped, MSAA, HDR, bloom, ACES.

    eng = Engine(1920, 1080)
    eng.add_mesh("cube", meshes.rounded_box())
    img = eng.render(Frame(camera=..., items=[Item("cube", M, color=...)], ...))

`render` returns an (H, W, 3) uint8 numpy array, top row first.
"""

from dataclasses import dataclass, field
from typing import List, Optional

import moderngl
import numpy as np

from . import shaders
from .meshes import quad


# ------------------------------------------------------------------ math
def perspective(fov_deg, aspect, near, far):
    f = 1.0 / np.tan(np.radians(fov_deg) / 2)
    M = np.zeros((4, 4), np.float32)
    M[0, 0] = f / aspect
    M[1, 1] = f
    M[2, 2] = (far + near) / (near - far)
    M[2, 3] = 2 * far * near / (near - far)
    M[3, 2] = -1
    return M


def ortho(l, r, b, t, n, f):
    M = np.eye(4, dtype=np.float32)
    M[0, 0], M[1, 1], M[2, 2] = 2 / (r - l), 2 / (t - b), -2 / (f - n)
    M[0, 3], M[1, 3], M[2, 3] = -(r + l) / (r - l), -(t + b) / (t - b), -(f + n) / (f - n)
    return M


def look_at(eye, target, up=(0, 0, 1)):
    eye, target, up = (np.asarray(v, np.float32) for v in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    if np.linalg.norm(s) < 1e-6:
        s = np.cross(f, np.array([0, 1, 0], np.float32))
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    M = np.eye(4, dtype=np.float32)
    M[0, :3], M[1, :3], M[2, :3] = s, u, -f
    M[:3, 3] = -M[:3, :3] @ eye
    return M


def _set(prog, name, value):
    if name in prog:
        prog[name].value = value


def _write(prog, name, data):
    if name in prog:
        prog[name].write(data)


def gl(M):
    return np.ascontiguousarray(np.asarray(M, np.float32).T).tobytes()


# ----------------------------------------------------------- frame spec
@dataclass
class Camera:
    eye: tuple
    target: tuple
    fov: float = 42.0
    up: tuple = (0, 0, 1)
    near: float = 0.2
    far: float = 400.0


@dataclass
class Item:
    mesh: str
    model: np.ndarray
    color: tuple = (1, 1, 1)
    emissive: tuple = (0, 0, 0)
    material: int = 0
    alpha: float = 1.0
    spec: float = 0.25
    shine: float = 32.0
    shadow: bool = True


@dataclass
class Particles:
    kind: int                 # 0 additive glow, 1 smoke (alpha), 2 spark (additive)
    data: np.ndarray          # (k, 9): pos3 size col4 rot


@dataclass
class Look:
    sun_dir: tuple = (-0.45, -0.35, 0.82)
    sun_col: tuple = (1.30, 1.15, 0.95)
    sky_top: tuple = (0.18, 0.40, 0.82)
    sky_bot: tuple = (0.68, 0.76, 0.86)
    fog_col: tuple = (0.66, 0.74, 0.84)
    fog: float = 0.25
    exposure: float = 0.82
    bloom: float = 0.9
    bloom_threshold: float = 0.9
    tint: tuple = (1, 1, 1)
    vignette: float = 0.35
    aberration: float = 0.0
    grain: float = 0.025
    fade: float = 1.0
    desat: float = 0.0
    point_light: tuple = (0, 0, 0, 0)
    point_col: tuple = (1, 0.2, 0.1)


@dataclass
class Frame:
    camera: Camera
    items: List[Item] = field(default_factory=list)
    transparent: List[Item] = field(default_factory=list)
    particles: List[Particles] = field(default_factory=list)
    look: Look = field(default_factory=Look)
    time: float = 0.0


# ----------------------------------------------------------------- engine
class Engine:
    def __init__(self, width=1920, height=1080, samples=4, shadow_size=4096):
        self.W, self.H = width, height
        self.ctx = ctx = moderngl.create_standalone_context(require=330)
        self.scene = ctx.program(vertex_shader=shaders.SCENE_VS, fragment_shader=shaders.SCENE_FS)
        self.depth = ctx.program(vertex_shader=shaders.DEPTH_VS, fragment_shader=shaders.DEPTH_FS)
        self.sky = ctx.program(vertex_shader=shaders.SKY_VS, fragment_shader=shaders.SKY_FS)
        self.part = ctx.program(vertex_shader=shaders.PARTICLE_VS,
                                fragment_shader=shaders.PARTICLE_FS)
        self.bright = ctx.program(vertex_shader=shaders.QUAD_VS, fragment_shader=shaders.BRIGHT_FS)
        self.blur = ctx.program(vertex_shader=shaders.QUAD_VS, fragment_shader=shaders.BLUR_FS)
        self.comp = ctx.program(vertex_shader=shaders.QUAD_VS,
                                fragment_shader=shaders.COMPOSITE_FS)

        # full-screen quad
        fsq = np.array([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1], np.float32)
        self.fsq = ctx.buffer(fsq.tobytes())
        self.vao_sky = ctx.vertex_array(self.sky, [(self.fsq, "2f", "in_xy")])
        self.vao_quad = {p: ctx.vertex_array(p, [(self.fsq, "2f", "in_xy")])
                         for p in (self.bright, self.blur, self.comp)}

        # particles
        self.corner = ctx.buffer(quad().tobytes())
        self.inst = ctx.buffer(reserve=9 * 4 * 20000, dynamic=True)
        self.vao_part = ctx.vertex_array(self.part, [
            (self.corner, "2f", "in_corner"),
            (self.inst, "3f 1f 4f 1f/i", "i_pos", "i_size", "i_col", "i_rot")])

        # render targets
        W, H = width, height
        self.msaa_color = ctx.renderbuffer((W, H), 4, samples=samples, dtype="f2")
        self.msaa_depth = ctx.depth_renderbuffer((W, H), samples=samples)
        self.msaa = ctx.framebuffer([self.msaa_color], self.msaa_depth)
        self.hdr_tex = ctx.texture((W, H), 4, dtype="f2")
        self.hdr_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.hdr = ctx.framebuffer([self.hdr_tex])
        self.blooms = []
        for div in (2, 8):
            ts = [ctx.texture((W // div, H // div), 4, dtype="f2") for _ in range(2)]
            for t in ts:
                t.filter = (moderngl.LINEAR, moderngl.LINEAR)
                t.repeat_x = t.repeat_y = False
            self.blooms.append((ts, [ctx.framebuffer([t]) for t in ts]))
        self.out_tex = ctx.texture((W, H), 3)
        self.out = ctx.framebuffer([self.out_tex])
        self.shadow_tex = ctx.depth_texture((shadow_size, shadow_size))
        self.shadow_tex.compare_func = ""
        self.shadow_tex.repeat_x = self.shadow_tex.repeat_y = False
        self.shadow_fbo = ctx.framebuffer(depth_attachment=self.shadow_tex)
        self.meshes = {}

    # ------------------------------------------------------------ meshes
    def add_mesh(self, name, mesh):
        vbo = self.ctx.buffer(mesh.interleaved().tobytes())
        vao = self.ctx.vertex_array(self.scene, [(vbo, "3f 3f 3f", "in_pos", "in_nrm", "in_col")])
        vao_d = self.ctx.vertex_array(self.depth, [(vbo, "3f 12x 12x", "in_pos")])
        self.meshes[name] = (vbo, vao, vao_d)

    # ------------------------------------------------------------ render
    def _light_vp(self, look):
        d = np.asarray(look.sun_dir, np.float32)
        d /= np.linalg.norm(d)
        center = np.array([0, 16, 0], np.float32)
        V = look_at(center + d * 80, center, (0, 0, 1) if abs(d[2]) < 0.99 else (0, 1, 0))
        P = ortho(-38, 38, -38, 38, 1, 200)
        return P @ V

    def render(self, fr: Frame):
        ctx, cam, look = self.ctx, fr.camera, fr.look
        V = look_at(cam.eye, cam.target, cam.up)
        P = perspective(cam.fov, self.W / self.H, cam.near, cam.far)
        VP = P @ V
        LVP = self._light_vp(look)

        # 1. shadow map
        self.shadow_fbo.use()
        self.shadow_fbo.clear(depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        ctx.disable(moderngl.CULL_FACE)
        _write(self.depth, "u_light_vp", gl(LVP))
        for it in fr.items:
            if it.shadow:
                _write(self.depth, "u_model", gl(it.model))
                self.meshes[it.mesh][2].render(moderngl.TRIANGLES)

        # 2. sky + opaque scene into MSAA HDR
        self.msaa.use()
        self.msaa.clear(0, 0, 0, 1, depth=1.0)
        ctx.disable(moderngl.DEPTH_TEST)
        _write(self.sky, "u_inv_vp", gl(np.linalg.inv(VP)))
        for k in ("sun_dir", "sky_top", "sky_bot", "sun_col"):
            _set(self.sky, "u_" + k, tuple(getattr(look, k)))
        _set(self.sky, "u_time", fr.time)
        self.vao_sky.render(moderngl.TRIANGLES)

        ctx.enable(moderngl.DEPTH_TEST)
        s = self.scene
        _write(s, "u_vp", gl(VP))
        _write(s, "u_light_vp", gl(LVP))
        _set(s, "u_cam", tuple(cam.eye))
        for k in ("sun_dir", "sun_col", "sky_top", "sky_bot", "fog_col"):
            _set(s, "u_" + k, tuple(getattr(look, k)))
        _set(s, "u_fog", look.fog)
        _set(s, "u_time", fr.time)
        _set(s, "u_point_light", tuple(look.point_light))
        _set(s, "u_point_col", tuple(look.point_col))
        self.shadow_tex.use(0)
        _set(s, "u_shadow", 0)

        def draw(it):
            _write(s, "u_model", gl(it.model))
            _set(s, "u_color", tuple(it.color))
            _set(s, "u_emissive", tuple(it.emissive))
            _set(s, "u_material", it.material)
            _set(s, "u_alpha", it.alpha)
            _set(s, "u_spec", it.spec)
            _set(s, "u_shine", it.shine)
            self.meshes[it.mesh][1].render(moderngl.TRIANGLES)

        for it in fr.items:
            draw(it)

        # 3. transparent geometry, then particles (no depth write)
        ctx.enable(moderngl.BLEND)
        ctx.depth_mask = False
        if fr.transparent:
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            for it in fr.transparent:
                if it.material == -1:            # additive emissive (beams, cones)
                    ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE
                    draw(it)
                    ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
                else:
                    draw(it)
        if fr.particles:
            inv = np.linalg.inv(V)
            _write(self.part, "u_vp", gl(VP))
            _set(self.part, "u_cam_right", tuple(inv[:3, 0]))
            _set(self.part, "u_cam_up", tuple(inv[:3, 1]))
            for p in fr.particles:
                if len(p.data) == 0:
                    continue
                data = np.ascontiguousarray(p.data[:20000], np.float32)
                self.inst.write(data.tobytes())
                _set(self.part, "u_kind", p.kind)
                if p.kind == 1:
                    ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
                else:
                    ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE
                self.vao_part.render(moderngl.TRIANGLES, instances=len(data))
        ctx.depth_mask = True
        ctx.disable(moderngl.BLEND)
        ctx.disable(moderngl.DEPTH_TEST)

        # 4. resolve, bloom, composite
        ctx.copy_framebuffer(self.hdr, self.msaa)
        src = self.hdr_tex
        for (ts, fbs) in self.blooms:
            fbs[0].use()
            src.use(0)
            _set(self.bright, "u_tex", 0)
            _set(self.bright, "u_threshold", look.bloom_threshold)
            self.vao_quad[self.bright].render(moderngl.TRIANGLES)
            for _ in range(2):
                for a, b, d in ((0, 1, (1, 0)), (1, 0, (0, 1))):
                    fbs[b].use()
                    ts[a].use(0)
                    _set(self.blur, "u_tex", 0)
                    _set(self.blur, "u_dir", d)
                    self.vao_quad[self.blur].render(moderngl.TRIANGLES)
        self.out.use()
        self.hdr_tex.use(0)
        self.blooms[0][0][0].use(1)
        self.blooms[1][0][0].use(2)
        c = self.comp
        _set(c, "u_scene", 0); _set(c, "u_bloom1", 1); _set(c, "u_bloom2", 2)
        _set(c, "u_exposure", look.exposure)
        _set(c, "u_bloom", look.bloom)
        _set(c, "u_tint", tuple(look.tint))
        _set(c, "u_vignette", look.vignette)
        _set(c, "u_aberration", look.aberration)
        _set(c, "u_grain", look.grain)
        _set(c, "u_time", fr.time)
        _set(c, "u_fade", look.fade)
        _set(c, "u_desat", look.desat)
        self.vao_quad[c].render(moderngl.TRIANGLES)
        raw = self.out.read(components=3, alignment=1)
        img = np.frombuffer(raw, np.uint8).reshape(self.H, self.W, 3)
        return img[::-1].copy()

    def project(self, cam, pts):
        """World points (k,3) -> pixel coords (k,2) and depth sign, for HUD labels."""
        V = look_at(cam.eye, cam.target, cam.up)
        P = perspective(cam.fov, self.W / self.H, cam.near, cam.far)
        p = np.c_[np.asarray(pts, np.float32), np.ones(len(pts), np.float32)] @ (P @ V).T
        w = p[:, 3:4]
        ndc = p[:, :3] / np.where(np.abs(w) < 1e-6, 1e-6, w)
        px = np.c_[(ndc[:, 0] * 0.5 + 0.5) * self.W, (1 - (ndc[:, 1] * 0.5 + 0.5)) * self.H]
        return px, (w[:, 0] > 0)

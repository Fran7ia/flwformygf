"""
generador_geometria.py
---------------------------------------------------------------------------
Generador matemático y botánico en Python (NumPy) para un ramo 3D
"estilo buchón" compuesto exclusivamente por lirios rosa y tulipanes rosa.

Calcula mallas paramétricas suaves con normales analíticas y coordenadas UV
botánicas (para texturizado procedural hiperrealista en GLSL), junto con
nubes de puntos luminosos (PTS), filamentos aterciopelados (HAIR) y
líneas de conexión orgánica (CONN).

Exporta `flores_data.json` listo para consumo estático en GitHub Pages o
VS Code Open Live Server.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np


# ---------------------------------------------------------------------------
# Utilidades vectoriales y curvas paramétricas
# ---------------------------------------------------------------------------

def normalize(v: np.ndarray) -> np.ndarray:
    """Normaliza un vector 3D."""
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)


def make_frame(forward: np.ndarray, roll: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construye una base ortonormal (X, Y, Z) alineada con `forward` y rotación `roll`."""
    z = normalize(forward)
    ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(z, ref))) > 0.94:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x0 = normalize(np.cross(ref, z))
    y0 = normalize(np.cross(z, x0))
    c, s = math.cos(roll), math.sin(roll)
    x = c * x0 + s * y0
    y = -s * x0 + c * y0
    return x, y, z


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def mix_color(c0: np.ndarray, c1: np.ndarray, t: float) -> np.ndarray:
    return c0 * (1.0 - t) + c1 * t


def cubic_bezier(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, t: np.ndarray) -> np.ndarray:
    u = (1.0 - t)[:, None]
    tt = t[:, None]
    return (u ** 3) * p0 + 3.0 * (u ** 2) * tt * p1 + 3.0 * u * (tt ** 2) * p2 + (tt ** 3) * p3


# ---------------------------------------------------------------------------
# Colector híbrido: Malla botánica + Point-Lines (PTS / HAIR / CONN)
# ---------------------------------------------------------------------------

class BotanicalCollector:
    """Acumula vértices/triángulos de malla suave, puntos luminosos, HAIR y CONN."""

    def __init__(self, seed: int = 202612) -> None:
        self.rng = np.random.default_rng(seed)
        self.mesh_verts: list[list[float]] = []
        self.mesh_indices: list[int] = []
        self.pts: list[list[float]] = []
        self.hairs: list[list[float]] = []
        self.conns: list[list[float]] = []
        self.surf_samples: list[tuple[np.ndarray, np.ndarray, float]] = []

    def add_mesh_vertex(
        self,
        pos: np.ndarray,
        norm: np.ndarray,
        u: float,
        v: float,
        part_type: float,
        variant: float,
        sway: float,
    ) -> int:
        idx = len(self.mesh_verts)
        n = normalize(norm)
        self.mesh_verts.append([
            round(float(pos[0]), 4),
            round(float(pos[1]), 4),
            round(float(pos[2]), 4),
            round(float(n[0]), 3),
            round(float(n[1]), 3),
            round(float(n[2]), 3),
            round(float(u), 3),
            round(float(v), 3),
            round(float(part_type), 1),
            round(float(variant), 3),
            round(float(max(0.0, min(1.0, sway))), 2),
        ])
        return idx

    def add_triangle(self, i0: int, i1: int, i2: int) -> None:
        self.mesh_indices.extend((i0, i1, i2))

    def add_grid_mesh(
        self,
        grid_pos: list[list[np.ndarray]],
        grid_norm: list[list[np.ndarray]],
        u_vals: list[float],
        v_vals: list[float],
        part_type: float,
        variant: float,
        sway_fn,
        wrap_v: bool = False,
    ) -> None:
        """Triangula una rejilla paramétrica (nu x nv) con índices compartidos."""
        nu = len(grid_pos)
        nv = len(grid_pos[0])
        v_idx = [[0] * nv for _ in range(nu)]
        for iu in range(nu):
            u = u_vals[iu]
            for iv in range(nv):
                v = v_vals[iv]
                sw = sway_fn(u, v)
                v_idx[iu][iv] = self.add_mesh_vertex(
                    grid_pos[iu][iv],
                    grid_norm[iu][iv],
                    u,
                    v,
                    part_type,
                    variant,
                    sw,
                )

        for iu in range(nu - 1):
            for iv in range(nv - 1):
                a = v_idx[iu][iv]
                b = v_idx[iu + 1][iv]
                c = v_idx[iu + 1][iv + 1]
                d = v_idx[iu][iv + 1]
                self.add_triangle(a, b, c)
                self.add_triangle(a, c, d)
            if wrap_v and nv > 2:
                a = v_idx[iu][nv - 1]
                b = v_idx[iu + 1][nv - 1]
                c = v_idx[iu + 1][0]
                d = v_idx[iu][0]
                self.add_triangle(a, b, c)
                self.add_triangle(a, c, d)

    def add_point(
        self,
        pos: np.ndarray,
        rgb: np.ndarray,
        normal: np.ndarray,
        size: float,
        sway: float,
    ) -> None:
        r, g, b = np.clip(np.round(rgb), 0, 255).astype(int)
        n = normalize(normal)
        self.pts.append([
            round(float(pos[0]), 4),
            round(float(pos[1]), 4),
            round(float(pos[2]), 4),
            int(r),
            int(g),
            int(b),
            round(float(n[0]), 3),
            round(float(n[1]), 3),
            round(float(n[2]), 3),
            round(float(size), 2),
            round(float(max(0.0, min(1.0, sway))), 2),
        ])

    def add_hair(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        rgb: np.ndarray,
        alpha0: float,
        alpha1: float,
        sway: float,
    ) -> None:
        r, g, b = np.clip(np.round(rgb), 0, 255).astype(int)
        sw = round(float(max(0.0, min(1.0, sway))), 2)
        self.hairs.append([
            round(float(p0[0]), 4), round(float(p0[1]), 4), round(float(p0[2]), 4),
            int(r), int(g), int(b), round(float(alpha0), 3), sw, 0.0,
        ])
        self.hairs.append([
            round(float(p1[0]), 4), round(float(p1[1]), 4), round(float(p1[2]), 4),
            int(r), int(g), int(b), round(float(alpha1), 3), sw, 1.0,
        ])

    def add_conn(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        rgb: np.ndarray,
        alpha: float,
        sway0: float,
        sway1: float,
    ) -> None:
        r, g, b = np.clip(np.round(rgb), 0, 255).astype(int)
        a = round(float(alpha), 3)
        self.conns.append([
            round(float(p0[0]), 4), round(float(p0[1]), 4), round(float(p0[2]), 4),
            int(r), int(g), int(b), a, round(float(max(0.0, min(1.0, sway0))), 2),
        ])
        self.conns.append([
            round(float(p1[0]), 4), round(float(p1[1]), 4), round(float(p1[2]), 4),
            int(r), int(g), int(b), a, round(float(max(0.0, min(1.0, sway1))), 2),
        ])

    def register_sample(self, pos: np.ndarray, rgb: np.ndarray, sway: float) -> None:
        self.surf_samples.append((pos.copy(), rgb.copy(), float(sway)))


# ---------------------------------------------------------------------------
# Lirio Rosa (Lilium orientalis 'Stargazer')
# ---------------------------------------------------------------------------

def _lily_tepal_local(
    u: float,
    v: float,
    length: float,
    max_half_w: float,
    open_angle: float,
    recurve: float,
    petal_idx: int,
) -> np.ndarray:
    """
    Superficie paramétrica de tépalo de lirio:
    - Garganta acampanada en la base (u < 0.20)
    - Amplia apertura radial y fuerte curvatura hacia atrás en la punta (como en la referencia)
    - Nervadura central acanalada + bordes sutilmente ondulados
    """
    steps = 12
    us = np.linspace(0.0, u, steps)
    theta = open_angle * smoothstep(0.0, 0.25, 0.25) + 0.22 * us + recurve * (us ** 1.52)
    du = u / max(steps - 1, 1)
    r_arc = float(np.sum(np.sin(theta)) - 0.5 * (np.sin(theta[0]) + np.sin(theta[-1]))) * du * length
    z_arc = float(np.sum(np.cos(theta)) - 0.5 * (np.cos(theta[0]) + np.cos(theta[-1]))) * du * length

    # Silueta lanceolada-ovada ancha con punta acuminada elegante
    w = max_half_w * (math.sin(math.pi * (u ** 0.70)) ** 0.84) * (1.0 - 0.10 * u)
    y_lat = v * w

    theta_u = open_angle + 0.22 * u + recurve * (u ** 1.52)
    n_r = -math.cos(theta_u)
    n_z = math.sin(theta_u)

    # Surco central pronunciado (midrib furrow) + leve arqueo lateral + olanes orgánicos
    furrow = -0.016 * length * math.exp(-((v * 3.8) ** 2)) * math.sin(math.pi * u)
    arch = 0.016 * length * (1.0 - v * v) * math.sin(math.pi * u)
    edge_drop = -0.022 * length * (v * v) * (0.4 + 0.6 * u)
    ruffle = (
        0.020
        * length
        * (abs(v) ** 1.65)
        * (math.sin(u * 13.5 + petal_idx * 1.7) + 0.42 * math.sin(u * 23.0 + petal_idx * 2.9))
        * math.sin(math.pi * u)
    )
    disp = furrow + arch + edge_drop + ruffle
    return np.array([r_arc + disp * n_r, y_lat, z_arc + disp * n_z], dtype=np.float64)


def _add_tube_mesh(
    col: BotanicalCollector,
    spine: np.ndarray,
    radii: np.ndarray,
    part_type: float,
    variant: float,
    sway_start: float,
    sway_end: float,
    n_ring: int = 8,
    point_every: int = 2,
    point_col_a: np.ndarray | None = None,
    point_col_b: np.ndarray | None = None,
) -> None:
    """Construye una malla tubular suave a lo largo de una curva 3D."""
    n_spine = len(spine)
    grid_pos: list[list[np.ndarray]] = []
    grid_norm: list[list[np.ndarray]] = []
    u_vals = [i / max(n_spine - 1, 1) for i in range(n_spine)]
    v_vals = [j / n_ring for j in range(n_ring)]

    for i in range(n_spine):
        u = u_vals[i]
        tang = spine[min(i + 1, n_spine - 1)] - spine[max(i - 1, 0)]
        ax, ay, _ = make_frame(tang)
        rad = float(radii[i])
        row_p: list[np.ndarray] = []
        row_n: list[np.ndarray] = []
        for j in range(n_ring):
            phi = 2.0 * math.pi * (j / n_ring)
            n_vec = normalize(math.cos(phi) * ax + math.sin(phi) * ay)
            p_vec = spine[i] + n_vec * rad
            row_p.append(p_vec)
            row_n.append(n_vec)
            if point_col_a is not None and i % point_every == 0 and j % 2 == 0:
                pc = mix_color(point_col_a, point_col_b if point_col_b is not None else point_col_a, u)
                col.add_point(p_vec, pc, n_vec, 0.95, sway_start + (sway_end - sway_start) * u)
        grid_pos.append(row_p)
        grid_norm.append(row_n)

    col.add_grid_mesh(
        grid_pos,
        grid_norm,
        u_vals,
        v_vals,
        part_type=part_type,
        variant=variant,
        sway_fn=lambda u, _v: sway_start + (sway_end - sway_start) * u,
        wrap_v=True,
    )


def build_lily(
    col: BotanicalCollector,
    center: np.ndarray,
    direction: np.ndarray,
    scale: float,
    roll: float,
    hue_shift: float,
    lily_idx: int,
) -> np.ndarray:
    """Construye un lirio rosa hiperdetallado fiel a la anatomía botánica de referencia."""
    fx, fy, fz = make_frame(direction, roll)
    rng = col.rng

    petal_len = 0.332 * scale
    deep_pink = np.array([216.0 + 18.0 * hue_shift, 22.0, 92.0 + 18.0 * hue_shift])
    mid_pink = np.array([242.0, 64.0 + 16.0 * hue_shift, 134.0 + 14.0 * hue_shift])
    white_rim = np.array([255.0, 244.0, 249.0])
    throat_lime = np.array([196.0, 220.0, 74.0])

    # 6 tépalos: 3 interiores (más anchos) + 3 sépalos exteriores
    nu = 22
    nv = 11
    u_vals = [iu / (nu - 1) for iu in range(nu)]
    v_vals = [-1.0 + 2.0 * (iv / (nv - 1)) for iv in range(nv)]

    for p_idx in range(6):
        is_inner = (p_idx % 2 == 0)
        ang = p_idx * (math.pi / 3.0)
        ca, sa = math.cos(ang), math.sin(ang)
        p_rad = ca * fx + sa * fy
        p_lat = -sa * fx + ca * fy

        max_hw = (0.128 if is_inner else 0.106) * scale
        open_ang = 0.36 if is_inner else 0.48
        recurve = 1.62 if is_inner else 1.76
        z_offset = (0.008 if is_inner else -0.004) * scale
        petal_seed = ((lily_idx * 6 + p_idx) % 31) * 0.17 + 0.05 * hue_shift

        grid_pos: list[list[np.ndarray]] = []
        grid_norm: list[list[np.ndarray]] = []

        for iu, u in enumerate(u_vals):
            row_p: list[np.ndarray] = []
            row_n: list[np.ndarray] = []
            for iv, v in enumerate(v_vals):
                loc = _lily_tepal_local(u, v, petal_len, max_hw, open_ang, recurve, p_idx)
                pos = center + p_rad * loc[0] + p_lat * loc[1] + fz * (loc[2] + z_offset)

                eps_u = 0.012
                eps_v = 0.04
                loc_u = _lily_tepal_local(min(u + eps_u, 1.0), v, petal_len, max_hw, open_ang, recurve, p_idx)
                loc_v = _lily_tepal_local(u, min(v + eps_v, 1.0), petal_len, max_hw, open_ang, recurve, p_idx)
                du_w = p_rad * (loc_u[0] - loc[0]) + p_lat * (loc_u[1] - loc[1]) + fz * (loc_u[2] - loc[2])
                dv_w = p_rad * (loc_v[0] - loc[0]) + p_lat * (loc_v[1] - loc[1]) + fz * (loc_v[2] - loc[2])
                norm = normalize(np.cross(dv_w, du_w))
                if np.dot(norm, fz) < 0.0:
                    norm = -norm

                row_p.append(pos)
                row_n.append(norm)

                # Nube de puntos luminosos selectiva + filamentos aterciopelados en bordes
                sway = 0.22 + 0.78 * (u ** 1.15)
                if iu >= 1 and (rng.random() < 0.42 or abs(v) > 0.72):
                    c_p = mix_color(deep_pink, mid_pink, smoothstep(0.15, 0.75, u))
                    if u < 0.24 and abs(v) < 0.3:
                        c_p = mix_color(c_p, throat_lime, 0.75)
                    if abs(v) > 0.72 or u > 0.88:
                        c_p = mix_color(c_p, white_rim, 0.88)
                    col.add_point(pos, c_p, norm, 1.05, sway)
                    if rng.random() < 0.08:
                        col.register_sample(pos, c_p, sway)

                if abs(v) > 0.92 and 0.08 < u < 0.97:
                    for sub in range(2):
                        u_h = min(0.98, max(0.06, u + (sub - 0.5) * 0.028))
                        loc_h = _lily_tepal_local(u_h, v, petal_len, max_hw, open_ang, recurve, p_idx)
                        pos_h = center + p_rad * loc_h[0] + p_lat * loc_h[1] + fz * (loc_h[2] + z_offset)
                        h_dir = normalize(
                            p_lat * (1.0 if v >= 0 else -1.0) * 0.78
                            + p_rad * 0.30
                            + norm * 0.45
                            + rng.normal(0.0, 0.16, 3)
                        )
                        h_len = (0.015 + 0.014 * rng.random()) * scale
                        col.add_hair(pos_h, pos_h + h_dir * h_len, white_rim, 0.56, 0.04, sway + 0.06)

            grid_pos.append(row_p)
            grid_norm.append(row_n)

        col.add_grid_mesh(
            grid_pos,
            grid_norm,
            u_vals,
            v_vals,
            part_type=0.0,
            variant=petal_seed,
            sway_fn=lambda u, _v: 0.22 + 0.78 * (u ** 1.15),
        )

    # 6 Estambres largos verde-lima con gancho en punta + anteras óxido-naranja
    fil_a = np.array([152.0, 198.0, 64.0])
    fil_b = np.array([228.0, 232.0, 96.0])
    ant_a = np.array([196.0, 74.0, 14.0])
    ant_b = np.array([245.0, 134.0, 28.0])

    for s_idx in range(6):
        ang = s_idx * (math.pi / 3.0) + math.pi / 6.0 + rng.uniform(-0.06, 0.06)
        ca, sa = math.cos(ang), math.sin(ang)
        s_rad = ca * fx + sa * fy
        s_lat = -sa * fx + ca * fy
        s_len = (0.205 + rng.uniform(-0.012, 0.018)) * scale
        flare = 0.095 * scale

        n_seg = 12
        ts = np.linspace(0.0, 1.0, n_seg)
        spine = np.zeros((n_seg, 3), dtype=np.float64)
        radii = np.zeros(n_seg, dtype=np.float64)
        for k, t in enumerate(ts):
            r_s = flare * (t ** 1.25) - 0.018 * scale * (max(0.0, t - 0.7) ** 1.8)
            z_s = s_len * (t - 0.14 * (t ** 2.1))
            spine[k] = center + s_rad * r_s + fz * z_s
            radii[k] = (0.0042 * (1.0 - 0.45 * t)) * scale

        _add_tube_mesh(
            col,
            spine,
            radii,
            part_type=1.0,
            variant=0.0,
            sway_start=0.25,
            sway_end=0.95,
            n_ring=6,
            point_every=3,
            point_col_a=fil_a,
            point_col_b=fil_b,
        )

        # Antera oblonga en T inclinada en la punta del estambre
        tip_pos = spine[-1]
        anther_axis = normalize(s_lat * 0.70 + s_rad * 0.45 + fz * 0.35)
        ant_len = 0.044 * scale
        n_a = 9
        a_spine = np.array([tip_pos + anther_axis * ((k / (n_a - 1) - 0.5) * ant_len) for k in range(n_a)])
        a_radii = np.array([
            max(0.0025, 0.0105 * math.sqrt(max(0.04, 1.0 - (2.0 * (k / (n_a - 1) - 0.5)) ** 2))) * scale
            for k in range(n_a)
        ])
        _add_tube_mesh(
            col,
            a_spine,
            a_radii,
            part_type=2.0,
            variant=0.0,
            sway_start=0.92,
            sway_end=0.98,
            n_ring=7,
            point_every=2,
            point_col_a=ant_a,
            point_col_b=ant_b,
        )
        # Micro-polen luminoso alrededor de las anteras
        for _ in range(18):
            ap = tip_pos + anther_axis * rng.uniform(-0.45, 0.45) * ant_len + rng.normal(0.0, 0.008 * scale, 3)
            col.add_point(ap, mix_color(ant_a, ant_b, rng.random()), normalize(ap - tip_pos), 1.15, 0.96)
            if rng.random() < 0.35:
                hd = normalize(ap - tip_pos)
                col.add_hair(ap, ap + hd * (0.008 * scale), ant_b, 0.48, 0.04, 0.98)
        col.register_sample(tip_pos, ant_b, 0.95)

    # Pistilo central curvo + estigma trilobulado
    p_len = 0.235 * scale
    p_dir = normalize(fx * 0.35 + fy * 0.25)
    n_p = 12
    p_spine = np.array([
        center + p_dir * (0.044 * scale * ((k / (n_p - 1)) ** 1.5)) + fz * (p_len * (k / (n_p - 1)))
        for k in range(n_p)
    ])
    p_radii = np.array([0.0046 * scale * (1.0 - 0.15 * (k / (n_p - 1))) for k in range(n_p)])
    _add_tube_mesh(col, p_spine, p_radii, part_type=1.0, variant=0.2, sway_start=0.22, sway_end=0.92, n_ring=6)

    stigma_c = p_spine[-1]
    for l_idx in range(3):
        la = l_idx * (2.0 * math.pi / 3.0)
        l_dir = normalize(math.cos(la) * fx + math.sin(la) * fy + fz * 0.65)
        l_spine = np.array([stigma_c, stigma_c + l_dir * (0.008 * scale), stigma_c + l_dir * (0.015 * scale)])
        l_rad = np.array([0.0045 * scale, 0.0068 * scale, 0.0032 * scale])
        _add_tube_mesh(col, l_spine, l_rad, part_type=3.0, variant=0.0, sway_start=0.92, sway_end=0.96, n_ring=6)

    # Pequeñas hojas lanceoladas escalonadas justo debajo de la flor del lirio (como en referencia)
    stem_attach = center - fz * (0.025 * scale)
    for l_i in range(4):
        l_ang = roll + l_i * (math.pi / 2.0) + 0.35
        l_origin = stem_attach - fz * ((0.065 + 0.036 * l_i) * scale)
        l_dir = normalize(0.84 * (math.cos(l_ang) * fx + math.sin(l_ang) * fy) + 0.36 * fz)
        build_leaf_mesh(col, l_origin, l_dir, 0.175 * scale, 0.028 * scale, roll=l_ang, sway_base=0.18)

    return stem_attach


# ---------------------------------------------------------------------------
# Tulipán Rosa (Tulipa — cerrado ovado y copa semiabierta)
# ---------------------------------------------------------------------------

def _tulip_tepal_local(
    u: float,
    v: float,
    height: float,
    r_base: float,
    r_belly: float,
    r_flare: float,
    half_ang: float,
    r_offset: float,
) -> tuple[np.ndarray, float]:
    """
    Superficie paramétrica de tépalo de tulipán:
    - Silueta obovada con punta suavemente redondeada (sin pico agudo)
    - Traslape generoso entre pétalos internos y externos
    - Copa cerrada ovada (abajo izquierda en ref.) o copa abierta (abajo derecha)
    """
    r_cup = (
        r_base
        + r_belly * math.sin(math.pi * 0.79 * (u ** 0.60))
        + r_flare * (u ** 2.05)
        + r_offset
    )
    # Envolvente redondeada en la coronilla del pétalo
    u_round = min(1.0, u * 0.96)
    ang_span = half_ang * (math.sin(math.pi * (u_round ** 0.54)) ** 0.56)
    theta = v * ang_span

    # Leve curvatura hacia adentro en bordes laterales + suaves nervaduras sedosas
    spoon = -0.0085 * height * (v * v) * math.sin(math.pi * u)
    vein = 0.0014 * height * math.cos(v * 13.0) * math.sin(math.pi * u)
    r_eff = max(0.005, r_cup + spoon + vein)

    # Altura suavemente acortada en los laterales para formar punta redondeada
    z_h = height * (u ** 0.92) * (1.0 - 0.045 * (v * v) * (u ** 1.5))
    return np.array([r_eff * math.cos(theta), r_eff * math.sin(theta), z_h], dtype=np.float64), theta


def build_tulip(
    col: BotanicalCollector,
    center: np.ndarray,
    direction: np.ndarray,
    scale: float,
    roll: float,
    openness: float,
    palette_variant: int,
) -> np.ndarray:
    """Construye un tulipán rosa (cerrado o semiabierto) fiel a las imágenes de referencia."""
    fx, fy, fz = make_frame(direction, roll)
    rng = col.rng

    height = (0.254 + 0.018 * openness) * scale
    r_base = 0.020 * scale
    r_belly = (0.083 + 0.016 * openness) * scale
    r_flare = (-0.028 + 0.070 * openness) * scale

    rim_cols = [
        np.array([250.0, 178.0, 206.0]),
        np.array([255.0, 212.0, 228.0]),
        np.array([246.0, 146.0, 184.0]),
        np.array([255.0, 194.0, 208.0]),
    ]
    c_rim = rim_cols[palette_variant % len(rim_cols)]

    nu = 20
    nv = 11
    u_vals = [iu / (nu - 1) for iu in range(nu)]
    v_vals = [-1.0 + 2.0 * (iv / (nv - 1)) for iv in range(nv)]

    for p_idx in range(6):
        is_inner = (p_idx % 2 == 1)
        base_ang = p_idx * (math.pi / 3.0)
        ca, sa = math.cos(base_ang), math.sin(base_ang)
        p_rad = ca * fx + sa * fy
        p_lat = -sa * fx + ca * fy

        r_off = (-0.010 if is_inner else 0.008) * scale
        half_ang = 0.72 if is_inner else 0.78
        h_p = height * (1.03 if is_inner else 0.98)
        variant_val = float(palette_variant % 4) + (0.45 if is_inner else 0.0)

        grid_pos: list[list[np.ndarray]] = []
        grid_norm: list[list[np.ndarray]] = []

        for iu, u in enumerate(u_vals):
            row_p: list[np.ndarray] = []
            row_n: list[np.ndarray] = []
            for iv, v in enumerate(v_vals):
                loc, theta = _tulip_tepal_local(u, v, h_p, r_base, r_belly, r_flare, half_ang, r_off)
                pos = center + p_rad * loc[0] + p_lat * loc[1] + fz * loc[2]

                eps_u = 0.015
                eps_v = 0.04
                loc_u, _ = _tulip_tepal_local(min(u + eps_u, 1.0), v, h_p, r_base, r_belly, r_flare, half_ang, r_off)
                loc_v, _ = _tulip_tepal_local(u, min(v + eps_v, 1.0), h_p, r_base, r_belly, r_flare, half_ang, r_off)
                du_w = p_rad * (loc_u[0] - loc[0]) + p_lat * (loc_u[1] - loc[1]) + fz * (loc_u[2] - loc[2])
                dv_w = p_rad * (loc_v[0] - loc[0]) + p_lat * (loc_v[1] - loc[1]) + fz * (loc_v[2] - loc[2])
                norm = normalize(np.cross(du_w, dv_w))
                radial_out = normalize(p_rad * math.cos(theta) + p_lat * math.sin(theta))
                if np.dot(norm, radial_out) < 0.0:
                    norm = -norm

                row_p.append(pos)
                row_n.append(norm)

                sway = 0.20 + 0.72 * (u ** 1.1)
                if iu >= 1 and (rng.random() < 0.28 or u > 0.80):
                    col.add_point(pos, c_rim, norm, 1.0, sway)
                    if rng.random() < 0.08:
                        col.register_sample(pos, c_rim, sway)

                if (u > 0.55 and abs(v) > 0.90) or (u > 0.93 and rng.random() < 0.65):
                    h_dir = normalize(fz * 0.75 + radial_out * 0.40 + rng.normal(0.0, 0.14, 3))
                    h_len = (0.008 + 0.007 * rng.random()) * scale
                    col.add_hair(pos, pos + h_dir * h_len, c_rim, 0.42, 0.04, sway + 0.04)

            grid_pos.append(row_p)
            grid_norm.append(row_n)

        col.add_grid_mesh(
            grid_pos,
            grid_norm,
            u_vals,
            v_vals,
            part_type=4.0,
            variant=variant_val,
            sway_fn=lambda u, _v: 0.20 + 0.72 * (u ** 1.1),
        )

    # Interior visible en tulipanes semiabiertos
    if openness > 0.36:
        for s_i in range(6):
            sa = s_i * (math.pi / 3.0)
            s_dir = math.cos(sa) * fx + math.sin(sa) * fy
            sp = np.array([
                center + s_dir * (0.018 * scale * (1.0 + 0.35 * t)) + fz * ((0.03 + 0.095 * t) * scale)
                for t in np.linspace(0.0, 1.0, 6)
            ])
            sr = np.array([0.0045 * scale for _ in range(6)])
            _add_tube_mesh(col, sp, sr, part_type=5.0, variant=0.0, sway_start=0.25, sway_end=0.65, n_ring=5)

    stem_attach = center - fz * (0.014 * scale)

    # Hoja ancha envolvente de tulipán (exactamente como abajo-izquierda de la foto)
    leaf_ang = roll + 0.65
    leaf_origin = stem_attach - fz * (0.16 * scale)
    leaf_dir = normalize(0.62 * (math.cos(leaf_ang) * fx + math.sin(leaf_ang) * fy) + 0.78 * fz)
    build_leaf_mesh(col, leaf_origin, leaf_dir, 0.28 * scale, 0.066 * scale, roll=leaf_ang, sway_base=0.16)

    return stem_attach


# ---------------------------------------------------------------------------
# Capullo de Lirio, Tallos y Hojas Botánicas
# ---------------------------------------------------------------------------

def build_lily_bud(
    col: BotanicalCollector,
    center: np.ndarray,
    direction: np.ndarray,
    scale: float,
    roll: float,
) -> np.ndarray:
    """Construye un capullo fusiforme acanalado de lirio."""
    fx, fy, fz = make_frame(direction, roll)
    rng = col.rng
    bud_len = 0.215 * scale
    max_r = 0.035 * scale

    nu = 16
    nv = 14
    u_vals = [iu / (nu - 1) for iu in range(nu)]
    v_vals = [iv / nv for iv in range(nv)]

    grid_pos: list[list[np.ndarray]] = []
    grid_norm: list[list[np.ndarray]] = []

    for iu, u in enumerate(u_vals):
        r_prof = max(0.002, max_r * (math.sin(math.pi * (u ** 0.70)) ** 0.82))
        row_p: list[np.ndarray] = []
        row_n: list[np.ndarray] = []
        for iv in range(nv):
            phi = 2.0 * math.pi * (iv / nv) + 0.30 * u
            rib = 1.0 + 0.16 * math.cos(3.0 * phi)
            rad = math.cos(phi) * fx + math.sin(phi) * fy
            pos = center + fz * (u * bud_len) + rad * (r_prof * rib)
            row_p.append(pos)
            row_n.append(normalize(rad + fz * 0.22 * (1.0 - 2.0 * u)))

            sway = 0.22 + 0.65 * u
            if iu > 1 and rng.random() < 0.35:
                c_b = mix_color(np.array([96.0, 152.0, 56.0]), np.array([232.0, 118.0, 158.0]), smoothstep(0.55, 0.95, u))
                col.add_point(pos, c_b, rad, 1.0, sway)
                if rng.random() < 0.10:
                    col.register_sample(pos, c_b, sway)
        grid_pos.append(row_p)
        grid_norm.append(row_n)

    col.add_grid_mesh(
        grid_pos,
        grid_norm,
        u_vals,
        v_vals,
        part_type=8.0,
        variant=0.0,
        sway_fn=lambda u, _v: 0.22 + 0.65 * u,
        wrap_v=True,
    )
    return center


def build_stem(
    col: BotanicalCollector,
    top_pos: np.ndarray,
    top_dir: np.ndarray,
    waist_pos: np.ndarray,
    bottom_pos: np.ndarray,
    radius: float,
) -> None:
    """Genera un tallo cilíndrico curvo continuo (tangente C1 en la cintura) hasta la base."""
    p0 = top_pos
    p1 = top_pos - normalize(top_dir) * 0.36
    # Vector de dirección tangente continuo que atraviesa la cintura sin quiebres angulares
    waist_tangent = normalize(bottom_pos - (top_pos * 0.32 + waist_pos * 0.68))
    p2 = waist_pos - waist_tangent * 0.26

    pts_upper = cubic_bezier(p0, p1, p2, waist_pos, np.linspace(0.0, 1.0, 20))
    p3_b = waist_pos + waist_tangent * 0.16
    p3_c = bottom_pos - waist_tangent * 0.12
    pts_lower = cubic_bezier(waist_pos, p3_b, p3_c, bottom_pos, np.linspace(0.08, 1.0, 10))

    spine = np.vstack([pts_upper, pts_lower])[::-1]
    radii = np.full(len(spine), radius, dtype=np.float64)
    _add_tube_mesh(
        col,
        spine,
        radii,
        part_type=6.0,
        variant=0.0,
        sway_start=0.03,
        sway_end=0.20,
        n_ring=6,
        point_every=5,
        point_col_a=np.array([56.0, 102.0, 38.0]),
        point_col_b=np.array([108.0, 168.0, 62.0]),
    )
    col.register_sample(spine[len(spine) // 2], np.array([84.0, 140.0, 52.0]), 0.12)


def build_leaf_mesh(
    col: BotanicalCollector,
    origin: np.ndarray,
    direction: np.ndarray,
    length: float,
    width: float,
    roll: float,
    sway_base: float = 0.14,
) -> None:
    """Construye una hoja botánica suave con plegado central en V y punta estilizada."""
    fx, fy, fz = make_frame(direction, roll)
    rng = col.rng

    nu = 12
    nv = 7
    u_vals = [iu / (nu - 1) for iu in range(nu)]
    v_vals = [-1.0 + 2.0 * (iv / (nv - 1)) for iv in range(nv)]

    def _leaf_pt(u: float, v: float) -> np.ndarray:
        w_u = width * (math.sin(math.pi * (u ** 0.65)) ** 0.78) * (1.0 - 0.12 * u)
        arch_r = 0.30 * length * (u ** 1.55)
        arch_z = length * (u - 0.16 * (u ** 2.1))
        fold_v = -0.022 * length * (1.0 - abs(v)) * math.sin(math.pi * u)
        return origin + fz * arch_z + fx * (arch_r + fold_v) + fy * (v * w_u)

    grid_pos: list[list[np.ndarray]] = []
    grid_norm: list[list[np.ndarray]] = []

    for iu, u in enumerate(u_vals):
        row_p: list[np.ndarray] = []
        row_n: list[np.ndarray] = []
        for iv, v in enumerate(v_vals):
            p = _leaf_pt(u, v)
            pu = _leaf_pt(min(1.0, u + 0.02), v)
            pv = _leaf_pt(u, min(1.0, v + 0.06))
            n = normalize(np.cross(pv - p, pu - p))
            if np.dot(n, -fx + fz * 0.3) < 0.0:
                n = -n
            row_p.append(p)
            row_n.append(n)

            sway = sway_base + 0.52 * u
            if iu > 0 and abs(v) > 0.85 and rng.random() < 0.45:
                c_l = np.array([138.0, 194.0, 102.0])
                col.add_point(p, c_l, n, 0.95, sway)
                h_d = normalize(fy * (1.0 if v >= 0 else -1.0) * 0.75 + fz * 0.5)
                col.add_hair(p, p + h_d * (0.010 * length * 2.0), c_l, 0.38, 0.04, sway)
            if rng.random() < 0.06:
                col.register_sample(p, np.array([96.0, 156.0, 62.0]), sway)
        grid_pos.append(row_p)
        grid_norm.append(row_n)

    col.add_grid_mesh(
        grid_pos,
        grid_norm,
        u_vals,
        v_vals,
        part_type=7.0,
        variant=0.0,
        sway_fn=lambda u, _v: sway_base + 0.52 * u,
    )


# ---------------------------------------------------------------------------
# Composición del Ramo "Estilo Buchón" sin amontonamiento
# ---------------------------------------------------------------------------

def build_bouquet_specs() -> list[dict]:
    """
    26 elementos florales (9 lirios rosa, 13 tulipanes rosa, 4 capullos)
    en un ramo "estilo buchón" frondoso, compacto y con planos Z diferenciados.
    """
    specs = [
        # --- Capa 1: Primer plano central (Z: +0.34 a +0.55) ---
        {"kind": "lily",  "pos": [ 0.11,  0.42,  0.48], "scale": 1.15, "param":  0.00, "roll": 0.25, "r_clear": 0.24},
        {"kind": "tulip", "pos": [-0.21,  0.34,  0.52], "scale": 1.12, "param":  0.60, "roll": 0.20, "r_clear": 0.17, "pal": 1},
        {"kind": "tulip", "pos": [ 0.03,  0.14,  0.54], "scale": 1.08, "param":  0.20, "roll": 0.85, "r_clear": 0.16, "pal": 0},
        {"kind": "lily",  "pos": [-0.31,  0.65,  0.35], "scale": 1.10, "param":  0.14, "roll": 0.72, "r_clear": 0.23},
        {"kind": "lily",  "pos": [ 0.39,  0.18,  0.36], "scale": 1.08, "param": -0.10, "roll": 1.10, "r_clear": 0.23},

        # --- Capa 2: Anillo medio (Z: +0.10 a +0.42) ---
        {"kind": "tulip", "pos": [-0.02,  0.74,  0.25], "scale": 1.10, "param":  0.52, "roll": 0.40, "r_clear": 0.17, "pal": 2},
        {"kind": "tulip", "pos": [ 0.36,  0.62,  0.24], "scale": 1.06, "param":  0.22, "roll": 1.25, "r_clear": 0.16, "pal": 3},
        {"kind": "lily",  "pos": [ 0.59,  0.40,  0.12], "scale": 1.08, "param":  0.08, "roll": 0.45, "r_clear": 0.23},
        {"kind": "tulip", "pos": [ 0.23,  0.01,  0.42], "scale": 1.06, "param":  0.54, "roll": 0.60, "r_clear": 0.16, "pal": 1},
        {"kind": "lily",  "pos": [-0.15, -0.06,  0.38], "scale": 1.05, "param": -0.12, "roll": 0.95, "r_clear": 0.23},
        {"kind": "tulip", "pos": [-0.51,  0.36,  0.24], "scale": 1.08, "param":  0.48, "roll": 0.15, "r_clear": 0.17, "pal": 1},
        {"kind": "tulip", "pos": [-0.40,  0.08,  0.34], "scale": 1.06, "param":  0.20, "roll": 1.05, "r_clear": 0.16, "pal": 0},

        # --- Capa 3: Corona superior y halo lateral (Z: -0.18 a +0.02) ---
        {"kind": "lily",  "pos": [ 0.20,  0.89,  0.00], "scale": 1.10, "param":  0.05, "roll": 0.12, "r_clear": 0.23},
        {"kind": "tulip", "pos": [-0.27,  0.88, -0.04], "scale": 1.06, "param":  0.24, "roll": 0.70, "r_clear": 0.16, "pal": 3},
        {"kind": "tulip", "pos": [-0.71,  0.52, -0.06], "scale": 1.04, "param":  0.52, "roll": 0.35, "r_clear": 0.16, "pal": 1},
        {"kind": "lily",  "pos": [-0.63,  0.15, -0.02], "scale": 1.06, "param":  0.12, "roll": 0.85, "r_clear": 0.23},
        {"kind": "tulip", "pos": [ 0.71,  0.58, -0.06], "scale": 1.04, "param":  0.22, "roll": 1.15, "r_clear": 0.16, "pal": 0},
        {"kind": "tulip", "pos": [ 0.65,  0.11,  0.00], "scale": 1.04, "param":  0.50, "roll": 0.50, "r_clear": 0.16, "pal": 1},
        {"kind": "lily",  "pos": [ 0.51,  0.80, -0.14], "scale": 1.06, "param": -0.06, "roll": 0.65, "r_clear": 0.23},
        {"kind": "lily",  "pos": [-0.52,  0.77, -0.14], "scale": 1.04, "param":  0.10, "roll": 1.25, "r_clear": 0.23},

        # --- Capa 4: Faldón inferior del ramo buchón ---
        {"kind": "tulip", "pos": [-0.36, -0.14,  0.18], "scale": 1.02, "param":  0.24, "roll": 0.45, "r_clear": 0.16, "pal": 2},
        {"kind": "tulip", "pos": [ 0.39, -0.13,  0.18], "scale": 1.02, "param":  0.55, "roll": 0.90, "r_clear": 0.16, "pal": 1},

        # --- Capullos de lirio ---
        {"kind": "bud",   "pos": [-0.02,  1.01, -0.10], "scale": 1.06, "param":  0.00, "roll": 0.30, "r_clear": 0.12},
        {"kind": "bud",   "pos": [ 0.75,  0.34, -0.16], "scale": 1.02, "param":  0.00, "roll": 0.80, "r_clear": 0.12},
        {"kind": "bud",   "pos": [-0.74,  0.34, -0.14], "scale": 1.02, "param":  0.00, "roll": 1.40, "r_clear": 0.12},
        {"kind": "bud",   "pos": [-0.18,  0.97, -0.18], "scale": 1.00, "param":  0.00, "roll": 0.55, "r_clear": 0.12},
    ]

    positions = np.array([s["pos"] for s in specs], dtype=np.float64)
    radii = np.array([s["r_clear"] for s in specs], dtype=np.float64)
    anchors = positions.copy()

    for _ in range(70):
        delta = positions[:, None, :] - positions[None, :, :]
        dist = np.linalg.norm(delta, axis=-1)
        min_d = radii[:, None] + radii[None, :]
        np.fill_diagonal(dist, 999.0)
        overlap = np.maximum(0.0, min_d - dist)
        push_dir = delta / np.where(dist[..., None] > 1e-6, dist[..., None], 1.0)
        push_vec = np.sum(push_dir * overlap[..., None], axis=1)
        push_vec[:, 2] *= 0.45
        positions += 0.28 * push_vec + 0.04 * (anchors - positions)

    for i, s in enumerate(specs):
        s["pos"] = positions[i]
    return specs


def build_connections(col: BotanicalCollector) -> None:
    """Genera líneas luminosas sutiles estilo Point-Lines sin tapar las flores."""
    rng = col.rng
    samples = col.surf_samples
    if len(samples) < 20:
        return

    coords = np.array([s[0] for s in samples], dtype=np.float64)
    colors = np.array([s[1] for s in samples], dtype=np.float64)
    sways = np.array([s[2] for s in samples], dtype=np.float64)
    n = len(coords)

    # 1. Trazos horizontales suaves
    count_h = 0
    attempts = 0
    while count_h < 1200 and attempts < 22000:
        attempts += 1
        i = int(rng.integers(0, n))
        j = int(rng.integers(0, n))
        if i == j:
            continue
        dp = coords[j] - coords[i]
        dy = abs(float(dp[1]))
        dx = abs(float(dp[0]))
        dz = abs(float(dp[2]))
        if dy < 0.05 and 0.18 < dx < 1.35 and dz < 0.45:
            c_line = mix_color(0.5 * (colors[i] + colors[j]), np.array([255.0, 238.0, 246.0]), 0.72)
            alpha = 0.045 + 0.065 * (1.0 - min(1.0, dx / 1.4))
            col.add_conn(coords[i], coords[j], c_line, alpha, sways[i], sways[j])
            count_h += 1

    # 2. Trazos orgánicos cercanos
    count_s = 0
    attempts = 0
    while count_s < 550 and attempts < 14000:
        attempts += 1
        i = int(rng.integers(0, n))
        j = int(rng.integers(0, n))
        if i == j:
            continue
        dist = float(np.linalg.norm(coords[j] - coords[i]))
        if 0.06 < dist < 0.24:
            c_line = mix_color(0.5 * (colors[i] + colors[j]), np.array([255.0, 224.0, 238.0]), 0.60)
            alpha = 0.05 + 0.06 * (1.0 - dist / 0.24)
            col.add_conn(coords[i], coords[j], c_line, alpha, sways[i], sways[j])
            count_s += 1


def generate_all(output_path: Path) -> dict:
    """Genera la geometría completa del ramo y la exporta en `flores_data.json`."""
    col = BotanicalCollector(seed=202612)
    specs = build_bouquet_specs()

    dome_origin = np.array([0.0, 0.20, -0.48], dtype=np.float64)
    waist_center = np.array([0.0, -0.95, -0.10], dtype=np.float64)
    counts = {"lilies": 0, "tulips": 0, "lily_buds": 0}

    for idx, spec in enumerate(specs):
        pos = np.asarray(spec["pos"], dtype=np.float64)
        radial_dir = normalize(pos - dome_origin)
        flower_dir = normalize(0.84 * radial_dir + 0.16 * np.array([0.0, 0.15, 1.0]))

        if spec["kind"] == "lily":
            lily_idx = counts["lilies"]
            counts["lilies"] += 1
            attach = build_lily(col, pos, flower_dir, spec["scale"], spec["roll"], spec["param"], lily_idx)
            stem_r = 0.011 * spec["scale"]
        elif spec["kind"] == "tulip":
            counts["tulips"] += 1
            attach = build_tulip(col, pos, flower_dir, spec["scale"], spec["roll"], spec["param"], spec["pal"])
            stem_r = 0.010 * spec["scale"]
        else:
            counts["lily_buds"] += 1
            attach = build_lily_bud(col, pos, flower_dir, spec["scale"], spec["roll"])
            stem_r = 0.0085 * spec["scale"]

        waist_pt = waist_center + np.array([pos[0] * 0.14, 0.0, pos[2] * 0.14])
        bottom_pt = np.array([pos[0] * 0.24, -1.28 - (idx % 3) * 0.03, -0.14 + pos[2] * 0.16])
        build_stem(col, attach, flower_dir, waist_pt, bottom_pt, stem_r)

    # Hojas frondosas en la cintura del ramo buchón
    n_leaves = 14
    for i in range(n_leaves):
        ang = (2.0 * math.pi * i / n_leaves) + 0.14
        ring_z = 0.18 if i % 2 == 0 else -0.10
        origin = np.array([0.13 * math.cos(ang), -0.46 + (i % 3) * 0.12, -0.05 + ring_z * 0.45])
        leaf_dir = normalize(np.array([0.82 * math.cos(ang), 0.56 + (i % 2) * 0.16, 0.36 * math.sin(ang) + 0.22]))
        l_len = 0.36 + 0.08 * ((i * 7) % 3) / 2.0
        l_wid = 0.058 + 0.014 * (i % 2)
        build_leaf_mesh(col, origin, leaf_dir, l_len, l_wid, roll=ang * 0.5, sway_base=0.12)

    build_connections(col)

    verts_arr = np.array(col.mesh_verts, dtype=np.float64)
    xyz = verts_arr[:, :3]
    b_min = xyz.min(axis=0)
    b_max = xyz.max(axis=0)
    b_center = 0.5 * (b_min + b_max)
    b_radius = float(np.max(np.linalg.norm(xyz - b_center, axis=1)))

    payload = {
        "meta": {
            "version": "2.0",
            "bouquet_style": "buchon",
            "counts": {
                "lilies": counts["lilies"],
                "tulips": counts["tulips"],
                "lily_buds": counts["lily_buds"],
                "mesh_vertices": len(col.mesh_verts),
                "mesh_triangles": len(col.mesh_indices) // 3,
                "points": len(col.pts),
                "hair_segments": len(col.hairs) // 2,
                "connection_segments": len(col.conns) // 2,
            },
            "bounds": {
                "min": [round(float(v), 4) for v in b_min],
                "max": [round(float(v), 4) for v in b_max],
                "center": [round(float(v), 4) for v in b_center],
                "radius": round(b_radius, 4),
            },
        },
        "mesh": {
            "stride": 11,
            "layout": ["x", "y", "z", "nx", "ny", "nz", "u", "v", "partType", "variant", "sway"],
            "vertices": [val for row in col.mesh_verts for val in row],
            "indices": col.mesh_indices,
        },
        "points": {
            "stride": 11,
            "layout": ["x", "y", "z", "r", "g", "b", "nx", "ny", "nz", "size", "sway"],
            "data": [val for row in col.pts for val in row],
        },
        "hairs": {
            "stride": 9,
            "layout": ["x", "y", "z", "r", "g", "b", "alpha", "sway", "tip"],
            "data": [val for row in col.hairs for val in row],
        },
        "connections": {
            "stride": 8,
            "layout": ["x", "y", "z", "r", "g", "b", "alpha", "sway"],
            "data": [val for row in col.conns for val in row],
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))

    return payload["meta"]


if __name__ == "__main__":
    out_file = Path(__file__).resolve().parent / "flores_data.json"
    print("Generando geometría botánica 3D híbrida (malla + Point-Lines)...")
    meta = generate_all(out_file)
    size_mb = out_file.stat().st_size / (1024 * 1024)
    print(f"Archivo generado: {out_file.name} ({size_mb:.2f} MB)")
    print("Resumen:", json.dumps(meta, indent=2, ensure_ascii=False))

"""
Stage 6A (Project #1 / Repo #5) — Photorealistic 60.0-Second (1,440-Frame @ 24 fps)
Native 1920x1080 Blender 5.2 Cycles OptiX 3D Digital Twin Renderer:
`fr3-airan-neural-mimo-simulink-aup-zu3`

Photorealistic Engineering Detail:
  - True world-space procedural Downtown Austin illuminated office-window glass towers &
    architectural concrete facades reflecting in wet Congress Ave PBR asphalt.
  - Smooth-shaded & beveled 8-port Rogers RO4350B 12.80 GHz dual-polarized (`+/-45 deg`)
    patch array on an animated 3-axis CUDA-AD motorized O-RU gimbal.
  - Realistic multi-part Autonomous 6G V2X Shuttles (wheels, cabin glass, headlights,
    taillights, roof LiDAR & 12.8 GHz dual-pol radome) + Articulated Carbon-Fiber Canted
    6G XR Field-Test Terminals (eliminating toy primitive silhouettes).
  - Detailed Real Digital AUP-ZU3 (`XCZU3EG`) PCB Digital Twin (solder-mask PCB, DDR4
    packages, USB-JTAG/UART/SMA connectors, SMD decoupling banks, cutaway heatsink
    exposing the crisp 15x24 = 360 `DSP48E2` silicon die grid with 240 active amber-gold
    DSP tiles = 66.7%, 128-bit `AXI_DMA` trace buses, and 4 Bank-65 green user LEDs).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
import mathutils

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SIO_DIR = ROOT / "02_sionna_airan"
MESH_DIR = SIO_DIR / "scene" / "meshes"


def parse_cli_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=1440)
    ap.add_argument("--samples", type=int, default=18)
    ap.add_argument("--single", type=int, default=0)
    return ap.parse_args(argv)


def configure_rtx_optix_only(samples: int) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"

    prefs = bpy.context.preferences
    prefs.system.memory_cache_limit = 512
    cprefs = prefs.addons["cycles"].preferences
    cprefs.compute_device_type = "OPTIX"
    cprefs.get_devices()

    optix_found = False
    for dev in cprefs.devices:
        if dev.type == "OPTIX" and ("NVIDIA" in dev.name.upper() or "RTX" in dev.name.upper()):
            dev.use = True
            optix_found = True
            print(f"[Cycles-OptiX] ENABLED GPU ONLY: {dev.name} ({dev.type})", flush=True)
        else:
            dev.use = False

    if not optix_found:
        raise RuntimeError("NVIDIA OptiX GPU not found! Refusing CPU fallback.")

    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.05
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.cycles.transparent_max_bounces = 2
    scene.cycles.use_auto_tile = False

    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.fps = 24
    scene.render.use_persistent_data = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = -0.10


def smooth_and_bevel(obj: bpy.types.Object, bevel_width: float = 0.0, segments: int = 2) -> None:
    if obj.type == "MESH":
        for poly in obj.data.polygons:
            poly.use_smooth = True
        if bevel_width > 0.0:
            bev = obj.modifiers.new(name="Bevel", type="BEVEL")
            bev.width = bevel_width
            bev.segments = segments
            bev.limit_method = "ANGLE"


def make_pbr_mat(
    name: str,
    base_color: tuple[float, float, float, float],
    roughness: float = 0.45,
    metallic: float = 0.0,
    emission_color: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if emission_color is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = emission_color
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def make_asphalt_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new(name="AustinWetAsphalt")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tc = nt.nodes.new("ShaderNodeTexCoord")

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 1.65
    noise.inputs["Detail"].default_value = 10.0
    noise.inputs["Roughness"].default_value = 0.62

    grain = nt.nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 32.0
    grain.inputs["Detail"].default_value = 6.0

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.36
    ramp.color_ramp.elements[0].color = (0.09, 0.09, 0.10, 1.0)  # damp specular patches
    ramp.color_ramp.elements[1].position = 0.70
    ramp.color_ramp.elements[1].color = (0.48, 0.48, 0.50, 1.0)  # dry aggregate asphalt

    c_ramp = nt.nodes.new("ShaderNodeValToRGB")
    c_ramp.color_ramp.elements[0].color = (0.028, 0.030, 0.035, 1.0)
    c_ramp.color_ramp.elements[1].color = (0.062, 0.065, 0.072, 1.0)

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.11

    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], grain.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(noise.outputs["Fac"], c_ramp.inputs["Fac"])
    nt.links.new(grain.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(c_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_lit_building_concrete_mat() -> bpy.types.Material:
    """World-space architectural facade with warm 2900K lit interior office windows & mullions."""
    mat = bpy.data.materials.new(name="AustinLitFacadeConcrete")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.28, 0.28, 0.32)  # ~3.5 m floor-to-floor architectural grid!

    # 3D Tri-Planar Horizontal Story Slabs (Z) x Vertical Window Mullions (X+Y) so vertical walls show true multi-story office floors!
    wave_xy = nt.nodes.new("ShaderNodeTexWave")
    wave_xy.wave_type = "BANDS"
    wave_xy.bands_direction = "DIAGONAL"
    wave_xy.wave_profile = "SIN"
    wave_xy.inputs["Scale"].default_value = 2.2
    wave_xy.inputs["Distortion"].default_value = 0.0

    wave_z = nt.nodes.new("ShaderNodeTexWave")
    wave_z.wave_type = "BANDS"
    wave_z.bands_direction = "Z"
    wave_z.wave_profile = "SIN"
    wave_z.inputs["Scale"].default_value = 1.65
    wave_z.inputs["Distortion"].default_value = 0.0

    win_mul = nt.nodes.new("ShaderNodeMath")
    win_mul.operation = "MULTIPLY"

    col_ramp = nt.nodes.new("ShaderNodeValToRGB")
    col_ramp.color_ramp.elements[0].position = 0.30
    col_ramp.color_ramp.elements[0].color = (0.22, 0.21, 0.20, 1.0)  # Concrete spandrels & mullions
    col_ramp.color_ramp.elements[1].position = 0.62
    col_ramp.color_ramp.elements[1].color = (1.0, 0.78, 0.46, 1.0)   # Warm lit office interiors

    em_ramp = nt.nodes.new("ShaderNodeValToRGB")
    em_ramp.color_ramp.elements[0].position = 0.48
    em_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    em_ramp.color_ramp.elements[1].position = 0.72
    em_ramp.color_ramp.elements[1].color = (1.0, 0.76, 0.44, 1.0)

    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], wave_xy.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], wave_z.inputs["Vector"])
    nt.links.new(wave_xy.outputs["Fac"], win_mul.inputs[0])
    nt.links.new(wave_z.outputs["Fac"],  win_mul.inputs[1])
    nt.links.new(win_mul.outputs["Value"], col_ramp.inputs["Fac"])
    nt.links.new(win_mul.outputs["Value"], em_ramp.inputs["Fac"])
    nt.links.new(col_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(em_ramp.outputs["Color"],  bsdf.inputs["Emission Color"])
    bsdf.inputs["Roughness"].default_value = 0.34
    bsdf.inputs["Emission Strength"].default_value = 1.25
    return mat


def make_glass_tower_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new(name="AustinCurtainGlassTower")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.34, 0.34, 0.30)

    w_xy = nt.nodes.new("ShaderNodeTexWave")
    w_xy.wave_type = "BANDS"
    w_xy.bands_direction = "DIAGONAL"
    w_xy.inputs["Scale"].default_value = 2.6

    w_z = nt.nodes.new("ShaderNodeTexWave")
    w_z.wave_type = "BANDS"
    w_z.bands_direction = "Z"
    w_z.inputs["Scale"].default_value = 1.8

    g_mul = nt.nodes.new("ShaderNodeMath")
    g_mul.operation = "MULTIPLY"

    g_ramp = nt.nodes.new("ShaderNodeValToRGB")
    g_ramp.color_ramp.elements[0].position = 0.25
    g_ramp.color_ramp.elements[0].color = (0.06, 0.13, 0.21, 1.0)
    g_ramp.color_ramp.elements[1].position = 0.72
    g_ramp.color_ramp.elements[1].color = (0.52, 0.78, 0.98, 1.0)

    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], w_xy.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], w_z.inputs["Vector"])
    nt.links.new(w_xy.outputs["Fac"], g_mul.inputs[0])
    nt.links.new(w_z.outputs["Fac"],  g_mul.inputs[1])
    nt.links.new(g_mul.outputs["Value"], g_ramp.inputs["Fac"])
    nt.links.new(g_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(g_ramp.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Metallic"].default_value = 0.80
    bsdf.inputs["Roughness"].default_value = 0.06
    bsdf.inputs["Emission Strength"].default_value = 0.65
    return mat


def setup_golden_dusk_world() -> None:
    world = bpy.data.worlds.new("AustinGoldenDusk")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    bg = nt.nodes.new("ShaderNodeBackground")
    sky = nt.nodes.new("ShaderNodeTexSky")
    try:
        sky.sky_type = "MULTIPLE_SCATTERING"
    except Exception:
        sky.sky_type = "SINGLE_SCATTERING"
    sky.sun_elevation = math.radians(7.5)
    sky.sun_rotation = math.radians(128.0)
    bg.inputs["Strength"].default_value = 0.62

    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    bpy.ops.object.light_add(type="SUN", location=(20.0, 90.0, 60.0))
    sun = bpy.context.active_object
    sun.name = "KeySun_GoldenHour"
    sun.data.energy = 2.9
    sun.data.color = (1.0, 0.84, 0.66)
    sun.data.angle = math.radians(1.4)
    sun.rotation_euler = (math.radians(76.0), math.radians(12.0), math.radians(128.0))


def import_ply_mesh(ply_path: Path, name: str, mat: bpy.types.Material) -> bpy.types.Object:
    bpy.ops.wm.ply_import(filepath=str(ply_path))
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return obj


def add_streetlamps_and_road_markings() -> None:
    mat_pole = make_pbr_mat("LampPoleSteel", (0.14, 0.15, 0.17, 1.0), roughness=0.30, metallic=0.90)
    mat_bulb = make_pbr_mat("WarmLEDLamp", (1.0, 0.88, 0.68, 1.0), roughness=0.2, emission_color=(1.0, 0.84, 0.58, 1.0), emission_strength=10.0)
    mat_line = make_pbr_mat("RoadStripePaint", (0.86, 0.70, 0.16, 1.0), roughness=0.50)
    mat_curb = make_pbr_mat("SidewalkCurb", (0.24, 0.24, 0.25, 1.0), roughness=0.68)

    u_bore = mathutils.Vector((-0.2980, -0.9546, 0.0)).normalized()
    u_perp = mathutils.Vector((0.9546, -0.2980, 0.0)).normalized()
    yaw_z = math.atan2(u_bore.y, u_bore.x) - math.pi / 2.0
    origin = mathutils.Vector((-6.6, 74.0, 0.02))

    # Realistic raised concrete sidewalks flanking Congress Ave roadway
    for side in (-1.0, 1.0):
        sw_c = origin + u_bore * 18.0 + u_perp * (side * 8.4)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(sw_c.x, sw_c.y, 0.07))
        sw = bpy.context.active_object
        sw.scale = (3.2, 44.0, 0.14)
        sw.rotation_euler = (0.0, 0.0, yaw_z)
        sw.data.materials.append(mat_curb)
        smooth_and_bevel(sw, 0.02, 2)

    for d_idx in range(14):
        c_pt = origin + u_bore * (d_idx * 3.1)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(c_pt.x, c_pt.y, 0.015))
        stripe = bpy.context.active_object
        stripe.scale = (0.13, 1.30, 0.012)
        stripe.rotation_euler = (0.0, 0.0, yaw_z)
        stripe.data.materials.append(mat_line)

    for k in range(5):
        for side in (-1.0, 1.0):
            base = origin + u_bore * (k * 9.2 + 2.5) + u_perp * (side * 6.9)
            bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.075, depth=5.2, location=(base.x, base.y, 2.6))
            pole = bpy.context.active_object
            pole.data.materials.append(mat_pole)
            smooth_and_bevel(pole)

            arm_c = base + u_perp * (-side * 0.55)
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(arm_c.x, arm_c.y, 5.18))
            arm = bpy.context.active_object
            arm.scale = (1.15, 0.07, 0.06)
            arm.rotation_euler = (0.0, 0.0, yaw_z)
            arm.data.materials.append(mat_pole)
            smooth_and_bevel(arm, 0.01)

            arm_tip = base + u_perp * (-side * 1.05)
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(arm_tip.x, arm_tip.y, 5.12))
            lum = bpy.context.active_object
            lum.scale = (0.36, 0.18, 0.06)
            lum.rotation_euler = (0.0, 0.0, yaw_z)
            lum.data.materials.append(mat_bulb)

            bpy.ops.object.light_add(type="POINT", location=(arm_tip.x, arm_tip.y, 4.92))
            pt = bpy.context.active_object
            pt.data.energy = 210.0
            pt.data.color = (1.0, 0.83, 0.60)
            pt.data.shadow_soft_size = 0.35


def build_dualpol_8port_bs_and_aup_zu3_cabinet(bs_pos: list[float], traj_rows: list[dict]) -> None:
    bx, by, bz = bs_pos
    mat_mast   = make_pbr_mat("ORU_SteelMast", (0.15, 0.17, 0.20, 1.0), roughness=0.28, metallic=0.92)
    mat_rogers = make_pbr_mat("Rogers_RO4350B", (0.83, 0.80, 0.71, 1.0), roughness=0.40, metallic=0.0)
    mat_copper = make_pbr_mat("Copper35um", (0.86, 0.49, 0.22, 1.0), roughness=0.22, metallic=0.96)
    mat_gold   = make_pbr_mat("SMA_Gold", (0.95, 0.76, 0.24, 1.0), roughness=0.18, metallic=0.98)
    mat_frame  = make_pbr_mat("ORU_Housing", (0.08, 0.10, 0.13, 1.0), roughness=0.32, metallic=0.84)

    # Smooth high-segment smart-pole mast + mounting collar
    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.13, depth=bz + 0.5, location=(bx + 0.30, by + 0.30, (bz + 0.5) / 2.0))
    mast = bpy.context.active_object
    mast.data.materials.append(mat_mast)
    smooth_and_bevel(mast)

    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(bx, by, bz))
    gimbal = bpy.context.active_object
    gimbal.name = "ORU_DualPol_8Port_Gimbal"

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
    chassis = bpy.context.active_object
    chassis.scale = (0.12, 1.06, 0.44)
    chassis.data.materials.append(mat_frame)
    smooth_and_bevel(chassis, 0.014, 3)
    chassis.parent = gimbal

    # Rear cooling fins on O-RU radio unit
    for f_i in range(9):
        fy = (f_i - 4) * 0.11
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.075, fy, 0.0))
        fin = bpy.context.active_object
        fin.scale = (0.04, 0.015, 0.40)
        fin.data.materials.append(mat_mast)
        fin.parent = gimbal

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.068, 0.0, 0.0))
    sub = bpy.context.active_object
    sub.scale = (0.016, 0.94, 0.34)
    sub.data.materials.append(mat_rogers)
    smooth_and_bevel(sub, 0.004, 2)
    sub.parent = gimbal

    mat_pola_glow = make_pbr_mat("PolA_FeedGlow", (0.05, 0.82, 1.0, 1.0), roughness=0.2, emission_color=(0.05, 0.82, 1.0, 1.0), emission_strength=3.2)
    mat_polb_glow = make_pbr_mat("PolB_FeedGlow", (1.0, 0.46, 0.06, 1.0), roughness=0.2, emission_color=(1.0, 0.44, 0.05, 1.0), emission_strength=3.2)

    for m in range(4):
        yc = (m - 1.5) * 0.215
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.080, yc, 0.0))
        patch = bpy.context.active_object
        patch.scale = (0.006, 0.132, 0.132)
        patch.rotation_euler = (math.radians(45.0), 0.0, 0.0)
        patch.data.materials.append(mat_copper)
        patch.parent = gimbal

        for p_off_y, p_off_z, p_mat in [(0.036, 0.036, mat_pola_glow), (-0.036, 0.036, mat_polb_glow)]:
            bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.011, depth=0.045, location=(0.072, yc + p_off_y, p_off_z))
            pin = bpy.context.active_object
            pin.rotation_euler = (0.0, math.radians(90.0), 0.0)
            pin.data.materials.append(mat_gold)
            smooth_and_bevel(pin)
            pin.parent = gimbal

            bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12, radius=0.012, location=(0.088, yc + p_off_y, p_off_z))
            tip = bpy.context.active_object
            tip.data.materials.append(p_mat)
            smooth_and_bevel(tip)
            tip.parent = gimbal

    # Keyframe actual 24-step CUDA AD orientation trajectory
    r0 = traj_rows[0]
    best_r = max(traj_rows, key=lambda r: float(r["logdet_sum_capacity_bpshz"]))

    def set_gimbal_kf(frame_i: int, yaw_d: float, pitch_d: float, roll_d: float) -> None:
        gimbal.rotation_euler = (math.radians(roll_d), math.radians(pitch_d), math.radians(yaw_d))
        gimbal.keyframe_insert(data_path="rotation_euler", frame=frame_i)

    set_gimbal_kf(1,   float(r0["yaw_deg"]), float(r0["pitch_deg"]), float(r0["slant_roll_deg"]))
    set_gimbal_kf(250, float(r0["yaw_deg"]), float(r0["pitch_deg"]), float(r0["slant_roll_deg"]))
    for idx, row in enumerate(traj_rows):
        set_gimbal_kf(255 + idx * 8, float(row["yaw_deg"]), float(row["pitch_deg"]), float(row["slant_roll_deg"]))
    set_gimbal_kf(460,  float(best_r["yaw_deg"]), float(best_r["pitch_deg"]), float(best_r["slant_roll_deg"]))
    set_gimbal_kf(1440, float(best_r["yaw_deg"]), float(best_r["pitch_deg"]), float(best_r["slant_roll_deg"]))

    # ---- Photorealistic Real Digital AUP-ZU3 O-DU Edge Compute Board ----
    cab_loc = mathutils.Vector((bx - 0.18, by - 0.55, 1.32))
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=cab_loc)
    zu3_anchor = bpy.context.active_object
    zu3_anchor.name = "AUP_ZU3_Board_Anchor"
    zu3_anchor.rotation_euler = (math.radians(26.0), 0.0, math.radians(-18.0))

    mat_pcb     = make_pbr_mat("AUP_ZU3_EmeraldDarkPCB", (0.010, 0.032, 0.020, 1.0), roughness=0.44, metallic=0.10)
    mat_ic_blk  = make_pbr_mat("DDR4_EpoxyPkg", (0.025, 0.027, 0.030, 1.0), roughness=0.36, metallic=0.12)
    mat_pkg     = make_pbr_mat("XCZU3EG_Substrate", (0.14, 0.17, 0.20, 1.0), roughness=0.28, metallic=0.85)
    mat_dsp_on  = make_pbr_mat("DSP48E2_Active240", (1.0, 0.42, 0.04, 1.0), roughness=0.20, emission_color=(1.0, 0.40, 0.03, 1.0), emission_strength=2.6)
    mat_dsp_off = make_pbr_mat("DSP48E2_Idle120", (0.05, 0.11, 0.18, 1.0), roughness=0.32, metallic=0.65)
    mat_dma_bus = make_pbr_mat("AXI_DMA_128b_Bus", (0.04, 0.78, 1.0, 1.0), roughness=0.18, emission_color=(0.04, 0.78, 1.0, 1.0), emission_strength=2.9)
    mat_led_grn = make_pbr_mat("ZU3_PL_LED_Green", (0.08, 1.0, 0.22, 1.0), roughness=0.18, emission_color=(0.08, 1.0, 0.22, 1.0), emission_strength=4.5)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cab_loc.x, cab_loc.y, 0.60))
    ped = bpy.context.active_object
    ped.scale = (0.74, 0.58, 1.20)
    ped.data.materials.append(mat_frame)
    smooth_and_bevel(ped, 0.018, 3)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
    pcb = bpy.context.active_object
    pcb.scale = (0.60, 0.44, 0.020)
    pcb.data.materials.append(mat_pcb)
    smooth_and_bevel(pcb, 0.004, 2)
    pcb.parent = zu3_anchor

    # Brass corner standoffs, 2x DDR4 DRAM packages, USB-JTAG/UART shielded ports, & PMOD headers
    for sx in (-0.27, 0.27):
        for sy in (-0.19, 0.19):
            bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.012, depth=0.028, location=(sx, sy, 0.005))
            st = bpy.context.active_object
            st.data.materials.append(mat_gold)
            smooth_and_bevel(st)
            st.parent = zu3_anchor

    for dy in (-0.065, +0.065):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.19, dy, 0.016))
        ddr = bpy.context.active_object
        ddr.scale = (0.065, 0.092, 0.012)
        ddr.data.materials.append(mat_ic_blk)
        smooth_and_bevel(ddr, 0.002, 2)
        ddr.parent = zu3_anchor

    for ux in (-0.14, -0.05, +0.05):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(ux, 0.19, 0.024))
        usb = bpy.context.active_object
        usb.scale = (0.052, 0.055, 0.026)
        usb.data.materials.append(mat_mast)
        smooth_and_bevel(usb, 0.003, 2)
        usb.parent = zu3_anchor

    # XCZU3EG BGA Substrate + Crisp 15x24 = 360 DSP48E2 Die Floorplan (240 Amber Active / 120 Blue Idle!)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.02, 0.0, 0.018))
    bga = bpy.context.active_object
    bga.scale = (0.21, 0.21, 0.014)
    bga.data.materials.append(mat_pkg)
    smooth_and_bevel(bga, 0.003, 2)
    bga.parent = zu3_anchor

    # Batched 2-Mesh Silicon Floorplan (264 Active DSP48E2 Tiles = 73.33% in 1 Mesh + 96 Idle DSP48E2 Tiles in 1 Mesh!)
    bm_on  = bmesh.new()
    bm_off = bmesh.new()
    s_mat = mathutils.Matrix.Diagonal((0.0050, 0.0072, 0.0045, 1.0))
    dsp_k = 0
    for c_i in range(24):
        for r_i in range(15):
            gx = 0.02 - 0.084 + c_i * 0.0073
            gy = -0.072 + r_i * 0.0102
            xf = mathutils.Matrix.Translation((gx, gy, 0.028)) @ s_mat
            bmesh.ops.create_cube(bm_on if dsp_k < 264 else bm_off, size=1.0, matrix=xf)
            dsp_k += 1

    for bm_src, m_name, m_mat in [
        (bm_on,  "DSP48E2_Active240_Grid", mat_dsp_on),
        (bm_off, "DSP48E2_Idle120_Grid",   mat_dsp_off),
    ]:
        m_data = bpy.data.meshes.new(m_name)
        bm_src.to_mesh(m_data)
        bm_src.free()
        m_obj = bpy.data.objects.new(m_name, m_data)
        bpy.context.collection.objects.link(m_obj)
        m_obj.data.materials.append(m_mat)
        m_obj.parent = zu3_anchor

    # 128-bit AXI_DMA MM2S and S2MM Copper Differential Trace Buses
    for x_bus in (-0.11, +0.16):
        for lane in range(4):
            ly = -0.036 + lane * 0.024
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x_bus, ly, 0.013))
            tr = bpy.context.active_object
            tr.scale = (0.085, 0.0055, 0.003)
            tr.data.materials.append(mat_dma_bus)
            tr.parent = zu3_anchor

    for led_i in range(4):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.17 + led_i * 0.024, -0.155, 0.015))
        ld = bpy.context.active_object
        ld.scale = (0.012, 0.009, 0.007)
        ld.data.materials.append(mat_led_grn)
        ld.parent = zu3_anchor


def build_4_mobile_users_and_dualpol_beams(bs_pos: list[float], ue_positions: list[list[float]]) -> None:
    bx, by, bz = bs_pos
    bs_v = mathutils.Vector((bx, by, bz))

    ue_specs = [
        ("UE1_V2X_Shuttle_PolA", (0.05, 0.82, 1.00, 1.0), True,  +1.0),
        ("UE2_Canted_XR_PolB",   (1.00, 0.45, 0.05, 1.0), False, -1.0),
        ("UE3_Auton_Pod_PolA",   (0.08, 0.92, 0.48, 1.0), True,  +1.0),
        ("UE4_Canted_XR_PolB",   (0.95, 0.20, 0.76, 1.0), False, -1.0),
    ]
    mat_body   = make_pbr_mat("AutonShuttlePaint", (0.14, 0.17, 0.21, 1.0), roughness=0.20, metallic=0.82)
    mat_glass  = make_pbr_mat("AutonTintedGlass", (0.03, 0.05, 0.08, 1.0), roughness=0.05, metallic=0.72)
    mat_tire   = make_pbr_mat("RubberTire", (0.03, 0.03, 0.035, 1.0), roughness=0.72, metallic=0.0)
    mat_rim    = make_pbr_mat("AlloyWheelRim", (0.68, 0.71, 0.75, 1.0), roughness=0.22, metallic=0.92)
    mat_headlt = make_pbr_mat("LEDHeadlight", (1.0, 0.96, 0.88, 1.0), roughness=0.1, emission_color=(1.0, 0.96, 0.88, 1.0), emission_strength=6.5)

    u_bore = mathutils.Vector((-0.2980, -0.9546, 0.0)).normalized()
    yaw_rd = math.atan2(u_bore.y, u_bore.x)

    for idx, (upos, (uname, col_rgba, is_vehicle, pol_sign)) in enumerate(zip(ue_positions, ue_specs)):
        ux, uy, uz = upos
        bpy.ops.object.empty_add(type="PLAIN_AXES", location=(ux, uy, 0.0))
        anc = bpy.context.active_object
        anc.name = uname
        anc.rotation_euler = (0.0, 0.0, yaw_rd)

        mat_glow = make_pbr_mat(f"Glow_{uname}", col_rgba, roughness=0.18, emission_color=col_rgba, emission_strength=3.8)

        if is_vehicle:
            # Detailed Autonomous 6G V2X Mobility Shuttle (Zoox/Waymo-style beveled hull + wheels + LiDAR + headlights!)
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.62))
            hull = bpy.context.active_object
            hull.scale = (3.45, 1.58, 0.72)
            hull.data.materials.append(mat_body)
            smooth_and_bevel(hull, 0.14, 4)
            hull.parent = anc

            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.05, 0.0, 1.24))
            cabin = bpy.context.active_object
            cabin.scale = (2.35, 1.42, 0.62)
            cabin.data.materials.append(mat_glass)
            smooth_and_bevel(cabin, 0.12, 4)
            cabin.parent = anc

            # 4 Rubber Tires + Brushed Alloy Rims
            for wx in (-1.12, +1.12):
                for wy in (-0.78, +0.78):
                    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.33, depth=0.22, location=(wx, wy, 0.33))
                    wh = bpy.context.active_object
                    wh.rotation_euler = (math.radians(90.0), 0.0, 0.0)
                    wh.data.materials.append(mat_tire)
                    smooth_and_bevel(wh, 0.02, 2)
                    wh.parent = anc

                    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.20, depth=0.24, location=(wx, wy, 0.33))
                    rm = bpy.context.active_object
                    rm.rotation_euler = (math.radians(90.0), 0.0, 0.0)
                    rm.data.materials.append(mat_rim)
                    smooth_and_bevel(rm)
                    rm.parent = anc

            # Front LED headlight strip
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(1.73, 0.0, 0.66))
            hl = bpy.context.active_object
            hl.scale = (0.04, 1.22, 0.08)
            hl.data.materials.append(mat_headlt)
            hl.parent = anc

            # Roof LiDAR sensor + 12.80 GHz Dual-Pol V2X Radome
            bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.18, depth=0.14, location=(0.0, 0.0, 1.62))
            puck = bpy.context.active_object
            puck.data.materials.append(mat_glow)
            smooth_and_bevel(puck, 0.02, 2)
            puck.parent = anc
        else:
            # Realistic Mobile 6G Outdoor XR / Channel-Sounder Field Rig on Carbon-Fiber Rolling Cart & Tripod Mast!
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.34))
            cart = bpy.context.active_object
            cart.scale = (0.76, 0.56, 0.38)
            cart.data.materials.append(mat_body)
            smooth_and_bevel(cart, 0.04, 3)
            cart.parent = anc

            for wx in (-0.28, 0.28):
                for wy in (-0.28, 0.28):
                    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.11, depth=0.07, location=(wx, wy, 0.11))
                    cw = bpy.context.active_object
                    cw.rotation_euler = (math.radians(90.0), 0.0, 0.0)
                    cw.data.materials.append(mat_tire)
                    smooth_and_bevel(cw)
                    cw.parent = anc

            # Telescoping carbon-fiber mast + canted (+/-29 deg!) 6G XR dual-pol tablet & patch array
            bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.032, depth=1.08, location=(0.0, 0.0, 1.02))
            mast_u = bpy.context.active_object
            mast_u.data.materials.append(mat_rim)
            smooth_and_bevel(mast_u)
            mast_u.parent = anc

            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.06, 0.0, 1.56))
            xr_rig = bpy.context.active_object
            xr_rig.scale = (0.06, 0.38, 0.26)
            xr_rig.rotation_euler = (math.radians(29.0 * pol_sign), math.radians(-12.0), 0.0)
            xr_rig.data.materials.append(mat_body)
            smooth_and_bevel(xr_rig, 0.012, 3)
            xr_rig.parent = anc

            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.095, 0.0, 1.56))
            xr_scr = bpy.context.active_object
            xr_scr.scale = (0.015, 0.32, 0.20)
            xr_scr.rotation_euler = (math.radians(29.0 * pol_sign), math.radians(-12.0), 0.0)
            xr_scr.data.materials.append(mat_glow)
            xr_scr.parent = anc

        # Subtle ground telemetry ring
        bpy.ops.mesh.primitive_torus_add(major_segments=48, minor_segments=16, major_radius=1.35 if is_vehicle else 0.72, minor_radius=0.026, location=(0.0, 0.0, 0.03))
        ring = bpy.context.active_object
        ring.data.materials.append(mat_glow)
        smooth_and_bevel(ring)
        ring.parent = anc

        p_start = mathutils.Vector((ux, uy, 0.0))
        p_end   = p_start + u_bore * (1.1 if is_vehicle else 0.45)
        anc.location = p_start
        anc.keyframe_insert(data_path="location", frame=1)
        anc.location = p_end
        anc.keyframe_insert(data_path="location", frame=1440)

        # ---- Sleek Non-Clipping Orthogonal +/-45 deg Polarized Electromagnetic Wave Ribbon ----
        elem_off = mathutils.Vector((0.16, (idx - 1.5) * 0.20, -0.05))
        src_v = bs_v + elem_off
        target_v = mathutils.Vector((ux, uy, uz))
        beam_vec = target_v - src_v
        dist = beam_vec.length
        b_dir = beam_vec.normalized()

        crv = bpy.data.curves.new(f"BeamCurve_{idx}", type="CURVE")
        crv.dimensions = "3D"
        crv.bevel_depth = 0.020
        crv.bevel_resolution = 4
        spl = crv.splines.new("POLY")
        n_pts = 72
        spl.points.add(n_pts - 1)

        up_ref = mathutils.Vector((0.0, 0.0, 1.0))
        e_h = b_dir.cross(up_ref).normalized()
        e_v = e_h.cross(b_dir).normalized()
        e_slant = (e_h + pol_sign * e_v).normalized()

        for k_p in range(n_pts):
            t_f = k_p / float(n_pts - 1)
            env = math.sin(math.pi * t_f) * 0.16
            osc = env * math.sin(2.0 * math.pi * 12.0 * t_f)
            pt = src_v + b_dir * (dist * t_f) + e_slant * osc
            spl.points[k_p].co = (pt.x, pt.y, pt.z, 1.0)

        beam_obj = bpy.data.objects.new(f"DualPolWave_{idx}", crv)
        bpy.context.collection.objects.link(beam_obj)
        mat_beam = make_pbr_mat(f"BeamMat_{idx}", col_rgba, roughness=0.15, emission_color=col_rgba, emission_strength=3.6)
        beam_obj.data.materials.append(mat_beam)

        # Specular Canyon Wall Bounce Ray
        wall_x = -14.8 if idx % 2 == 0 else -1.1
        mid_v = mathutils.Vector((wall_x, 0.5 * (by + uy), 0.5 * (bz + uz) + 0.5))
        refl_crv = bpy.data.curves.new(f"ReflCurve_{idx}", type="CURVE")
        refl_crv.dimensions = "3D"
        refl_crv.bevel_depth = 0.011
        sp_r = refl_crv.splines.new("POLY")
        sp_r.points.add(2)
        sp_r.points[0].co = (src_v.x, src_v.y, src_v.z, 1.0)
        sp_r.points[1].co = (mid_v.x, mid_v.y, mid_v.z, 1.0)
        sp_r.points[2].co = (target_v.x, target_v.y, target_v.z, 1.0)
        refl_obj = bpy.data.objects.new(f"MultipathBounce_{idx}", refl_crv)
        bpy.context.collection.objects.link(refl_obj)
        mat_refl = make_pbr_mat(f"ReflMat_{idx}", col_rgba, roughness=0.2, emission_color=col_rgba, emission_strength=2.1)
        refl_obj.data.materials.append(mat_refl)


def setup_6act_60s_cinematic_camera(bs_pos: list[float], ue_positions: list[list[float]]) -> None:
    bx, by, bz = bs_pos

    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(-7.5, 63.0, 3.0))
    target = bpy.context.active_object
    target.name = "CamLookTarget"

    bpy.ops.object.camera_add(location=(-11.5, 36.0, 16.0))
    cam = bpy.context.active_object
    cam.name = "CinemaCam_60s"
    cam.data.lens = 25.0
    cam.data.clip_start = 0.05
    cam.data.clip_end = 900.0
    bpy.context.scene.camera = cam

    trk = cam.constraints.new(type="TRACK_TO")
    trk.target = target
    trk.track_axis = "TRACK_NEGATIVE_Z"
    trk.up_axis = "UP_Y"

    kf_plan = [
        # Act I (1..240): Wide skyscraper-framed Congress Ave canyon descent (showing illuminated Austin towers!)
        (1,    (-10.5, 35.0, 14.5), (-6.8, 68.0, 5.8), 24.0),
        (120,  ( -9.6, 44.5, 10.5), (-6.2, 68.5, 5.2), 26.0),
        (235,  ( -8.2, 54.5,  7.6), (bx,   by,   bz ), 32.0),

        # Act II (241..480): Crisp close-up on 8-port Rogers RO4350B Dual-Pol Array during live CUDA AD rotation
        (250,  (bx - 1.50, by - 1.90, bz - 0.25), (bx, by, bz), 46.0),
        (360,  (bx - 1.85, by - 1.20, bz + 0.18), (bx, by, bz), 48.0),
        (475,  (bx - 1.40, by - 2.15, bz - 0.15), (bx, by, bz - 0.1), 44.0),

        # Act III (481..720): Street-level polarized wave & canyon reflection tracking
        (490,  (-12.4, 69.5, 3.2),  (-7.0, 59.5, 2.2), 28.0),
        (600,  ( -3.6, 67.5, 3.6),  (-8.6, 59.0, 2.0), 28.0),
        (715,  ( -5.4, 51.0, 3.4),  (-7.4, 64.0, 3.0), 29.0),

        # Act IV (721..960): Glide across the 4 Autonomous V2X Shuttles & Canted 6G XR Field Rigs
        (730,  (-13.4, 62.5, 2.35), (ue_positions[0][0], ue_positions[0][1], 1.15), 35.0),
        (810,  (-12.8, 55.4, 2.25), (ue_positions[1][0], ue_positions[1][1], 1.25), 36.0),
        (885,  ( -4.0, 52.5, 2.35), (ue_positions[2][0], ue_positions[2][1], 1.15), 35.0),
        (955,  ( -1.6, 59.5, 2.25), (ue_positions[3][0], ue_positions[3][1], 1.25), 36.0),

        # Act V (961..1200): Macro showcase of Physical Real Digital AUP-ZU3 PCB & 240/360 DSP48E2 Die Floorplan!
        (970,  (bx - 0.68, by - 1.38, 1.80), (bx - 0.18, by - 0.55, 1.33), 50.0),
        (1085, (bx + 0.32, by - 1.32, 1.84), (bx - 0.18, by - 0.55, 1.33), 52.0),
        (1195, (bx - 0.42, by - 1.50, 1.90), (bx - 0.18, by - 0.55, 1.33), 46.0),

        # Act VI (1201..1440): Majestic grand crane pullback over the illuminated Downtown Austin 6G AI-RAN corridor
        (1215, ( -7.8, 54.0,  6.8), (-6.6, 65.0, 3.8), 28.0),
        (1330, ( -9.8, 43.0, 12.0), (-6.4, 66.5, 4.6), 25.0),
        (1440, (-11.2, 34.0, 16.5), (-6.2, 67.5, 5.4), 24.0),
    ]

    for fr, c_pos, t_pos, flen in kf_plan:
        cam.location = c_pos
        cam.keyframe_insert(data_path="location", frame=fr)
        target.location = t_pos
        target.keyframe_insert(data_path="location", frame=fr)
        cam.data.lens = flen
        cam.data.keyframe_insert(data_path="lens", frame=fr)


def main() -> None:
    args = parse_cli_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sio_sum = json.loads((SIO_DIR / "export" / "sionna_airan_summary.json").read_text(encoding="utf-8"))
    with (SIO_DIR / "export" / "differentiable_site_opt_trajectory.csv").open("r", encoding="utf-8") as fp:
        traj_rows = list(csv.DictReader(fp))

    bs_pos = sio_sum["scene_geometry"]["bs_pos"]
    ue_positions = sio_sum["scene_geometry"]["ue_positions"]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    configure_rtx_optix_only(args.samples)
    setup_golden_dusk_world()

    import_ply_mesh(MESH_DIR / "ground.ply",             "AustinGround",    make_asphalt_mat())
    import_ply_mesh(MESH_DIR / "buildings_concrete.ply", "AustinBuildings", make_lit_building_concrete_mat())
    import_ply_mesh(MESH_DIR / "towers_glass.ply",       "AustinTowers",    make_glass_tower_mat())

    add_streetlamps_and_road_markings()
    build_dualpol_8port_bs_and_aup_zu3_cabinet(bs_pos, traj_rows)
    build_4_mobile_users_and_dualpol_beams(bs_pos, ue_positions)
    setup_6act_60s_cinematic_camera(bs_pos, ue_positions)

    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 1440

    if args.single > 0:
        scene.frame_set(args.single)
        scene.render.filepath = str(out_dir / f"diag_frame_{args.single:04d}.png")
        bpy.ops.render.render(write_still=True)
        print(f"[Cycles-60s] Rendered diagnostic still frame {args.single} -> {scene.render.filepath}", flush=True)
    else:
        scene.frame_start = args.start
        scene.frame_end = args.end
        scene.render.filepath = str(out_dir / "frame_")
        scene.render.use_overwrite = False
        scene.render.use_placeholder = False
        bpy.ops.render.render(animation=True)
        print(f"[Cycles-60s] Completed native OptiX animation chunk {args.start}..{args.end}", flush=True)


if __name__ == "__main__":
    main()

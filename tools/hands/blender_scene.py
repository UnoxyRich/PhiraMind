"""Build a local Blender scene from a PhiraMind animation and optional screen clip.

Run through Blender's background Python interpreter, with arguments after --.
The script never changes the user's saved preferences.
"""

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
import numpy as np
from mathutils import Vector


def metadata(path):
    with path.open("rb") as stream:
        signature, version, _, size, chunk = struct.unpack("<4s4I", stream.read(20))
        if (signature, version, chunk) != (b"glTF", 2, 0x4E4F534A):
            raise ValueError("Expected a binary glTF animation")
        return json.loads(stream.read(size))["extras"]["phiramind"]


def import_motion(glb, fps):
    """Keep the exact render-frame key when Blender coalesces adjacent keys.

    Our glTF includes sub-frame contacts and adaptive in-betweens. Blender
    can merge keys separated by under 0.01 frames, keeping the later pose.
    Filter the crowded sub-frames in a private copy only. Retain every
    original STEP transition and every whole render-frame sample.
    """
    raw = glb.read_bytes()
    end = 20 + struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20:end])
    binary = bytearray(raw[end + 8 :])

    def values(index):
        a = doc["accessors"][index]
        view = doc["bufferViews"][a["bufferView"]]
        width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[a["type"]]
        if a["componentType"] != 5126 or "byteStride" in view:
            raise ValueError("Expected tightly packed animation channels")
        offset = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(binary, "<f4", a["count"] * width, offset).reshape(-1, width)

    tracks = doc["animations"][0]["samplers"]
    clock = tracks[0]["input"]
    times = values(clock).ravel()
    frames = times.astype(float) * fps
    nearest = np.rint(frames)
    whole = (nearest / fps).astype("<f4") == times
    keep = whole | (np.abs(frames - nearest) >= 0.02)
    keep[0] = keep[-1] = True
    indices = {clock} | {s["output"] for s in tracks if s["input"] == clock}
    for i in indices:
        data = values(i)
        reduced = data[keep]
        data[: len(reduced)] = reduced
        doc["accessors"][i]["count"] = len(reduced)
    # A STEP just after a render frame must not light the marker early.
    for i in {s["input"] for s in tracks if s["interpolation"] == "STEP"}:
        data = values(i).ravel()
        frame = data.astype(float) * fps
        boundary = np.rint(frame)
        after = (data > (boundary / fps).astype("<f4")) & (frame - boundary < 0.02)
        data[after] = (boundary[after] + 0.02) / fps
        doc["accessors"][i].update(min=[float(data[0])], max=[float(data[-1])])
    payload = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode()
    payload += b" " * (-len(payload) % 4)
    with TemporaryDirectory() as folder:
        path = Path(folder) / glb.name
        with path.open("wb") as file:
            file.write(
                struct.pack("<4s4I", b"glTF", 2, 28 + len(payload) + len(binary), len(payload), 0x4E4F534A)
            )
            file.write(payload)
            file.write(struct.pack("<2I", len(binary), 0x004E4942))
            file.write(binary)
        bpy.ops.import_scene.gltf(filepath=str(path), disable_bone_shape=True)


def material(name):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    if not mat.node_tree:
        mat.use_nodes = True
    shader = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    return mat, shader


def input_value(shader, name, value):
    if name in shader.inputs:
        shader.inputs[name].default_value = value


def microtexture(mat, shader, density, depth, amount):
    tree = mat.node_tree
    uv = tree.nodes.new("ShaderNodeTexCoord")
    noise = tree.nodes.new("ShaderNodeTexNoise")
    bump = tree.nodes.new("ShaderNodeBump")
    x, y = shader.location
    uv.location, noise.location, bump.location = (x - 800, y - 490), (x - 585, y - 490), (x - 300, y - 490)
    noise.inputs["Scale"].default_value = density
    noise.inputs["Detail"].default_value = 2.75
    bump.inputs["Strength"].default_value = amount
    bump.inputs["Distance"].default_value = depth
    tree.links.new(uv.outputs["Object"], noise.inputs["Vector"])
    tree.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    tree.links.new(bump.outputs["Normal"], shader.inputs["Normal"])


def surfaces():
    skin, shader = material("Skin")
    skin.diffuse_color = (0.79, 0.382, 0.265, 1)
    input_value(shader, "Subsurface Weight", 0.11)
    input_value(shader, "Subsurface Scale", 0.0013)
    input_value(shader, "Roughness", 0.49)
    input_value(shader, "Specular IOR Level", 0.32)
    microtexture(skin, shader, 2650, 0.000033, 0.27)
    nails, shader = material("Nails")
    nails.diffuse_color = (0.92, 0.54, 0.49, 1)
    input_value(shader, "Roughness", 0.30)
    input_value(shader, "Coat Weight", 0.12)
    input_value(shader, "Coat Roughness", 0.22)
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH" and obj.name.endswith(" hand"):
            for p in obj.data.polygons:
                p.use_smooth = True
            modifier = obj.modifiers.new("Subtle surface smoothing", "SUBSURF")
            modifier.levels = 0
            modifier.render_levels = 1
            modifier.subdivision_type = "CATMULL_CLARK"
            modifier.show_only_control_edges = True


def screen(path, frames):
    if not path.is_file():
        return None
    mat, shader = material("Screen")
    tree = mat.node_tree
    image = tree.nodes.new("ShaderNodeTexImage")
    image.location = (shader.location.x - 410, shader.location.y - 20)
    image.image = bpy.data.images.load(str(path))
    image.image.name = "Recorded screen"
    image.image.source = "MOVIE"
    image.image_user.frame_start = 0
    image.image_user.frame_duration = frames
    image.image_user.use_auto_refresh = True
    image.image_user.use_cyclic = False
    image.extension = "EXTEND"
    image.label = "Frame 0 matches the first hand pose"
    tree.nodes.active = image
    input_value(shader, "Base Color", (0.002, 0.002, 0.004, 1))
    input_value(shader, "Roughness", 0.26)
    input_value(shader, "Specular IOR Level", 0.17)
    input_value(shader, "Emission Strength", 1.12)
    tree.links.new(image.outputs["Color"], shader.inputs["Emission Color"])
    return image.image


def studio(scene):
    scene.world = bpy.data.worlds.new("Nightfall")
    scene.world.color = (0.12, 0.129, 0.17)
    bpy.ops.mesh.primitive_plane_add(size=6, location=(0, 0, -0.00776))
    table = bpy.context.object
    table.name = "Woven desk mat"
    mat, shader = material("Graphite fabric")
    mat.diffuse_color = (0.029, 0.036, 0.059, 1)
    input_value(shader, "Base Color", mat.diffuse_color)
    input_value(shader, "Roughness", 0.88)
    input_value(shader, "Specular IOR Level", 0.21)
    microtexture(mat, shader, 2150, 0.00024, 0.57)
    table.data.materials.append(mat)
    for name, position, size, power, color in [
        ("Window", (-0.29, -0.18, 0.36), 0.345, 3.55, (1, 0.865, 0.79)),
        ("Skylight", (0.24, 0.16, 0.34), 0.395, 2.25, (0.69, 0.83, 1)),
        ("Lavender edge", (-0.31, 0.2, 0.13), 0.23, 1.48, (0.61, 0.49, 1)),
        ("Mint edge", (0.35, 0.02, 0.12), 0.31, 1.1, (0.54, 1, 0.87)),
    ]:
        lamp = bpy.data.lights.new(name, type="AREA")
        lamp.energy = power * 0.65
        lamp.shape = "DISK"
        lamp.size = size
        lamp.color = color
        source = bpy.data.objects.new(name, lamp)
        scene.collection.objects.link(source)
        point(source, position, (0, -0.047, 0.018))


def point(obj, position, target):
    obj.location = position
    obj.rotation_euler = (Vector(target) - Vector(position)).to_track_quat("-Z", "Y").to_euler()


def cameras(scene, meta):
    size = (meta["display_mm"] + 145) / 325
    for name, az, el, distance, lens, y, z in [
        ("01   Player", -14, 65, 0.456, 48, -0.032, 0.009),
        ("02   Overhead", 0, 89.99, 0.48, 46, -0.028, 0.012),
        ("03   Side", 67, 17, 0.48, 50, -0.036, 0.021),
        ("04   Across", 166, 37, 0.49, 51, -0.030, 0.01),
        ("05   Fingertips", -28, 25, 0.296, 56, -0.017, 0.018),
    ]:
        data = bpy.data.cameras.new(name)
        cam = bpy.data.objects.new(name, data)
        scene.collection.objects.link(cam)
        data.clip_start = 0.004
        data.clip_end = 4
        data.lens = lens
        data.display_size = 0.032
        data.passepartout_alpha = 1
        target = Vector((0, y, z))
        a, e = math.radians(az), math.radians(el)
        direction = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
        point(cam, target + distance * size * direction, target)
        if name.startswith("01"):
            scene.camera = cam


def organize(scene):
    bins = {}
    for obj in list(scene.objects):
        group = "Tablet"
        if obj.type == "ARMATURE":
            obj.name = "Hand rig" if len(obj.data.bones) > 22 else obj.name + " rig"
            obj.data.display_type = "STICK"
            obj.show_in_front = True
            obj.hide_set(True)
            group = "Poses"
            for side, suffix in (("Right", ".R"), ("Left", ".L")):
                bones = [b for b in obj.data.bones if b.name.endswith(suffix)]
                if bones:
                    sub = obj.data.collections.new(side)
                    for bone in bones:
                        sub.assign(bone)
        elif obj.type == "MESH" and obj.name.endswith(" hand"):
            group = "Hands"
        elif obj.name.endswith(" contact"):
            group = "Touch rings"
        elif obj.type == "CAMERA":
            group = "Cameras"
        elif obj.type == "LIGHT" or obj.name == "Woven desk mat":
            group = "Studio"
        if group not in bins:
            bins[group] = bpy.data.collections.new(group)
            scene.collection.children.link(bins[group])
        for collection in list(obj.users_collection):
            collection.objects.unlink(obj)
        bins[group].objects.link(obj)
    for group in list(bpy.data.collections):
        if not (group.children or group.objects):
            bpy.data.collections.remove(group)
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = None
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            space = area.spaces.active
            space.region_3d.view_distance = 0.39
            space.region_3d.view_location = (0, -0.034, 0.015)
            space.region_3d.view_perspective = "CAMERA"
            space.region_3d.view_camera_zoom = 14
            space.overlay.show_overlays = False
            space.clip_start = 0.001
            space.clip_end = 5
            space.shading.type = "SOLID"
            space.shading.color_type = "TEXTURE"
            space.shading.show_cavity = True
            space.shading.cavity_type = "WORLD"
            space.shading.show_specular_highlight = True


def render_settings(scene):
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 40
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 5
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.sample_clamp_indirect = 3
    scene.cycles.use_adaptive_sampling = True
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.filepath = "//frames/"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 0


def gpu(scene):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for mode in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
            if not any(d.type == mode for d in prefs.get_devices_for_type(mode)):
                continue
            prefs.compute_device_type = mode
            for d in prefs.devices:
                d.use = d.type == mode
            scene.cycles.device = "GPU"
            return
        except (TypeError, RuntimeError):
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("glb", type=Path)
    ap.add_argument("--frame", type=int, help="Frame shown when the scene opens")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--preview", type=Path)
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--size", type=int, default=100)
    ap.add_argument("--view", default="01")
    args = ap.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    glb = args.glb.resolve()
    output = (args.output or glb.with_suffix(".blend")).resolve()
    if output.suffix.lower() != ".blend":
        raise ValueError("Choose a .blend destination")
    movie = glb.with_name(glb.stem + "-screen.mp4")
    meta = metadata(glb)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.name = meta["title"] + "  •  PhiraMind"
    scene.render.fps = meta["fps"]
    frames = math.ceil(meta["seconds"] * meta["fps"] - 1e-7)
    # Both hand actions begin at time 0 when the glTF is imported at its own fps.
    import_motion(glb, meta["fps"])
    scene.frame_start = 0
    scene.frame_end = max(0, frames - 1)
    scene.sync_mode = "FRAME_DROP"
    scene["Recording offset (s)"] = meta["start"]
    scene["Touch count"] = meta["presses"]
    scene["Playfield (mm)"] = meta["active_width_mm"]
    scene["Motion source"] = meta.get("motion_source", "reconstructed")
    if meta.get("solver_sha256"):
        scene["Hand solver SHA256"] = meta["solver_sha256"]
    surfaces()
    image = screen(movie, frames)
    studio(scene)
    cameras(scene, meta)
    render_settings(scene)
    organize(scene)
    if image:
        image.filepath = bpy.path.relpath(str(movie), start=str(output.parent))
    scene.frame_set(min(scene.frame_end, args.frame if args.frame is not None else int(meta["fps"] * 0.62)))
    output.parent.mkdir(parents=True, exist_ok=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(output), compress=True, relative_remap=False)
    if args.preview:
        gpu(scene)
        scene.camera = next(o for o in scene.objects if o.type == "CAMERA" and o.name.startswith(args.view))
        scene.cycles.samples = args.samples
        scene.render.resolution_percentage = args.size
        scene.render.filepath = str(args.preview.resolve())
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()

"""Read a saved scene through Blender itself. Used by scripts.blender_audit."""

import sys
from pathlib import Path

import bpy
import numpy as np


def sample(destination):
    scene = bpy.context.scene
    movie = bpy.data.images.get("Recorded screen")
    if movie and (
        not movie.filepath.startswith("//") or not Path(bpy.path.abspath(movie.filepath)).is_file()
    ):
        raise ValueError("Place the matching screen movie next to the Blender project")
    if len([o for o in scene.objects if o.type == "CAMERA"]) != 5:
        raise ValueError("Unexpected camera set")
    arms = [o for o in scene.objects if o.type == "ARMATURE"]
    bones = {b.name: (arm, b) for arm in arms for b in arm.pose.bones}
    if (
        len(bones) != 44
        or scene.frame_start != 0
        or not all(np.allclose(a.matrix_world, np.eye(4)) for a in arms)
    ):
        raise ValueError("Unexpected rig")
    frames = scene.frame_end + 1
    data = np.empty((frames, 44, 3, 4))
    for frame in range(frames):
        scene.frame_set(frame)
        for i, (arm, bone) in enumerate(bones.values()):
            # Blender aims a bone's local Y along the shaft. Remove its
            # bind rotation before comparing against the glTF axes.
            posed = arm.matrix_world @ bone.matrix
            data[frame, i, :, :3] = posed.to_3x3() @ bone.bone.matrix_local.to_3x3().inverted()
            data[frame, i, :, 3] = posed.translation
    np.savez(destination, data=data, names=list(bones), fps=scene.render.fps, has_movie=movie is not None)


if __name__ == "__main__":
    sample(Path(sys.argv[sys.argv.index("--") + 1]))

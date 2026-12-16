# Hands in 3D

Open `data/Hands in 3D.html` in a WebGL 2 browser. Select a song at the top, then use **Moments** or click the timeline. The violet hand is left and the mint hand is right. **Across** shows the nails, the pads and the gap between a hovering finger and the tablet. **Side** is useful for watching the wrist.

The prepared collection holds five calibration performances and 90 recorded benchmark runs. In Studio, choose **Replay in 3D** after a new play finishes. This uses that run's recording, selected finger limit and screen size. The 3D reconstruction happens after play and cannot influence the score.

| Control | Action |
|---|---|
| Drag, wheel, pinch | Orbit or zoom |
| Shift and drag | Pan |
| 1, 2, 3, 4 | Player, overhead, side, across |
| K or Space | Play or pause |
| Left or right arrow | Step one press |
| X, T, H | Toggle the skeleton, contact rings or hands |
| L | Loop four seconds |
| R, F | Reset the camera or toggle full screen |

Try `#six/press/56` for the BenzenE hold and tap, or `#44539/press/47` for eight fingers contacting the glass. Append the fragment to the viewer's address. Use a desktop browser for large displays and full keyboard control.

## Local files

The prepared checkout keeps the film, models and editable scene under `data/3D/`. The film has synthesized left and right tapping sounds driven by contact timestamps. For Blender, extract both files in `PhiraMind-Blender.zip` to the same folder. Open `BenzenE.blend` and press Space. The timeline opens near a three-finger chord. Frame 0 starts 0.6 seconds before the first press.

The Blender scene contains five cameras, a lit desk, separate meshes, a 44-joint rig and a synchronized relative movie texture. To edit the bones, unhide **Poses** in the Outliner, turn on viewport overlays, select the rig and enter Pose Mode. For the finished lighting, render a frame with F12. The GLB works separately in glTF 2.0 viewers. It shows contacts on a blank tablet and needs no movie. The single right-hand asset holds its rest pose.

## Reproduce

From the repository root with project dependencies installed, generate a self-contained viewer. Keep the `Evidence` folder beside the HTML if available. Without movies, it shows the gestures over a measured grid. Node is only needed for animation export and the command-line checks.

```sh
python -m scripts.hand_view "data/Hands in 3D.html" --verify
python -m scripts.hand_export data/3D/BenzenE.glb --session six
python -m scripts.hand_export data/3D/chord.glb --session 44539 --start 12 --seconds 3
```

Select a calibration key (`six`, `phone`, `two`, `relay`, `wide`), a benchmark ID, or `--run runs/play-…` for a completed Studio folder containing `study.json`. Set `--fps` for the base sample rate. The exporter includes contact keyframes between regular samples. Add `--no-contacts` for clean meshes.

With the matching local capture, FFmpeg, Node 20+ and Blender 5.3, build the synchronized scene. Replace `blender` with the Blender executable path if needed.

```sh
python -m scripts.hand_export data/3D/BenzenE.glb --session six --screen
blender --background --factory-startup --python-exit-code 1 --python tools/hands/blender_scene.py -- data/3D/BenzenE.glb --frame 625
```

The optional film requires local Google Chrome, Python Playwright and the four featured recordings. It uses the viewer's actual solver and native video projection. Render a preview with `--preview` first.

```sh
python -m scripts.hand_film data/3D/Hands-in-motion.mp4
```

## How the reconstruction works

1. Decode the actual dispatched pixel positions on the capture clock. The physical playfield width and any screen margins set the coordinate system. The controller assigns the finger. Thumbs stay clear in these tabletop profiles.
2. Fit a wrist position and rotation to nearby contacts. Adjust the reach before close notes and guide airborne fingers using the saved hover predictions. Short repeated notes use less lift.
3. Solve three rigid segments for each finger. The distal joint relaxes in deep flexion. Swiveling the chain about the knuckle-to-pad axis separates adjacent fingers and clears the glass without moving the pad.
4. Deform the original skinned mesh. Its rest pose uses millimeters internally and meters in glTF. The exporter reflects the left bind poses, normals and triangle winding, then bakes local rotations and wrist translations.

To reproduce the [geometry audit](../experiments/validation/hand-view.json), run the following from the checkout.

```sh
python -c 'import json; from scripts.hand_view import sessions; print(json.dumps(sessions()))' | node tools/hands/audit.mjs
npm ci --prefix tools/hands
node tools/hands/validate.mjs scripts/assets/hand.glb data/3D/BenzenE.glb
```

The 95 replays contain 73,191 presses and 203,472 down or move packets at 167,626 distinct in-session sample times. The largest pad-center discrepancy was 0.000099 mm relative to the projected pixel targets. The checks also cover constant bone lengths, joint clearance at sampled instants and repeatability after seeking. A separate test composes the exported transforms for both hands at an eight-finger chord.

These numbers measure the mathematical fit. No motion-capture gloves or human trajectories were recorded. Wrist orientation, flexion and lift are estimated. Dense passages can force rapid motion, finger overlap and slight mesh intersections between samples. The hand model does not simulate pressure or skin compression.

## Assets

The mesh is generated by `tools/hands/sculpt.py`. Install `tools/hands/requirements.txt` only to re-sculpt it. Rebuild the offline renderer with `npm ci --prefix tools/hands` and `npm run build --prefix tools/hands`. The bundled Three.js runtime includes its [MIT license](../scripts/assets/THREE-LICENSE.txt). The prepared recordings stay local.

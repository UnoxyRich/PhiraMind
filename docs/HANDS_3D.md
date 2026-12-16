# Hands in 3D

Open `data/Hands in 3D.html` in a WebGL 2 browser. The opening performance is **京剧猫**. Pause at **1:18.926** to see eight contacts. To return to that passage, select **Moments** and choose **8 fingers down**, or append `#live-eight/press/655` to the viewer address.

**Player** looks over the wrists. **Across** shows the nails and the gap under each pad. **Side** shows the lift between taps. The left hand is violet and the right hand is mint. Use **X-ray** to expose the joints. Select a finger in either hand list to follow its bend, lift and speed. Select it again to follow the latest press. The nearest gap is measured between the closest modeled finger segments, including the thumbs.

## Watch an actual run

In Studio select a chart, the physical width of the landscape playfield and the number of fingers available. Click **Play with AI**. Once an articulated pose is available, click **3D hands**. Drag to orbit during play or turn on **X-ray**. Click **3D hands** again to return to the flat preview. The live display can skip observations to keep up. Its controls have no connection to the touch dispatcher.

Choose **Replay in 3D** after the result. The player stores both palm transforms and all eight pad positions at every decision, including periods without touches. The viewer recovers joint angles using the same [hand solver](BIOMECHANICS.md). On **Frog** and **Relay**, use **Switch to 148 mm** or **Switch to 210 mm** to compare two real performances at the same time relative to each run's first press. The phone has four active fingers available and the tablet has eight. Each made its own decisions.

| Control | Action |
| --- | --- |
| Drag, wheel, pinch | Orbit or zoom |
| Shift and drag | Pan |
| 1, 2, 3, 4 | Player, overhead, side, across |
| K or Space | Play or pause |
| Left or right arrow | Step one press |
| X, T, H | Toggle the skeleton, contact rings or hands |
| L | Loop four seconds |
| R, F | Reset the camera or toggle full screen |

## Read the labels

- **Recorded motion** uses the poses that generated the touches in the offline game. The armature contains 22 joints on each side. A saved pose has two palm positions and rotations about the vertical axis plus eight 3D pad positions. The browser checks interpolated poses before displaying them.
- **Reconstructed** identifies the five previous calibration runs and 90 historical benchmark recordings. These files contain touch targets without a hand pose. Only this playback path looks ahead in the finished recording. Amber dashes identify an original contact over 1 mm from the new pad, or one with a lift over 0.1 mm. The hand can fall short rather than stretch through its neighbor. **Watch recorded run** jumps to a new performance where one exists. The original scores are historical.
- Without a local movie the viewer shows a measured grid. The game captures are silent. The separate short film includes stereo taps synthesized from actual touch times.

## Edit the scenes

Extract `data/3D/PhiraMind-Blender.zip` and keep both movies beside the scenes. Open **Eight-finger-study.blend** at frame 137 or **BenzenE.blend** at frame 609. Press Space to play. The first scene covers six seconds around the chord. The second contains 713 presses over the full performance. Both have five cameras, lighting and a tablet with a relative movie texture.

To edit the bones, unhide **Poses** in the Outliner, turn on viewport overlays, select the rig and enter Pose Mode. Render with F12. The separate GLBs have both hands and touch markers on a blank tablet. They need no movie. **PhiraMind-Hand.glb** holds the original right hand at rest.

The [export checks](../experiments/physical/exports.json) reopened the two Blender files and evaluated all 6,998 frames. An independent glTF check sampled 41,106 key times and midpoints. Neither check found an intersection in the tested regions. The largest discrepancy between a planted pad and its baked marker was under 0.015 mm. These tests measure the geometry of the animation. They do not validate individual human physiology.

## Reproduce

Generate the offline viewer from the repository root. The optional `--featured` flag selects the smaller set used in the portable ZIP. Put the local `Evidence` folder beside the HTML to add the videos.

```sh
python -m scripts.hand_view "data/Hands in 3D.html" --verify
python -c 'import json; from scripts.hand_view import sessions; print(json.dumps(sessions()))' | node tools/hands/audit.mjs
```

Use Node 20 or later for export. Omit `--screen` to generate standalone GLBs without recordings or FFmpeg. To export a new Studio run, replace `--session live-six` with `--run runs/play-…`. The exporter adds contact keys between regular samples and subdivides rotation intervals. Use `--no-contacts` for clean meshes.

```sh
python -m scripts.hand_export data/3D/BenzenE.glb --session live-six --screen
python -m scripts.hand_export data/3D/Eight-finger-study.glb --session live-eight --start 76.65 --seconds 6 --screen
npm ci --prefix tools/hands
node tools/hands/validate.mjs scripts/assets/hand.glb data/3D/BenzenE.glb data/3D/Eight-finger-study.glb
python -m scripts.baked_audit data/3D/Eight-finger-study.glb
```

Build the editable scenes with Blender 5.3. Substitute the executable path where necessary.

```sh
blender -b --factory-startup --python-exit-code 1 --python tools/hands/blender_scene.py -- data/3D/BenzenE.glb --frame 609
blender -b --factory-startup --python-exit-code 1 --python tools/hands/blender_scene.py -- data/3D/Eight-finger-study.glb --frame 137
python -m scripts.blender_audit data/3D/Eight-finger-study.blend
```

The film uses Google Chrome, Python Playwright, FFmpeg and the five calibration movies. Render a preview with `--preview` first. The optional packaging command expects the prepared local collection, including the audited animations, stills and all featured recordings. It verifies the clips, scores, animated GLBs and archive checksums.

```sh
python -m scripts.hand_film data/3D/Hands-in-motion.mp4
python -m scripts.hand_package data
```

The hand mesh was generated by [the sculptor](../tools/hands/sculpt.py). Install `tools/hands/requirements.txt` only to re-sculpt it. Rebuild the offline renderer with `npm ci --prefix tools/hands` and `npm run build --prefix tools/hands`. The bundled Three.js runtime includes its [MIT license](../scripts/assets/THREE-LICENSE.txt). Keep recordings local.

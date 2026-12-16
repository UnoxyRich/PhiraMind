# How a fingertip earns a touch

Open **Hands in 3D** and choose **京剧猫** under **Recorded motion**. Pause at 1:18.926. All eight fingers are on the glass. Select the left middle finger, choose **Side** and step one press at a time. The white marker follows that finger even when a different one strikes. **Closest gap** measures separation between the nearest two finger collision shapes anywhere on the hands. A hand hiding another from this camera is ordinary occlusion.

## From a camera frame to Android

1. The visual networks see the last three screen images. A note needs at least 83 ms of observation or a consistent earlier forecast of its lane, gesture and beat. This preparation rule applies to predictable rhythms. Individual reaction times vary.
2. The [planner](../phiramind/anatomical.py) reserves fingers using travel time, handedness, distance to the resting position, other held notes, neighboring fingers and the last lift. A held pad anchors the hand. A sliding pad can brake or stop along its intended direction.
3. The [actuator](../tools/biomechanics/hand.cpp) moves both hands in millimeters. It brakes as the goal approaches and checks intermediate poses in steps of at most 1/120 s. A delayed observation buys at most 40 ms of motion. If a move would violate the geometry, the solver shortens it or leaves the hand where it is. A late or unreachable note can be missed.
4. A strike uses the pad's current horizontal position. Only the last part of the descent can be completed at touchdown, at most 2.25 mm and subject to the speed checks. A roll needs a different ready finger or a full recovery. Lifts, taps, sustained slides and flicks all keep the same pointer identity for the contact.
5. The [dispatcher](../phiramind/dispatch.py) checks the frame against the hand state before any packet is written. It separately checks the host clock to avoid bursting touches when the video decoder catches up. The live 3D preview observes the resulting state after inference. No viewer or future chart data feeds the controller.

## Geometry and timing

The model represents a skilled two-handed tabletop player. Measure the landscape playfield, excluding the bezel and any blank side margins. In Studio choose **Measure a screen…**. If a 150 × 67.5 mm screen contains a centered 16∶9 field, set the field to 120 mm. Increasing the field width changes required travel while the modeled hands stay the same size.

| Finger | Three rigid segments, mm | Pad radius, mm | Minimum interval between presses | Distal / middle bend |
| --- | --- | ---: | ---: | ---: |
| Index | 36 / 22.7 / 15.6 | 5.55 | 130 ms | 0.61 |
| Middle | 39.8 / 25.9 / 16.3 | 5.80 | 134 ms | 0.63 |
| Ring | 37.3 / 24.3 / 15.8 | 5.35 | 152 ms | 0.62 |
| Little | 30 / 17 / 13.4 | 4.86 | 160 ms | 0.58 |

- Both hands have a wrist, a palm and five articulated digits. Thumbs tuck inward as the hands approach. Thumbs and unused fingers still occupy space. The four supported presets allow two, four, six or eight active fingers in total.
- The knuckle bends from −21° to 73° and the middle joint from 6° to 96°. Neighboring middle joints may differ by 41° for the middle and ring fingers and 51° for the other adjacent pairs. Each digit has its own sideways range. The finger centers must stay in order in the palm's local frame.
- The palm can move at 550 mm/s, the wrist pivot at 625 mm/s and a free pad at 1,075 mm/s. The slide limit is the lesser of 755 mm/s and 3.6 playfield widths per second. Wrist yaw is limited to 3.1 rad/s. Splay and the three flexion rates are capped at 11, 15, 18 and 13 rad/s.
- A reused finger must lift by at least 2.35 mm and recover for at least 39 ms. The normal dispatch path holds a contact at least 34 ms. Emergency release takes priority if gameplay stops.
- The solver measures distances between complete bone segments surrounded by modeled tissue, including thumbs. It reserves at least 0.09 mm between separate finger capsules. The palm separation also depends on wrist orientation. The collision shapes approximate the hand surface.

The dimensions, couplings and speed limits are engineering choices. [Measurements of active finger motion](https://pubmed.ncbi.nlm.nih.gov/39345665/) provide context for the joint ranges. [Häger-Ross and Schieber](https://pubmed.ncbi.nlm.nih.gov/11069962/) and [a study of involuntary motion in neighboring fingers](https://pubmed.ncbi.nlm.nih.gov/14973334/) motivate limiting independent finger movement. Those studies do not validate these exact settings for a particular player. This model has no measured muscle forces, fatigue, pressure, skin compression, elbow motion or individual calibration.

## What was measured

The [performance report](../experiments/physical/summary.json) comes from the unmodified Phira app in offline Android 15 guests. Its scores are individual demonstrations. The vision model stayed fixed. The earlier [reserved benchmark](EVALUATION.md) used a different controller. Replaying an old recording with the new hands cannot change its score.

| Recording | Width | Fingers used / available | Peak down | Perfect / notes | Misses | Phira accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 京剧猫 | 210 mm | 8 / 8 | 8 | 3,747 / 4,200 | 414 | 89.63% |
| BenzenE | 180 mm | 6 / 6 | 2 | 751 / 819 | 60 | 92.01% |
| Slipstream | 148 mm | 2 / 2 | 2 | 168 / 168 | 0 | 100.00% |
| Relay | 210 mm | 6 / 8 | 4 | 266 / 270 | 3 | 98.76% |
| Relay | 148 mm | 4 / 4 | 4 | 268 / 270 | 2 | 99.26% |
| Relay · Studio | 210 mm | 6 / 8 | 4 | 269 / 270 | 1 | 99.63% |
| Frog | 148 mm | 4 / 4 | 3 | 653 / 660 | 7 | 98.94% |
| Frog | 210 mm | 7 / 8 | 3 | 657 / 660 | 2 | 99.64% |
| Lay Down | 210 mm | 8 / 8 | 2 | 737 / 745 | 8 | 98.93% |

These 9 runs contain 54,136 captured frames, 48,605 saved poses, 4,415 presses and 18,715 touchscreen packets. Repeating the vision policy from the local recordings with the original scheduling flags reproduced the saved actions and packet coordinates. The two Frog runs changed both width and available fingers. The tablet run used seven different fingers over the whole song, with at most three down at once. These single trials cannot isolate the effect of screen size.

A drag can satisfy multiple notes. A tap that arrives too late can miss. The press count therefore need not equal the note count.

The [pose check](../scripts/pose_audit.py) rebuilds each joint configuration, checks velocities, contact order, lift, recovery and host timing, and matches touches to integer pixels. The optional video check repeats visual inference from the original MP4 and recorded frame selection. The recorded selection preserves real capture drops. It does not provide any note locations.

The [skin check](../experiments/physical/surfaces.json) deforms the actual 70,210 triangles per hand and checks both hands against each other. On a single hand it tests separate digits beyond their shared webbing, using vertices with more than 90% weight from that finger. It includes the nails. The check samples at 60 Hz and at stored poses and touch events. The glass tolerance is 0.05 mm below the plane, with a separate 0.08 mm error allowance for planted skin. Finite samples cannot rule out every possible contact at every intermediate time. The browser also checks the interpolated pose at display time. If a blend fails, the viewer moves back to a valid pose.

There were **zero intersecting samples in 2,170,788 checks** across 104 performances. Of those, 99,239 samples came from the current articulated player. The [contact audit](../experiments/physical/hand-view.json) found a maximum recorded pad-to-pixel distance of 0.154 mm, including pixel rounding. For the older 95 reconstructed runs, the new hand could not closely follow 66,177 of 203,472 historical down or movement targets. Those targets appear in amber. They are excluded from the recorded motion accuracy claim.

[The Android receiver](ANDROID.md) provides a separate test at the input boundary. It cannot observe Phira's private event queue. All scores above came from Phira's own result screens.

## Reproduce from the repository root

```sh
python -m scripts.pose_audit experiments/physical/live-*
python -m scripts.physical_report --workers 3
python -m scripts.physical_report --media data/Evidence --workers 3
python -m scripts.surface_audit --all --workers 4
python -m scripts.receipt experiments/physical/receiver --physical --csv presses.csv
```

Only the command with `--media` needs local game recordings. The mesh check needs Node and a C++ compiler. The Python controller, browser and animation exporter share the same import-free WebAssembly solver. The packaged solver runs without a build step. To rebuild it from source, see [the build script](../tools/biomechanics/build.py).

Use `--no-anatomical` with the player to compare the earlier planner. The low-level experiment settings remain available to reproduce the frozen evaluation. See [the 3D guide](HANDS_3D.md) for playback, Blender export and motion checks.

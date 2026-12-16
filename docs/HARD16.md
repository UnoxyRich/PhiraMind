# Hard-chart player

Double-click **Play Hard 16.command** on the prepared Mac to play *Crystallize* in an isolated Android guest. Choose **Hard16/Results.html** in the local delivery for the eight verified performances. The 3D player opens on an active passage. Press Space to pause, drag to orbit, use 1–4 for camera views and press X for the skeleton. The score links open original Phira screenshots.

## What the player achieved

| Numeric difficulty | Completed / scheduled | Mean game accuracy | At least 99% |
| --- | ---: | ---: | ---: |
| 16.0–16.99 | 5 / 5 | 97.93% | 1 |
| 17.0 and higher | 3 / 4 | 97.71% | 1 |
| Combined | 8 / 9 | 97.85% | 2 |

*Crystallize* scored 99.56% on 1,222 notes. *Flower Forever* scored 99.80% on 2,380 notes. Across the eight completed plays the player got 11,929 Perfect, 54 Good, 12 Bad and 233 Miss. Pooled accuracy was 97.84% over 12,228 notes. The 99% average target remains unmet.

The original frozen comparison recorded one failure on *Bismuth*. No gameplay touches were sent before the 45-second start timeout. A separate diagnostic after the freeze recognized seven score digits and a moving bottom bar, required visible note motion and finished at 93.14%. This result is outside the primary comparison. It does not replace the timeout. Other post-run changes pace ordinary lifts when the HUD briefly disappears. Pause, menu and shutdown still allow immediate release. Two development recordings had early cleanup lifts and are excluded from the verified replay library.

## How to play another chart

From the repository directory on the prepared Mac, run one of these commands.

```bash
bash "Play Hard 16.command" --chart-id 50347
bash "Play Hard 16.command" --chart-id 52943 --lower-meter
bash "Play Hard 16.command" --chart /path/to/local.pez
```

The default profile remains available for comparisons. Chart selection and loading happen in a separate launcher. Only screen frames and their presentation times enter the policy. The model's ONNX metadata selects the lane planner. The same code path runs during replay verification. See [Android setup](ANDROID.md) for prerequisites.

## Training and selection

The [plan](../experiments/hard16/plan.json) selected all 118 numeric ratings of 16 or above from the locked corpus. Free-text chart names sometimes disagree with the numeric field. The original split is retained by song group. Nine previously benchmarked reserved charts were excluded from this round of training and model selection.

1. Fine-tune the existing three-frame visual network on 31,040 rendered examples from 97 charts containing 222,463 playable notes. Use 1,920 examples from 12 validation charts to select the checkpoint. Five epochs used AdamW and a one-cycle schedule.
2. Adapt for four epochs using 3,840 aligned screen sequences from five training charts and 3,104 retained rendered examples. Evaluate against the rendered validation set plus 1,536 real sequences from four validation charts. These recordings are a subset of the full schedule. The 20-minute deadline limited the live capture stage.
3. Interpolate weights halfway between the original transfer checkpoint and the adapted checkpoint. This preserved more timing precision on real video. The raw detector alone still trails the original on some validation metrics. In-game results include the new hand planner.
4. Freeze the weights, controller and solver in [the run manifest](../experiments/hard16/freeze.json). Run once per reserved chart at normal speed with the unmodified Phira 0.8.3 APK in three isolated offline Android 15 guests. Compute accuracy from the game's counters using (Perfect + 0.65 × Good) / notes. The primary mean weights each completed chart equally.

The [planner](../phiramind/expert.py) chooses a comfortable point along the note's lane, reserves individual fingers and keeps held pads planted until the lane moves. The [physical solver](BIOMECHANICS.md), hand dimensions, 210 mm field, 83 ms preparation rule, fingertip recovery, speed and joint limits stayed fixed. The 8-finger rig includes passive thumbs. This is a mechanical approximation of a tabletop player. Physical-device timing and human biomechanics have not been independently validated.

All eight completed reserved plays were re-inferred from their video frames and capture scheduling flags. The check reproduced the actual Android packet positions and pose hashes. The [audit](../experiments/hard16/audits.json) covers 63,716 poses, 29,855 packets and 133,257 mesh samples with zero observed finger intersections. The minimum dwell was 34.027 ms and minimum repeat lift was 2.486 mm. These measurements describe the recorded runs. See the [scorecard](../experiments/hard16/results.json) for individual results.

## Reproduce

Prepare the original motion cache and atlas following [training setup](TRAINING.md). Use the local baseline recordings in the delivered Hard16/Captures folder. Dependencies come from the train and dev extras. The trained checkpoint is included for continued work.

```bash
python -m scripts.train_hard DATA data/Hard16/Captures runs/hard-training --atlas build/phira/assets/respack
python -m scripts.hard_panel manifest runs/hard.jsonl
python -m scripts.hard_results data/Hard16
python -m scripts.pose_audit data/Hard16/Evidence/*
python -m pytest -q
```

For the exact original launcher use commit `3b9f0b4`. The archived reverse patch reconstructs its pre-diagnostic gameplay gate. Later source changes do not alter the frozen controller or weights. Device cadence varies and identical live scores are not guaranteed.

# Reproducing PhiraMind

Use the repository root as the working directory. The deployed checkpoints are already trained. This guide describes the offline experiment and how to repeat it.

## Data and isolation

The collector requested public, reviewed charts in the regular division, ordered by difficulty and rating. The corpus is a convenience sample. It does not establish performance on every song, custom appearance, device or latency profile.

| Partition | Charts | Song groups | Playable notes | Role |
| --- | ---: | ---: | ---: | --- |
| Train | 1,087 | 986 | 1,094,865 | Visual demonstrations and timing trajectories |
| Validation | 116 | 100 | 108,035 | Select checkpoints, tune gestures, compare Android runs |
| Test | 93 | 87 | 91,122 | Evaluate one frozen configuration |

Of 1,300 distinct packages, three had fewer than 24 or more than 14,000 playable labels. One exceeded the 1,200,000-record trajectory cap. The four exclusions are listed in [training.json](../experiments/training.json). Every retained chart has an archive digest and a chart digest. The split takes connected components sharing a normalized title, exact music-file hash or exact quantized event sequence. A stable group hash assigns the split. Retitled remixes or different encodings can evade these checks.

The launcher imports the verified package into Phira. It launches a separate player with device, policy and logging arguments and the same session limit for all songs. The player has no song parser, track ID feature, audio input, game hooks or replay input. It uses decoded BGR screens, the stream clock and its own past state. The touch trail in the viewer is composited after capture. Only the offline teacher, evaluation and library tools use chart data.

## Prepare the corpus

The run used macOS arm64, Python 3.11 and PyTorch on MPS. The [environment record](../experiments/training.json) lists versions and seeds. Requirements include a Rust toolchain, Git, platform build tools and room for approximately 8.5 GiB of local packages, 11 GiB of motion arrays, and a reusable 34 GiB frame cache. Leave additional space for the build, models and recordings.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[train,dev]'
bash scripts/build_teacher.sh
python -m phiramind.collect data --manifest experiments/manifest.jsonl --workers 2
python -m phiramind.motion data --workers 4
cmp data/manifest.jsonl experiments/manifest.jsonl
```

For the prepared local collection, `python -m scripts.check_library ../Charts` verifies the original indexes and reads all 1,300 packages, including the four exclusions. It checks separate SHA-256 digests for entire archives and chart files without writing or downloading anything. The indexes include the CSV, so save any spreadsheet edits separately.

To reuse the prepared local downloads, start with a fresh `data` directory and link the adjacent package directory **before** running the collector.

```bash
mkdir -p data
ln -s "$PWD/../Charts/packages" data/packages
```

The collector verifies files already present and retrieves missing packages from their recorded URLs. It stops on changed or unavailable charts. The public catalog may change. To start a different experiment, use a new data directory and `--count 1300` instead of the manifest. Do not combine new charts with the published split or scorecard.

The [Rust teacher](../tools/motion.rs) builds as an example in a separate [pinned Phira checkout](https://github.com/TeamFlos/phira/tree/36d2669e2e3a2c17dba21bf7d1f868d00b1052ce). It samples note and line geometry at 60 Hz. This step does not train on the holdout. The prepared manifest was reproduced byte-for-byte from the retained archives.

## Vision training

```bash
SMOKE=1 WORKERS=3 bash scripts/train_vision.sh data runs/check
WORKERS=8 bash scripts/train_vision.sh data runs/visual
```

The first command exercises each stage for one epoch on three charts per split. It is a pipeline check only. The second trains from scratch. Each command requires a fresh output directory. Use the third positional argument to specify a different local `assets/respack` directory. A failed run retains its scratch folder for diagnosis.

The renderer uses actual chart motion and the default local pack. Backgrounds, lighting and occlusion are simulated. Each stage samples 96 windows per training chart. Each example contains three 256×144 frames and up to 24 labels. Samples include quiet frames, dense patterns and rare gestures. Chart 16711 contributes negative examples only. Its note centers have zero opacity at the teacher's contact frames. The [sample checks](../scripts/check_examples.py) verify every chart ID and frame index, report label counts and re-render representative windows.

| Stage | Changes | Render seed | Fit seed | Epochs | Peak learning rate |
| --- | --- | ---: | ---: | ---: | ---: |
| Base | Motion, lines, note geometry and timing | 905 | 27 | 12 | 0.003 |
| Feedback | Hit effects and repeated hold flashes | 1194 | 91 | 8 | 0.0012 |
| Texture | Decorations and variable line colors | 3364 | 143 | 6 | 0.0008 |
| Optics | Blur, light shifts and color separation | 5093 | 272 | 8 | 0.0006 |
| Contrast | Fades, halos and monochrome passages | 7781 | 481 | 6 | 0.0004 |
| Playable | Use visible decoys as negatives and sample extra training frames near them | 9041 | 824 | 5 | 0.000275 |

Each stage starts with the prior stage's lowest validation loss. AdamW uses batches of 96 and a one-cycle learning rate. There are 56 validation windows per chart for the base stage and 48 for each later stage. The exact weights can vary by accelerator, compiler and library. Use the shipped files for an exact policy. Histories, trainable weights and visual evaluations are in [experiments/visual](../experiments/visual).

The convolutional policy takes BGR frames at approximately −100, −50 and 0 ms, with no future frames. It predicts a 15×36×64 spatial map. Targets include a center score, five classes, subcell offsets, time to contact, time to release, landing displacement, orientation and readiness. The detector uses focal, classification and regression losses. Detection F1 requires the correct class within 3% of the playfield width, matched one-to-one. Timing and position errors use matched near-contact detections. A chart's individual notes can occur in many frames.

## Simultaneous gestures

The spatial head has one class per grid cell. For a flick over a hold, use the additional classifier trained on positive and hard negative patches. It sees color pixels at 48 × 48, rotated according to the predicted lane. The [patch inventory](../experiments/chords/examples.json) covers 64,250 training examples from 1,086 charts. The [validation report](../experiments/chords/fit.json) includes 6,560 examples from 116 charts. At the operating threshold of 0.90 the classifier found 1,896 of 1,981 positives with 15 false positives. These are patch-level figures. The live controller requires five separate frames of support before it merges a gesture.

```bash
python -m phiramind.chord_samples data data/chords --workers 5
python -m phiramind.train_chords data/chords runs/chords
```

The 45,697-parameter model trained for 16 epochs with seed 730 and batch size 192. Epoch eight supplied the checkpoint. Use the [hand guide](FINGERING.md) to inspect a merged contact in a replay.

## Fitted Q timing

```bash
WORKERS=6 bash scripts/train_timing.sh data runs/visual/playable/policy.onnx runs/stopping
```

Each training and validation chart supplies a short rendered trajectory of 300 ticks with some simulated frame loss. The vision policy produces candidate tracks. A 24-feature state summarizes class, confidence, readiness, predicted timing, motion and stability. A two-action network with 64 and 32 hidden units estimates the value of waiting versus acting now. A touch terminates a track. Waiting proceeds to its next observation or ends without reward on track loss. The discount is 0.963 per tick.

The [reward](../phiramind/rewards.py) compares a candidate to the offline demonstrations using type, time and distance. The timing targets lead the displayed contact by 42 ms for taps and holds, 69 ms for flicks and 63 ms for drags. The function ranges from −0.85 to 1. A [fitted Q iteration](../phiramind/train_timing.py) pass bootstraps the wait value from the previous iteration. The best of 28 epochs is chosen by discounted validation return. This is offline reinforcement learning on visual tracks. It does not optimize the game's score directly or train the whole controller end to end.

The controller retains responsibility for assignment and movement. It considers up to eight fingertips in Studio, remembers lift positions, favors the nearer hand and gives a lifted finger time to reach its next contact. Adjacent drag points can share a press. Holds use repeated body detections. Flicks follow a smooth trajectory. These motion constraints are engineered. Human hand trajectories were unavailable for training.

## Learning from Android recordings

### Reuse the original local captures

The prepared Mac includes an optional `../Training` directory. It contains 71 training and 22 validation captures, plus the original failed training states and recovery metadata. No evaluation clips enter the training archive. Run the first command to check the source videos and trace hashes against the published alignment logs. The second repeats the final training stage after corpus preparation. The Android guest can remain closed.

```bash
python -m scripts.recordings verify ../Training
WORKERS=6 bash scripts/train_transfer.sh data runs/transfer-local ../Training/train ../Training/val
```

Use `python -m scripts.recordings pack OUT TRAIN VALIDATION [MORE_VALIDATION ...]` to build this compact local collection from the original recording directories. It checks the published hashes, keeps the raw screen streams and detector traces, and removes device paths and unrelated files. Each split is consolidated into a single list of IDs for loading. The original collection schedule remains in the capture plan.

Rebuilding from the packaged recordings on the training Mac reproduced all 45,440 training windows and 8,448 validation windows. The image, label and source arrays matched the saved [training hashes](../experiments/experience/train.json) and [validation hashes](../experiments/experience/val.json) byte for byte. This checks the inputs to optimization. Model training can still vary across runs.

### Record another set

The [capture plan](../experiments/experience/plan.json) fixes 72 training charts from 72 separate song groups. Four strata distinguish relatively level and mobile lanes and lower and higher note rates. Each contributes 18 charts. The [selection code](../scripts/capture_training.py) uses only training rows and requires a specified manifest and weights. The two pairs of weights under [experience](../experiments/experience) reproduce the capture policies independently of later changes to the deployed model.

Start a reference guest as described below. Run the four training shards in order on that guest or concurrently on four dedicated guests with separate serials. Share a single destination. A previous successful recording is retained.

```bash
for shard in 1 2 3 4; do
  python -m scripts.capture_training run data runs/train-screen --serial emulator-5580 --shard "$shard"
done
python -m scripts.benchmark data runs/val-screen --serial emulator-5580 --split val --details \
  --model experiments/experience/optics.onnx --timing experiments/experience/optics.npz \
  --threshold 0.22 --lead-ms 45 --repeat-ms 79 --q-margin -0.025 --confirm-holds \
  --no-anticipate --no-smooth-landings --no-linked-fingers --no-timing-history \
  --no-merge-flicks --no-hands --drag-confidence 0 --fingers 8 --reach-limit 3.8 \
  --ids 3591 11286 15545 30647 37436 40410 42539 49311 26 7543 10991 13526 51450 \
  2613 13235 14143 15089 21700 41195 47280 67571 69226
WORKERS=6 bash scripts/train_transfer.sh data runs/transfer runs/train-screen runs/val-screen
```

The original validation captures were split across three folders. The script accepts any number of disjoint validation folders after the training folder. These 22 charts are for tuning. The capture measurements can differ with device timing, video codec and host load. The [source checks](../scripts/check_transfer.py) bind each cache to its source recordings, labels and chart IDs. Use a clean cache if the recordings change. For a nonstandard build path set `ATLAS` and `PHIRAMIND_TEACHER` to the local resource pack and Rust binary.

1. Align each recording to the teacher with high-confidence approaching notes. Require at least 80 votes, agreement of 0.38 or better and at most 8 ms median absolute deviation. For a narrower chart, regenerate its geometry at the observed aspect ratio. The model still sees the full guest image.
2. Draw 640 three-frame windows per accepted training song and 384 per validation song. Use real video timestamps for the history and mark ambiguous targets near contact so the loss ignores them. Training can use the chart for supervision. The runtime receives only the screen.
3. Combine the cached Playable windows with the Android windows. Initialize from the Playable checkpoint and fine-tune the entire network for three epochs with seed 317, batches of 96 and a peak learning rate of 0.00016.
4. Fit timing on rendered tracks, then fit a second policy on the union with trajectories from up to 48 seconds of contiguous video per accepted recording. Each track ends within its own source video. Use Android validation to decide between these approaches and fixed lead times.

Only failed training captures are eligible for a recovery run with the matching `--shard` and `--recover ID`. The original evidence remains in place. The script rejects recovery of a completed game or any validation or test chart. Missing media stays missing. No package is rewritten to improve coverage.

The [capture plan](../experiments/experience/plan.json) selected 72 training charts. [71 aligned](../experiments/experience/train.json), including two recovered training captures. Chart 56459 was missing an intro video referenced by its metadata. Its rendered windows remain in the training corpus. The 45,440 Android training windows contained 196,561 supervised targets. Combined with the 104,352 rendered windows, this made 149,792 distinct training examples per epoch. The [third epoch](../experiments/visual/transfer-history.jsonl) had the lowest validation loss on the mixture of 5,568 rendered and 8,448 recorded examples.

At a common confidence threshold of 0.48 the Android recordings show an improvement in detection and a small decrease in timing error. Rendered F1 decreased slightly. Each timing estimate uses only correctly matched detections near contact. The recordings come from the earlier Optics player, so each candidate sees the same screen pixels. These figures cannot predict a game score on their own.

| Validation measure | Playable | Transfer |
| --- | ---: | ---: |
| [Android F1](../experiments/experience/transfer-experience-val.json) | 92.088% | 92.774% |
| Mean absolute time error on Android | 9.93 ms | 9.84 ms |
| Median landing error on Android, as a fraction of field width | 0.466% | 0.453% |
| [Rendered Playable F1](../experiments/visual/transfer-playable-val.json) | 93.672% | 93.552% |

The two validation baselines are [the same Android videos](../experiments/experience/playable-experience-val.json) and [the same rendered examples](../experiments/visual/playable-playable-val.json). The [Transfer checkpoint](../experiments/visual/transfer.pt) and its [ONNX export](../experiments/experience/transfer.onnx) can be used independently of the deployed defaults.

### Which timing policy should press?

Two separately trained timing policies use the same Transfer visual model. The second adds [training trajectories](../experiments/timing/transfer-train-sources.json) from 71 Android sessions and [validation trajectories](../experiments/timing/transfer-val-sources.json) from 22 different charts. Repeated screen observations belong to a single track until contact or track loss.

| Training source | Training states | Training tracks | Validation tracks | Fixed return | Best fitted return | Epoch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Rendered](../experiments/timing/transfer-rendered-fit.json) | 631,278 | 57,908 | 6,715 | 0.386888 | 0.402529 | 28 |
| [Rendered and Android](../experiments/timing/transfer-mixed-fit.json) | 941,355 | 88,472 | 19,604 | 0.348195 | 0.366010 | 20 |

Compare returns within each row. The second evaluation includes 12,889 more tracks. For that mixture, nonpositive rewarded contacts fell from 792 to 365 and positive ones rose from 11,686 to 11,714. Some tracks expire without a contact. Timing selection in a live game also depends on tracking, hand availability and frame delays. The [rendered weights](../experiments/experience/transfer-rendered.npz) and [mixed weights](../experiments/experience/transfer-mixed.npz) both require the Transfer vision model.

## Android validation

Use the reference display, default appearance, normal speed and offline Guest mode. In a second terminal with the same Python environment active, start a dedicated Android 15 guest. Leave it running for the benchmark.

```bash
python -m scripts.offline_device --port 5580
```

Once the home screen is visible, a short validation run can compare controllers. Use unique output folders. The strict benchmark expects the official scrcpy 4.1 server installed locally or set in `SCRCPY_SERVER_PATH`.

```bash
python -m scripts.benchmark data runs/val-fixed --serial emulator-5580 --split val --ids 3591 11286 --fixed --details
python -m scripts.benchmark data runs/val-timing --serial emulator-5580 --split val --ids 3591 11286 --timing --details
python -m scripts.results runs/val-timing --audit --out runs/val-timing.json
python -m scripts.review runs/val-timing runs/val-timing.json runs/review
```

Inspect each screenshot before accepting a score. The automatic reader checks total judgments and the score formula. Ambiguous rows are marked for review. The trace audit replays each contact's lifecycle and counts large jumps. All results are local. Time spent on decoding, Android input dispatch and game presentation falls outside the reported model and controller processing time.

### Earlier timing comparison

Before enabling linked finger positions and timing history, the [fixed profile](../experiments/validation/transfer-smooth.json) averaged 97.41% on 22 validation charts. The [fitted policy](../experiments/validation/transfer-mixed.json) averaged 97.05%. Both used smooth landings. During this earlier comparison, the last process inherited a new default for timing history. The [original trial record](../experiments/validation/transfer-mixed-deviation.json) preserves chart 51450 with the incorrect setting and its result of 91.81%. The comparison uses a single replacement with timing history explicitly disabled, scoring 92.53%. This correction did not affect the two subsequent selection runs or the reserved test split. The earlier launcher's missing `timing_history` field means false.

### Choosing the release configuration

The last comparison uses the same 22 validation charts, the Transfer network, the overlap classifier, eight linked fingers, a 210 mm playfield and motion history. It compares two profiles as a whole. Their confidence and repeat thresholds differ along with the timing policy.

| Option | Timing | Minimum confidence | Repeat interval | Q margin |
| --- | --- | ---: | ---: | ---: |
| `--fixed` | 45 ms base lead, adjusted by gesture | 0.48 | 79 ms | Unused |
| `--timing` | Fitted Q on rendered and Android tracks | 0.30 | 65 ms | −0.025 |

The [selection rule](../scripts/selection.py) favors fewer violations of the six host contact constraints, then more completed songs, then greater mean game accuracy with equal weight per chart. Exact ties favor fixed lead times. The paired comparison resamples whole song groups 10,000 times. It describes this tuning panel and cannot establish a general advantage on new music.

On the [final paired panel](../experiments/validation/selection.json), both profiles completed 22 of 22 charts and passed all six contact checks. The fixed profile averaged **97.76%** and the fitted profile averaged **97.12%**. Fixed timing scored higher on 15 charts, the learned profile scored higher on six and one tied. The mean advantage for fixed timing was 0.64 percentage points with a paired song-group bootstrap interval of +0.15 to +1.22. The median of the displayed error magnitudes was 26.5 ms for fixed timing and 28.0 ms for learned timing. This comparison includes the differing confidence and repeat thresholds. The return improvement during offline Q training did not carry over to a higher game accuracy on this panel.

The release therefore defaults to `--fixed`. Both modes use the same learned visual predictions, including the estimated time remaining to contact. Recompute the decision with `python -m scripts.selection`. The tests check both modes against the recorded model hashes and settings.

Use `python -m scripts.rehearse runs/val-fixed --exact --out runs/replayed.json` to reproduce actions, gestures, forecast positions and combined hold strokes from recorded detections. This requires a detailed trial and its original controller. To measure contact motion independently use `python -m scripts.hand_audit runs/val-fixed --dispatch`. A rehearsal holds the visual observations fixed. Only a live run can change the game's judgment.

### Chart patterns

The [pattern breakdown](../scripts/patterns.py) reuses the same four groups as the training capture plan. The first axis measures the share of note heads close to horizontal at contact, using `abs(sin(angle)) < 0.05` or approximately 2.9°. A share of 75% or more qualifies as mostly horizontal. The second axis divides note count by seconds from chart time zero through the last note end. Higher density means more than 5.4 notes per second. An angled note can be stationary, and a horizontal note can move. These are descriptive groups. Comparing them does not isolate the causal effect of angle, speed or difficulty.

Only the offline report sees these measurements. In **Results**, expand **Compare note angles and density**. Select any group to show its songs, then open a result or replay. Group accuracy weights completed charts equally and the timing figure is the median of Phira's displayed errors.

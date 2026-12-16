# How to check a PhiraMind run

## Reserved Android results

The [protocol](../experiments/holdout/protocol.json) was committed at [752bfbd](https://github.com/UnoxyRich/PhiraMind/commit/752bfbd5ce5c9f4fc990be2b6f14d6910e3c062c) before the first trial. Each of the 93 reserved charts had one attempt. Three separate guests used the same player, fixed timing rule, 210 mm simulated field and eight available fingertips. Each guest ran Phira 0.8.3 offline at normal speed with 960 × 540 frames. The original 93 attempts remain in the [scorecard](../experiments/holdout/results.json).

| Measure | Observed result |
| --- | ---: |
| Completed charts | 90 of 93 (96.77%) |
| Mean accuracy, completed charts | 97.61% |
| 95% interval for that mean, 84 completed song groups | 96.95% to 98.20% |
| Median chart accuracy | 98.78% |
| Pooled accuracy across 86,064 judged notes | 98.03% |
| Perfect / Good / Bad / Miss | 84,125 / 372 / 97 / 1,470 |
| Full combo / All Perfect | 5 / 4 |
| Charts at or above 99% accuracy | 38 |
| Median displayed error | ±29.5 ms |

Counting every incomplete chart as zero gives **94.47%** across all 93 attempts. This sensitivity calculation assigns a penalty. Phira did not provide scores for those three attempts.

We decoded 914,360 silent video frames from all 90 completed runs. With the [recorded schedule](../experiments/holdout/contacts/index.json), 844,659 frames went through the controller. The [second inference pass](../experiments/holdout/pixels.json) reproduced all 271,697 touch events, 71,737 presses, their integer coordinates and the saved approach estimates. This checks deterministic decisions under the same frame selection and visual gate boundaries. It does not rerun Android or reconstruct the host's real-time dispatch delays. CI checks the scorecard, replay ledger and compact movement files. The full video check runs locally.

Each completed result was also transcribed from [blind image crops](../experiments/holdout/readings.json) with the automated predictions hidden. The [two manual reviews](../experiments/holdout/reviewed.json) preserve the original screenshot hashes. The four million-point runs were **Lay Down** (24135, 745 notes), **熱帯夜の祭り (feat. Pica)** (40870, 779), **圣诞星** (50300, 777) and **I Can t Wait** (50338, 473). The lowest completed accuracy was 80.80% on **Pure Imagination** (44592, 125 notes).

| [Chart grouping](../experiments/holdout/patterns.json) | Completed | Mean accuracy |
| --- | ---: | ---: |
| Mostly horizontal, up to 5.4 notes/s | 29 / 30 | 97.59% |
| Mostly horizontal, above 5.4 notes/s | 24 / 25 | 98.14% |
| More tilted, up to 5.4 notes/s | 18 / 18 | 96.34% |
| More tilted, above 5.4 notes/s | 19 / 20 | 98.20% |

The horizontal group uses a 75% threshold on the manifest's flat-note fraction. Groups differ in visual effects, timing and many other characteristics. The comparisons describe these charts and do not establish that extra density makes a chart easier.

### Incomplete recordings

- [35826](../experiments/holdout/interrupted/35826/status.json) lost gameplay recognition after 323 presses. An inset interface and a bright line resembled an ending screen. Playback stopped before the song finished.
- [46535](../experiments/holdout/interrupted/46535/status.json) showed a pale scene with no recognized pause icon. The player waited 45 seconds and never pressed a note.
- [52943](../experiments/holdout/interrupted/52943/status.json) used a custom bottom progress bar without a recognized pause icon. It also timed out with zero note presses.

The prepared folder's **Results.html** includes the failed attempts and links to their recordings. Incomplete trials contribute to coverage. They do not contribute partial notes, motion or timing to the completed-run aggregates.

### Changes after the reserved run

Studio now checks the playhead and score inside an inset interface after it detects consistent motion. A second path recognizes a pale top bar accompanied by seven score digits when the pause icon is absent. The live player also normalizes bright, low-contrast images before inference. The learned weights, finger planner and timing settings are unchanged. The updated player can still miss a custom interface with neither a recognizable pause icon nor a top progress bar.

We evaluated the changes on two original calibration exercises. The old player [timed out](../experiments/calibration/daylight-control.json) on the 48-note Daylight drill. With the new interface detector and the previous image processing, it got [12 Perfect and 36 Miss](../experiments/calibration/daylight-session/session.json). With contrast adjustment it got [48 Perfect](../experiments/calibration/daylight-normalized/session.json). The new player also got [270 Perfect](../experiments/calibration/inset-session/session.json) on a 3∶2 version of Relay. These small exercises measure particular failure modes. None of the reserved charts were retried.

Generate the exercises or verify their recorded inputs with the following commands. The last command needs the adjacent local video archive.

```bash
python -m scripts.gate_drill daylight runs/Daylight.pez
python -m scripts.gate_drill inset runs/Inset-Relay.pez
./"Play PhiraMind.command" --chart runs/Daylight.pez
python -m scripts.pixel_check experiments/calibration/daylight-normalized --clip ../Evidence/calibration/daylight-normalized.mp4
```

## Additional validation with the updated player

We [scheduled](../experiments/validation/additional-plan.json) the 94 validation charts outside the original 22-song comparison and attempted each once. These use the updated HUD and contrast handling described above. The model weights and hand settings stayed fixed. This is a separate validation set. Its chart mix and host load differ from the reserved run.

| [First attempts](../experiments/validation/extended/results.json) | Result |
| --- | ---: |
| Charts completed | 93 / 94 |
| Mean completed accuracy | 93.07% |
| 95% interval for that mean across 80 song groups | 90.38–95.29% |
| Median chart accuracy | 96.97% |
| Pooled accuracy | 93.76% |
| Perfect / Good / Bad / Miss | 77,027 / 1,163 / 234 / 4,535 |
| Median displayed timing error | ±48 ms |

All 93 completed scores have [blind transcriptions](../experiments/validation/extended/results-readings.json). The [hand audit](../experiments/validation/extended/hands.json) counted 68,311 presses with no failures across the six contact checks. The [pixel replay](../experiments/validation/extended/pixels.json) matched 239,925 touch events on 752,256 controller frames. Open **Evidence/Additional/Results.html** beside the delivered benchmark to inspect the original scores and replays.

### Low frame rates

When several guests and video checks shared the Mac, the controller sometimes processed too few frames to react in time. We [specified a follow-up](../experiments/validation/load-plan.json) for every completed trial below 40 controller frames per elapsed second in the additional panel and the 22-song phone panel. The cutoff uses the whole interval, including interruptions. It measures neither game display FPS nor touch latency.

All nine qualifying trials received one repeat each. Their mean accuracy rose from 60.67% to 94.99% as the median rate went from 26.9 to 47.3 Hz. The 85 original additional trials at or above the cutoff averaged 96.00%. Each of the [nine pairs](../experiments/validation/load-summary.json) used the original version, weights and device profile. Repeats stayed separate from the two source panels.

| Chart | Controller Hz, first → repeat | Accuracy, first → repeat |
| --- | ---: | ---: |
| 51450 · phone | 12.7 → 35.9 | 50.16% → 90.50% |
| 901 | 39.2 → 50.1 | 76.19% → 96.43% |
| 4764 | 26.9 → 47.4 | 58.80% → 94.74% |
| 4946 | 19.5 → 48.9 | 45.71% → 97.07% |
| 10104 | 25.1 → 51.5 | 50.41% → 95.83% |
| 16640 | 18.8 → 44.9 | 30.10% → 96.00% |
| 20400 | 38.1 → 46.9 | 77.17% → 96.94% |
| 26091 | 29.9 → 47.3 | 65.95% → 93.80% |
| 28906 | 37.3 → 40.1 | 91.50% → 93.62% |

We varied the number and scheduling priority of video workers as the emulators finished. This departed from the plan to keep all verification work at background priority throughout. Neither load nor the sequence of captured frames was controlled. These pairs show sensitivity to the test conditions and cannot identify the effect of any one scheduling change. For normal play, use a single guest and close heavy jobs.

### Unresolved pale inset field

On chart **54890**, the first attempt lost gameplay evidence after 51 presses. The [partial trace](../experiments/validation/extended/interrupted/54890/status.json) shows the controller releasing at 83.77 s and watching for another 19.59 s without resuming. No score was captured. This remains the one incomplete additional trial.

We [compared](../experiments/validation/bright/plan.json) the released controller to a [candidate patch](../experiments/validation/bright/candidate.patch) that also searched for the progress bar inside an already detected narrow field. The [reference](../experiments/validation/bright/reference.json) processed 2,586 controller frames and scored 2.32%. The [candidate](../experiments/validation/bright/candidate.json) processed 4,165 and scored 1.95%. Both missed 180 of 185 notes. Better continuity alone did not yield a usable performance on this chart. We rejected the patch. These diagnostics are excluded from all first-attempt statistics.

To check the extra results in a checkout, run

```bash
python -m pytest -q tests/test_protocol.py tests/test_load_study.py tests/test_check_release.py
python -m scripts.load_study compare --out load-comparison.json
cmp experiments/validation/load-summary.json load-comparison.json
```

To rerun inference using the additional local recordings, use

```bash
python -m scripts.pixel_check experiments/validation/extended --movies ../Evidence/Additional/Evidence/test --out validation-replay.json
cmp experiments/validation/extended/pixels.json validation-replay.json
```

## Three questions

1. **What did Phira award?** The reference is the result screen in an unmodified Phira 0.8.3 Android guest. The launcher stores the score, judgments, maximum combo and displayed timing error. The agent sees none of this while choosing touches.
2. **What did the host send?** Each pointer has an ordered stream of presses, moves and releases. The [movement audit](FINGERING.md) uses actual integer target pixels and host send times. It also checks proposed approaches on the separate video clock.
3. **Can the screen explain the decisions?** The pixel replay runs the same visual networks and controller on the silent recording, using the original frame schedule. It checks every generated contact, its destination and the recorded approach positions. This does not measure Android input latency or repeat the game itself.

## Read the scorecard

Every chart in the reserved split is scheduled once. An interruption remains visible. Coverage reports completed charts divided by scheduled charts. The primary accuracy is the arithmetic mean of completed chart accuracies. Phira weights a Perfect by 1, a Good by 0.65 and a Bad or Miss by 0, then divides by the number of judged notes. Pooled accuracy instead weights notes equally across songs. Perfect rate is the total number of Perfect judgments divided by total judgments.

Score on the million-point scale depends on combo as well as accuracy. A full combo permits Good judgments. An All Perfect run also requires every judgment to be Perfect. The median displayed timing error summarizes the ± values on the game screens. It is a different quantity from absolute time prediction error on labeled images, host processing time per frame, and physical input latency.

The interval on mean accuracy resamples whole song groups with replacement 10,000 times. Remixes can still be related despite the grouping rules. This interval describes variation among songs in the sample and does not capture device-to-device variation or repeated plays. See the [training guide](TRAINING.md) for the split, training history and validation selection rule.

## Check an existing archive

Run the following in a checkout containing the completed results. The first check works without song archives, recordings or a connected phone. It recomputes scores, note group summaries, controller schedules, compact event counts, travel, hand spacing and approach statistics. It checks the stored pixel replay ledger against those files.

```bash
python -m scripts.check_release
python -m scripts.presses experiments/holdout --csv presses.csv --approaches approaches.json
```

The local delivery also contains the original, silent screen recordings and screenshots. The next commands check their hashes, rerun vision and control, and compare the resulting ledger. Exact numerical identity can depend on the inference libraries and hardware.

```bash
python -m scripts.check_release --media ../Evidence/test
python -m scripts.pixel_check experiments/holdout --movies ../Evidence/test --workers 4 --out replay.json
cmp experiments/holdout/pixels.json replay.json
```

Long validations can replay completed recordings in batches while the game is still playing later songs. Each batch needs its own `results.json`, `contacts/` and `pixels.json` from the same settings. Once the final archive is ready, use `python -m scripts.pixel_check runs/full --combine runs/early runs/late --out runs/full/pixels.json`. It checks the original index hashes, settings, timings, movie and touch digests for each recording and requires every completed trial exactly once. A single run of `--movies` over the complete set should produce the same ledger.

## Run an independent replication

Prepare the chart packages and Android emulator as described in [Training](TRAINING.md). Use a new output directory for the replication. The commands below create a separate copy of the original player and check all its hashes against the frozen protocol. The current player remains in place. The commands use a single dedicated guest for all shards, in sequence. Separate managed guests can run distinct shards concurrently if the host has sufficient capacity. The number and assignment of shards are part of the protocol.

```bash
raw=runs/replication
out=runs/replication-report
here="$PWD"
python -m scripts.reference runs/frozen
mkdir -p "$out"
cp experiments/holdout/protocol.json "$out/"
for shard in $(python -c 'import json; print(*(s["shard"] for s in json.load(open("experiments/holdout/protocol.json"))["shards"]))'); do
  (cd runs/frozen && python -m scripts.protocol run "$here/data" "$here/$raw" --serial emulator-5580 --shard "$shard") || exit 1
done
python -m scripts.results "$raw" --audit --out "$out/results.json"
python -m scripts.review "$raw" "$out/results.json" "$out/screens" --blind
```

The launcher checks the runtime and model hashes before each new song. A fresh process receives only the device, model and control options, plus a recording destination. The time limit is common to all songs. Reopening the same destination preserves prior trials. Video capture, Android scheduling and the game clock introduce run-to-run variation.

Read the original digits on each sheet. Prepare a text file with one space-separated row per completed chart, in the order `id score perfect good bad miss max_combo error_ms`. Use the positive magnitude of the displayed error. Keep the automatic readout hidden until the transcription is complete. The transcription tool binds each row to its screenshot SHA-256. A row marked for review requires a separate JSON array of reviewed rows with the screenshot hash, judgment counts, score, ID and the reason for a manual reading. Add `--reviewed path/to/reviewed.json` to the second scoring command when applicable.

```bash
python -m scripts.transcribe "$out/results.json" "$out/readings.json" < screen-readings.txt
python -m scripts.results "$raw" --audit --readings "$out/readings.json" --out "$out/results.json"
python -m scripts.protocol verify "$out/results.json"
python -m scripts.hand_audit "$raw" --dispatch --out "$out/hands.json"
python -m scripts.patterns "$out/results.json" "$out/patterns.json"
python -m scripts.contact_log "$raw" "$out/results.json" "$out/contacts" --movies "$out/Evidence/test"
python -m scripts.presses "$out" --csv "$out/Presses.csv" --approaches "$out/approaches.json"
python -m scripts.pixel_check "$out" --movies "$out/Evidence/test" --out "$out/pixels.json"
python -m scripts.report "$out" --report "$out/results.json" --captures "$raw"
python -m scripts.check_release --directory "$out" --media "$out/Evidence/test"
```

Open `Results.html` in the replication report directory. Keep the adjacent Evidence folder available for video and result screens. The contact overlay also supports a trace-only view when videos are missing.

## Evaluate the visual model on rendered scenes

[The visual evaluation](../experiments/holdout/visual.json) used 48 windows per test chart, each containing three frames. These 4,464 windows are simulated views of chart motion. Backgrounds, hit flashes, lighting, occlusion and shaders can differ from the Android recordings. Sampling favors times near a note and includes randomly timed frames. The resulting label counts should not be treated as a census of the songs.

The [matcher](../phiramind/evaluate.py) considers predictions in descending confidence order. A prediction must be within 3% of screen width and have the same type as a reference. Each reference can be used once. The table pools detections across windows. Scores describe the raw detector. The live agent tracks observations over time and takes hand position and timing into account.

| Confidence | Precision | Recall | F1 | Near-contact matches | Median absolute time error | Median landing error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.30 | 94.78% | 93.15% | 93.96% | 6,976 of 7,755 | 5.10 ms | 0.47% of field width |
| 0.48 | 97.58% | 91.01% | 94.18% | 6,775 of 7,755 | 4.99 ms | 0.46% of field width |

Near-contact labels range from 150 ms before to 40 ms after the scheduled landing and exclude sustained bodies. Only matched predictions contribute to time and position errors. At 0.48 confidence, the median position error corresponds to 0.96 mm on a simulated 210 mm field. The 90th percentile was 4.59 mm. These figures describe the predicted landing, which can differ from where a finger touches. The detector's F1 at that confidence was highest on taps (98.32%) and lowest on drags (89.15%). The setting for the player was chosen on the separate validation panel.

To reproduce the window set, finish corpus preparation in [Training](TRAINING.md). Use the same local Phira assets as in the training runs. The commands below render twice into separate directories. The [evidence file](../experiments/holdout/visual-examples.json) records hashes for every array. The audit checks chart IDs and source times, pixel and label equality across the two runs and the reported detection counts. Image processing libraries can produce different bytes on other machines.

```bash
atlas=build/phira/assets/respack
for workers in 2 1; do
  python -m phiramind.samples data --manifest experiments/manifest.jsonl \
    --dest "runs/test-render-$workers" --split test --workers "$workers" \
    --seed 9041 --count 48 --atlas "$atlas" \
    --effects --decorations --shaders --fades --playable-only
done
python -m phiramind.evaluate phiramind/models/policy.onnx \
  runs/test-render-2/test runs/test-visual.json --thresholds .30 .48
python -m scripts.check_visual runs/test-render-2/test runs/test-render-1/test \
  runs/test-examples.json --scores runs/test-visual.json
cmp runs/test-examples.json experiments/holdout/visual-examples.json
cmp runs/test-visual.json experiments/holdout/visual.json
```

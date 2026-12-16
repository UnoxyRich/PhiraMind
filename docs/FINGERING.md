# From a screen cue to a fingertip

The controller models two hands resting over a landscape screen on a table. The learned policy estimates what is approaching. A geometry and timing model chooses which finger can play it. Its limits are engineering assumptions. We have no human motion capture, pressure measurements or demonstration logs from players. A passing audit shows internal consistency with the model and cannot establish that a movement looks or feels natural to everyone.

The default player now runs the [articulated hand solver](BIOMECHANICS.md) on each observation before dispatch. The 3D view exposes the same poses. The older tables and paired studies below describe the planner used to collect those touch logs. Their span and travel checks remain useful approximations. They omit the full pose and cannot establish that every finger can reach the target. Use `--no-anatomical` to compare that planner.

## Try it

In **PhiraMind Studio**, choose **Relay**, **Tablet · 210 mm** and **8 fingers**. Enable **Approach** during play. Solid rings mark contacts. Dashed rings show where the planner estimates a free fingertip is moving. Android receives only contacts. Open **Finger study** after play and select **Hold + flick**. Step through the examples at quarter speed, then choose a specific finger in the chart. The available shortcuts reflect gestures actually played in that run.

For a smaller field, select **Phone · 148 mm** and **4 fingers**. This still assumes two hands over a tabletop phone. The two-finger preset uses the index fingers. The presets do not model holding the phone with two thumbs. The available finger count is a ceiling. A simple passage may use fewer.

Choose **Measure a screen…** in the width menu to use measurements from a specific display. Enter the width and height of the illuminated rectangle in landscape orientation, excluding the bezel. Phira centers a 16∶9 field. The active width is the smaller of the full width and 16/9 times the height. On a 150 × 67.5 mm display, each side margin is 15 mm and the field measures 120 × 67.5 mm. If you measured the field directly, enter its width alone. Studio rounds to the nearest whole millimeter and accepts widths of 110–360 mm.

The preview shows a reference reach of 50 mm. This covers about 42% of a 120 mm field and 24% of a 210 mm field. The setting changes the simulated travel budget, spacing and finger choice. It keeps the guest's resolution and the network inputs the same. A real Android device needs its own latency checks.

Open **Explore landing positions** in a touch replay. The map plots every selected press on a 20 mm grid in the active playfield. Purple marks the left hand and green marks the right. The white ring selects one landing. A dashed segment measures straight-line distance from that finger's previous lift, while the solid gold trace follows its contact stroke. The segment cannot tell us the true path above the screen.

Click a dot to seek to that moment. Click it again to cycle through presses at the same location. The left and right arrows on the focused map inspect individual fingers, including chord members sharing a video frame. Home and End select the first and last matching presses. Filtering by digit or technique updates the map, counts and playback together.

Open **Compare finger travel** and step through **Anchored holds**. For each press the table shows the finger that played, fingers already on the glass, and the time available to travel from each free finger's last lift to that same point. **Too soon** means the travel budget exceeds the elapsed time. **In time** checks travel alone. **No lift yet** means there is no previous contact from which to measure travel. Two events with the same timestamp are processed in the order they were sent.

Select a finger label in the table to check what would happen if it tried to play the same pixel. The explanation checks pad separation, finger ordering, span and wrist movement using the sent coordinates and the position of each active contact just before the press. It reports the first obstacle it finds. A finger that passes may still be poorly positioned for the upcoming notes. The live planner can also adjust the landing along a lane.

In **Start here.html**, open **Tap under a hold**. At press 112 in Lay Down, the left index traveled 75.2 mm while the right middle stayed down. The right index had enough time to get there. Select **R1** to see the problem. The target is 84.1 mm from the held finger, well beyond the model's 51 mm span between adjacent digits. In **Play with eight fingers**, the left little finger is the only free digit. It lands 10.3 mm from the left ring finger.

| Label | Left / right pointer IDs | Typical role |
| --- | --- | --- |
| L1 / R1 | 0 / 1 | Index fingers for inside notes and quick leads |
| L2 / R2 | 2 / 3 | Middle fingers for alternation and chords |
| L3 / R3 | 4 / 5 | Ring fingers for outer anchors and wide chords |
| L4 / R4 | 6 / 7 | Little fingers for added span or occupied neighbors |

Use **Download presses (CSV)** in a study for a row per contact, ordered by press time. Each row identifies the finger and its gesture, landing pixel, millimeters from the playfield corner, prior lift, minimum travel time, duration and on-glass distance. The chart ID stays blank in standalone studies. Timing of contact and release uses the host send clock. The final forecast uses the video clock. A roll, chord, or anchored hold describes the relationship to other contacts. A single press can participate in more than one technique. The CSV is generated locally and requires no network connection.

### Check the four Studio presets

These are single runs for checking the controls. Slipstream and Relay are original calibration exercises. BenzenE (10875) belongs to the training split. The songs differ, so their scores cannot establish a ranking of finger counts. The local **Start here.html** page links to the four interactive studies.

| Fingers available | Active field | Chart | Presses | Perfect judgments | In-game accuracy |
| ---: | ---: | --- | ---: | ---: | ---: |
| [2](../experiments/calibration/two/session.json) | 148 mm | Slipstream | 137 | 168 / 168 | 100% |
| [4](../experiments/calibration/phone/session.json) | 148 mm | Relay | 222 | 270 / 270 | 100% |
| [6](../experiments/calibration/six/session.json) | 180 mm | BenzenE | 736 | 774 / 819 | 94.58% |
| [8](../experiments/calibration/relay/session.json) | 210 mm | Relay | 222 | 270 / 270 | 100% |

On Slipstream, the left index played 68 times and the right index 69. On BenzenE the index, middle and ring fingers on both hands participated, with at most three fingers down simultaneously. The two Relay runs used up to four contacts at once. For a true eight-contact chord, select **Play with eight fingers** in the guide.

The two- and six-finger runs used the updated player through Studio. To repeat the custom-size example, select **Measure a screen…**, enter 180 mm as the active field width, leave the optional height empty, select **6 fingers** and search for **10875**. Recompute the saved decisions from the prepared video with `python -m scripts.pixel_check experiments/calibration/six --clip ../Evidence/Six-finger-study.mp4`.

### Find a technique across songs

Open **Benchmark → Find finger techniques**. Choose a movement to rank songs by the number of matching presses. Open a song to jump to the first example, then step between examples with ‹ and ›. The angle and density filter, text search and grade filter still apply. Click the selected movement again or close its panel to return to the full list. **Result screen** switches back to the game's judgments when a screenshot is installed.

| Movement | Criterion on the host send clock |
| --- | --- |
| Finger rolls | A tap used a different finger from a nearby tap 50–157 ms earlier and less than 13 mm away. |
| Chords | Another finger pressed within 35 ms. Both presses count. |
| Anchored holds | A different finger had been holding for more than 55 ms when this press began. |
| Hold + flick | A single press started a combined sweep and hold. |
| Long slides | One drag covered at least 24 mm on glass. |
| Wide reaches | A finger landed at least 50 mm from its own last lift. |

A quick repeat in the aggregate audit includes same-finger taps. The roll filter shows only the ones that switched fingers. The audit counts any press during a hold. The replay's 55 ms threshold distinguishes an established hold from a simultaneous chord. These categories describe what the controller attempted. The game supplies no individual judgment labels in this log.

### Examine the same part of the screen across songs

Open **Benchmark → Where fingers landed**. Purple cells contain left-hand presses and green cells contain right-hand presses. The map uses the first transmitted pixel of each press. The grid spacing is 20 mm. Counts use a logarithmic brightness scale relative to the most populated cell in the current selection. Use the numeric counts to compare selections.

Select **Wide reaches** under **Find finger techniques** and choose a hand or finger on the map. The map follows the song filters, including the search box. Selecting a location on the map narrows the statistics to presses within 10 mm of that point. Coordinates start in the top left of the active playfield. The median and 95th percentile use the distance from each finger's own last lift. A finger's first press in a song is counted without adding a distance.

Use **Replay nearest press** to inspect the white dot in the original song. Two fingers can land in the same frame. Replay uses the individual packet order to select the right one. Arrow keys move the area by 5 mm. Enter opens the replay and Escape clears the selection when focused on the map.

### Compare the same passage on two sizes

Run `python -m scripts.pairs ../Compare-hands.html` to compare the two perfect Relay calibrations. The [matcher](../scripts/pairs.py) aligns both traces at the first press. It pairs the same gesture class within 50 ms of elapsed video time and 38.4 pixels of landing distance. It requires a unique match in both directions. The eight drag starts in each run are excluded because handoffs can split one slide at different locations.

The assigned hand agreed on all 214 matches. The digit changed on 28 taps, seven flicks and three hold starts. The largest reach change among those switches with a known previous lift on each side occurred on press 81. A middle finger on the tablet moved 1.1 mm from its previous release. An index finger on the phone moved 37.4 mm and had 601 ms to do it. Both choices met the travel budget. Field size and available digits changed together and the plays ran separately, so the comparison cannot isolate a single cause.

The optional clips are `Evidence/Finger-study.mp4` and `Evidence/Phone-study.mp4` next to the generated page. The builder checks their hashes. It links each landing to the corresponding press inside the full HTML study when present.

### Same songs on two layouts

The [phone](../experiments/validation/phone-panel.json) and [tablet](../experiments/validation/transfer-linked.json) settings each completed all 22 validation songs in the original comparison panel. These are separate live plays at 960 × 540, with the same visual weights and timing policy. Both the simulated scale and finger count changed. Capture rate and the timing of the game also varied.

| Observed measure | Tablet, 210 mm and 8 fingers | Phone, 148 mm and 4 fingers |
| --- | ---: | ---: |
| Mean accuracy, all 22 | 97.76% | 95.07% |
| Presses | 20,149 | 19,545 |
| Rapid repeats with a different finger | 943 / 987 | 910 / 1,082 |
| Median reach from previous lift | 14.2 mm | 14.6 mm |
| 95th percentile reach | 53.4 mm | 47.1 mm |
| Median tap duration | 64.5 ms | 52.8 ms |
| Presses while holding with another finger | 4,993 | 4,399 |

The [paired comparison](../experiments/validation/matched/summary.json) found a mean accuracy change of −2.69 percentage points going from tablet to phone. A low-rate phone run on chart 51450 had only 12.7 controller frames/s, 50.16% accuracy and unusually short and long taps (6.5 ms to 1,293 ms). Its full result remains in the table above. The other 21 songs averaged 97.97% and 97.21%, respectively. On charts 37436 and 51450, the phone's four judgment counters summed to one more than the displayed chart size. The [manual transcriptions](../experiments/validation/phone-panel-reviewed.json) retain every counter and use the on-screen denominator, verified against the score and accuracy. Press and timing metrics in the [host audit](../experiments/validation/phone-panel-host.json) do not depend on the judgment counts.

For matching, we estimated one offset per song using the densest 50 ms interval of nearby same-gesture pairs. We then required unique matches in both directions within 50 ms and 4% of the 960-pixel width. Finger identity, travel and score play no role in matching. Drag handoffs are omitted because one finger can follow a chain while several fingers can take turns on the same chain. We require at least 12 pairs and at least half of the smaller non-drag press count. Chart 51450 did not pass. Its original contacts remain in both archives.

On the other 21 songs there were 17,311 eligible tablet presses and 17,026 phone presses. The matching rule retained 15,094 pairs. The controller used a different finger on 5,885 pairs (39.0%). These are approximate press matches. The game reports aggregate judgments without identifying the specific note credited to a contact.

Use `python -m scripts.song_pairs ../Compare-songs.html` in a prepared checkout. Select song 26 and choose **Largest change in reach**. At 98.99 s the right middle finger travels 0.4 mm on the tablet. The phone uses the right index with 217 ms available for a 58.3 mm reach that requires 133 ms under the planner's limits.

We reran inference from the 44 silent recordings, including the song that could not be paired. The [phone ledger](../experiments/validation/matched/phone-verified.json) matched 73,687 events across 188,805 controller frames. The [tablet ledger](../experiments/validation/matched/tablet-verified.json) matched 77,995 events across 199,955 controller frames. Both checks reproduced each event's screen pixel and the saved free-finger positions from the original frame schedule.

### Change one hand setting at a time

We replayed one set of visual predictions from 22 validation recordings through [four layouts](../experiments/validation/geometry.json). With eight fingers available, reducing the field from 210 to 148 mm changed the assigned finger on **5,632 of 18,858** matched presses (29.87%). In 729 cases it changed the hand as well. Keeping the width at 210 mm and reducing the available fingers to four changed **5,615 of 17,161** assignments (32.72%).

| Field width | Available fingers | Presses | Median reach | 95th percentile reach | Alternating rapid taps |
| --- | ---: | ---: | ---: | ---: | ---: |
| 210 mm | 8 | 20,149 | 14.2 mm | 53.3 mm | 95.6% |
| 148 mm | 8 | 20,220 | 12.5 mm | 40.6 mm | 96.9% |
| 210 mm | 4 | 19,184 | 20.4 mm | 64.8 mm | 81.9% |
| 148 mm | 4 | 19,678 | 14.7 mm | 46.6 mm | 85.9% |

The reference layout reproduced all 22 contact and approach hashes. All four layouts passed the six contact checks on the video clock. The table measures planned coordinates and times, so its figures differ slightly from the rounded pixels and host send times above. It contains no new game scores. Different finger limits can cause a note to be skipped, delayed or played as part of a drag.

We matched simultaneous landings only if they came from the same visual frame, shared a gesture type and were within 4% of the field width. Each partner had to be unique in both directions. The two layouts share the same inputs even when a different choice would have changed the next screen in a live game.

The local folder `../Evidence/Observations` holds compressed model predictions, without chart data, screen images or the original actions. To rebuild this analysis from the prepared checkout, run

```bash
mkdir -p runs
python -m scripts.geometry ../Evidence/Observations --workers 2 --out runs/layouts.json
cmp experiments/validation/geometry.json runs/layouts.json
```

## Where to press

This section describes the original planning rules used in the archived studies. On the current player, a proposed target also has to pass the [whole-hand motion checks](BIOMECHANICS.md).

1. Track the note center, angle, expected landing and estimated time remaining. Keep at most one reservation per free digit for cues visible up to 310 ms ahead. Unoccupied digits follow the estimated center of their own hand. An estimate can change as the line moves.
2. Favor index and middle fingers, short travel and relaxed positions. An occupied finger is unavailable. Reserve space on the inside of an outer hold. A quick repeated tap favors a neighbor or the opposite hand.
3. Search near the intended center, favoring offsets perpendicular to the judgment line. A small displacement can make room for another pad without changing the intended lane. Check the distance since the previous lift, the ordering and span of active fingers, and the time available for the wrist to move. If no finger can land, reconsider while the cue remains visible. This can cost a hit.
4. Send a new DOWN for a tap. Continue a moving hold with the same pointer. Keep a drag chain under one contact where practical, including a handoff when the original hand needs to return. A drag passing under an existing hold can use that pad. Curve a flick across the line over several frames.
5. For a combined hold and flick, a separate classifier checks aligned 48 × 48 color crops. The usual rule requires five distinct frames within 215 ms to agree on the overlap near the same predicted time and location. The fingertip presses, sweeps and returns to follow the hold without lifting. This avoids stacking two pointers on the same spot.

## Distance and time

The reference playfield is 16:9. For width W in millimeters and normalized coordinates, travel is W × hypot(Δx, 9Δy / 16). For example, a horizontal jump across half of the 210 mm field requires 105 mm of travel. The same gesture on the 148 mm field covers 74 mm. Width affects assignment and time budgets even with identical video resolution.

The [flight budget](../phiramind/hands.py) uses the peak speed and acceleration of a minimum-jerk trajectory, with zero velocity and acceleration at its endpoints. For straight-line distance d in mm the controller allows at least the largest of these durations in seconds.

- 0.038 for lifting and landing.
- 1.875 × d / 1,150 for peak speed.
- √(10 × d / (√3 × 19,000)) for acceleration.
- d / (3.8 × W) with the default additional reach limit.

The 105 mm jump therefore needs at least 179 ms. The 74 mm jump needs at least 150 ms. The next beat can come sooner, which makes alternating digits useful. These calculations bound a feasible trip. The dashed approach is a separate online prediction that can be redirected. The touchscreen provides no observations during flight.

| Constraint | Model setting |
| --- | --- |
| Minimum center-to-center contact spacing | 9.5 mm, with a 0.56 mm guard before pixel rounding |
| Maximum span of fingers on one hand | 51, 76 or 98 mm for one, two or three finger positions apart |
| Horizontal overlap against natural ordering | Up to 10 mm within a hand and 14 mm across hands |
| Allowance for moving a wrist between neighboring presses | 700 mm/s |
| Maximum on-glass speed | Smaller of 850 mm/s and 3.6 field widths/s |
| Ordinary contact duration | At least 34 ms, with immediate release for cleanup |

The controller shortens tap dwell during rolls and allows a longer touch after a pause. It clips strokes against neighboring contacts and reserves a margin at the screen edges. Small changes come from the musical pattern, visual estimates and available fingers. The planner does not add artificial random misses.

## How to read the evidence

The live log records host packets. The separate [Android delivery test](ANDROID.md) checks which coordinates, movement samples and press durations reached a native activity when those packets were replayed on a test guest.

The trace contains two clocks. The video presentation timestamp identifies which screen led to each choice. The [dispatcher](../phiramind/dispatch.py) separately paces packets on a monotonic clock to handle frames arriving in bursts. Its microsecond timestamps are taken just before the host sends the event. Android delivery and display latency are unmeasured. Simultaneous touches are independent pointers in the same stream.

- **Reach** measures the straight line from this finger's last lift to its next press. A first contact has no prior lift.
- **Lift to press** measures time off the glass, including any rest. **On glass** adds the lengths of consecutive moves while down.
- **Rolls** count nearby taps less than 13 mm apart and 50–157 ms apart that change finger. **Chords** group near-simultaneous presses. **Anchored holds** keep a finger down while another plays.
- **Long slides** travel at least 24 mm in one drag. **Wide reaches** travel at least 50 mm after lifting.
- **Approaches** highlights presses where a free fingertip was forecast at least 24 mm from its final DOWN within the preceding 175 ms. The dashed trace follows consecutive forecasts of the same digit and stops at a missing estimate or a gap over 70 ms. The last step is measured from the previous forecast to the rounded contact pixel on the video clock. Coordinates in millimeters use the selected width and the upper-left corner of the playfield.

For a trial folder created by the benchmark, compare the two clocks directly.

```bash
python -m scripts.hand_audit runs/val --out runs/frame-hands.json
python -m scripts.hand_audit runs/val --dispatch --out runs/sent-hands.json
```

The audit counts short flights, infeasible hand switches, crowded pads, excessive same-hand spans, reversed fingers and crossed hands. It checks every MOVE as well as each press. A separate gesture count describes the choices made by the policy. Only Phira's result screen measures the game outcome. A continued drag can collect multiple notes with one DOWN.

The stroke clearance check also considers the space between packets. For every MOVE, draw a straight segment from the previous point and hold each other contact fixed at its most recent position. Measure the closest point on that segment to each other pad center. An endpoint check alone could miss a stroke cutting across another finger. The result describes this interpolation of the packet stream. It cannot reveal an actual curved path or how Android sampled the events.

For a standalone Android session, run `python -m scripts.hand_audit --session runs/first --out runs/first/hands.json` in the checkout. On displays wider than 16:9 the player crops the middle playfield, adds the side margins back for the touch packets, then subtracts them for the distance audit. For example, a 960×432 stream has a 768-pixel playfield. A phone 150 mm wide across the display has an active width of 120 mm in that layout. Use `--width-mm 120`. The scrcpy packets use ordinary full contact pressure while down and zero at lift. The model makes no predictions about pressure or the shape of the contact patch.

## Reserved song movement

The [host dispatch audit](../experiments/holdout/hands.json) covers the 90 completed [reserved songs](EVALUATION.md#reserved-android-results). It uses actual packet positions and times at the host. The simulated field was 210 mm wide. Up to eight contacts were active together.

| Host observation | Result |
| --- | ---: |
| Press / move / lift packets | 71,737 / 128,223 / 71,737 |
| Left / right presses | 35,900 / 35,837 |
| Index or middle finger | 60,785 presses |
| Different finger on a rapid repeat | 2,718 of 2,828 |
| Press while another finger held | 14,462 |
| Combined hold and flick | 423 |
| Travel from previous lift, median / 95th percentile | 14.1 / 55.4 mm |
| Tap duration, median / 95th percentile | 65.2 / 83.2 ms |
| Closest contact centers at a new press | 9.91 mm |
| Closest projected centers during 96,973 moving-pair checks | 9.81 mm |

No recorded press violated the modeled flight time, wrist transfer, spacing, span or ordering checks. The moving paths also passed the crossing check. This establishes consistency with the planner's limits. It does not establish biological realism or the comfort of playing an entire song by hand. The figures do not measure off-glass height, fatigue, contact force or physical digit motion.

The replay's **Anchored holds** filter requires the held pointer to have been down for more than 55 ms. It finds 12,287 presses, a subset of the 14,462 overlaps that include newly pressed chords. The filters also identify 31,994 presses in chords, 1,776 drag paths of at least 24 mm and 4,615 reaches of at least 50 mm. Technique tags can overlap.

The [approach audit](../experiments/holdout/approaches.json) found a planned fingertip position immediately before 69,952 of the 71,737 presses. The final step from that position to the landing had a median length of 1.38 mm. None of the 1,115,395 measured free-finger steps exceeded the modeled speed limit. In 150 projected pairs the centers came within 6 mm. The planner can separate them in time or move above the glass, but the projection cannot tell whether a physical hand could clear every pass.

## Recheck a compact archive

The archive preserves frame actions (`.bin`), host send times and integer coordinates (`.sent`), and optional hover estimates (`.air`). To reproduce the six contact checks, fingertip counts, travel, speed and timing distributions from the first two files, run the following command in a checkout that includes the test results.

```bash
python -m scripts.presses experiments/holdout --csv presses.csv --approaches approaches.json
```

The command verifies the hashes and repeats the movement audit before writing a spreadsheet-friendly CSV with one row per DOWN. Filter by `chart_id` and `finger`. Coordinates start at the top left. The first contact of each finger has empty reach and flight fields. Compare `flight_ms` with `minimum_flight_ms` for the available time and the modeled requirement. The `video_us` column locates the contact within that recording. The `sent_us` and `lift_us` columns use a separate host clock. Subtract times only within one clock and one chart.

The `chord` flag marks presses within 35 ms. A populated `roll_from` names the previous finger on a quick repeated tap. The `anchored_by` column identifies a hold already active for more than 55 ms at that press. Continued visual drag targets that need no new packet are present only in the original detailed logs.

The three `planned_step_` fields describe a separate check. Compare the final visible forecast for an approaching digit to its rounded DOWN pixel one frame later. Compute the interval using the video clock. If there was no forecast for this finger on the preceding frame, leave the fields empty. The JSON file counts those missing observations and reports speed and distance distributions for the rest. These estimates describe only the last step of the proposed approach. A lift-to-press distance measures travel between two real contact points.

### Replay an individual calibration session from pixels

The [Relay calibration log](../experiments/calibration/relay/session.json) is a separate offline Android trial. It used the Transfer model with fixed lead times, timing history, smooth landings and linked fingers. Phira showed 270 Perfect judgments and ±9 ms error. The controller sent 111 presses per hand, alternated digits on all 28 rapid repeats and played all four hold-and-flick combinations with one stroke apiece. This chart was designed for testing technique and is excluded from the unseen benchmark.

In the [packet audit](../experiments/calibration/relay/hands.json), the median tap lasted 64.9 ms. Median lift-to-press travel was 7.0 mm and the 95th percentile was 38.1 mm. The nearest two centers at a press were 10.43 mm apart. All 333 checks of a moving segment against another contact also cleared the 9.5 mm spacing target. Adding the lengths across fingers gives 2.43 m of straight-line travel between contacts and 1.05 m along the glass.

With the local delivery installed, run this from the repository root. Use the silent, unannotated capture that accompanies Finger study.

```bash
python -m scripts.pixel_check experiments/calibration/relay \
  --clip ../Evidence/Finger-study.mp4 --model experiments/experience/transfer.onnx
```

The checker decodes the original video, applies the recorded frame schedule and runs both visual networks and the controller. Each schedule byte only identifies observation, clearing, action and release operations. The checker compares the new decisions with the recorded trace **after** inference. All 822 events, rounded screen coordinates and saved approach estimates matched on the recording host. This check covers the selected video frames. It does not recreate capture-thread timing, operating system delivery or Phira's scoring.

For another complete Studio session, pass its run directory as the first argument and use `--bundle runs/example-log` in place of `--clip`. Include the original weights if different from the defaults. Archive the corresponding `capture.mp4` privately.

### Four fingers on two smaller playfields

The same two index and two middle fingers played two additional exercises in Android 15 Guest mode. They used the same fixed-lead model and linked hands. The screen width in millimeters controls the reach calculation. These are emulator results. The two exercises use different songs and cannot measure an effect of device size on accuracy.

| Exercise | Active width | Game result | Presses | Median tap | 95th percentile reach | Events reproduced from pixels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Relay](../experiments/calibration/phone/session.json) | 148 mm | 270 Perfect, ±10 ms | 222 | 65.6 ms | 30.8 mm | 833 / 833 |
| [Slipstream](../experiments/calibration/wide/session.json) | 120 mm | 168 Perfect, ±8 ms | 137 | 66.4 ms | 18.2 mm | 624 / 624 |

On Relay, each hand pressed 111 times. All 27 nearby rapid repeats changed fingers. Both studies passed all six host checks and the moving-segment clearance check. For comparison, the eight-finger Relay trial on 210 mm used 2.43 m of total straight-line travel between contacts. The four-finger run used 1.77 m. Travel on glass was 1.05 m and 0.76 m respectively. These measures sum distances across fingers.

The [wide-screen exercise](../scripts/wide.py) uses a 1200 × 540 guest. The stream is 960 × 432. The model sees the center 768 pixels and the player adds 96 pixels at the left edge for touch delivery. In the 150 mm display model the resulting field is 120 mm wide. The 20:9 score was read directly from the guest's result screen. The log stores a hash of that image. The standard score reader expects a 16:9 menu.

```bash
python -m scripts.pixel_check experiments/calibration/phone --clip ../Evidence/Phone-study.mp4
python -m scripts.pixel_check experiments/calibration/wide --clip ../Evidence/Wide-study.mp4
python -m scripts.wide runs/new-wide
python -m scripts.study runs/new-wide runs/new-wide/Study.html --title "Slipstream on a wide screen"
```

The last two commands create a new play and study. They require an unused emulator port 5584 and an Android setup as described in the README. An individual device capture can omit the game score. The study still measures the contact packets.

## Anticipating the next beat

With `--hands --anticipate`, a free finger heads toward the predicted landing instead of following the falling image. While choosing a digit, the planner estimates how hard it will be for the remaining fingers to cover up to four visible cues. A nearby strike can shorten the end of a drag after 91 ms if there is no visible continuation. Two taps approaching the same line from opposite sides can land together when their speed, closing time and earlier frame predictions agree. A second tap in a roll has to show both a new beat and a distinct landing before it splits from an already-played track.

The [layout comparison](../experiments/validation/layouts.json) reuses identical detections from 22 validation recordings with fixed lead times. Each row reports decisions that the fingers could execute on that video. Counting presses alone cannot measure accuracy. Some drag chains need only one contact and a missed note can also reduce the count.

| Width | Available digits | Anticipation | Presses | Quick taps changing finger | Mean of per-chart median reaches |
| ---: | ---: | :---: | ---: | ---: | ---: |
| 148 mm | 2 | On | 16,106 | 44.6% | 19.8 mm |
| 148 mm | 4 | On | 19,934 | 91.0% | 14.0 mm |
| 210 mm | 4 | On | 19,478 | 89.5% | 19.7 mm |
| 210 mm | 6 | On | 20,250 | 95.4% | 15.5 mm |
| 210 mm | 8 | Off | 20,408 | 95.0% | 15.3 mm |
| 210 mm | 8 | On | 20,451 | 97.3% | 14.8 mm |
| 252 mm | 8 | On | 20,305 | 96.5% | 16.8 mm |

All six geometric and flight checks passed for these plans on the video clock. To repeat the comparison on any set of detailed validation recordings, run the following commands from the repository root. Substitute the applicable timing weights via `--timing` for recordings made with a learned timing policy.

```bash
mkdir -p runs/layouts
python -m scripts.rehearse runs/val --anticipate --fingers 4 --width-mm 148 --out runs/layouts/phone.json
python -m scripts.rehearse runs/val --anticipate --fingers 8 --width-mm 210 --out runs/layouts/tablet.json
python -m scripts.layouts runs/layouts/*.json --out runs/comparison.json
```

The comparison rejects mixed source hashes. Each simulated hand receives exactly the detections the original agent saw. Only another live game can reveal how the screen would change in response to the new actions.

## The last frame before contact

A finger moving toward a cue could previously spend a full video frame approaching the prediction and then take another small step toward the final touch in that same frame. This could make a dashed marker appear to jump even though travel between real contacts was feasible.

With `--smooth-landings` the planner remembers the position and velocity at the **start** of the frame. It extrapolates the velocity for at most 32 ms and limits any correction to the acceleration allowance for that step plus a 4.75 mm pad radius. It also limits total travel from the saved position, including the pad offset, to 1,150 mm/s with room for pixel rounding. If that position falls too far from the lane or conflicts with another pad, the controller considers a different offset, another digit or waiting for a later frame.

Combining this setting with `--anticipate` also lets two opposing flicks use the clearer timing estimate of the pair, as long as earlier observations independently support that beat. Both gestures must have the same type, be approaching the same line at comparable speeds and be reachable by separate fingertips. Each sweep retains its own direction. If the predicted time changes sharply as a paired note crosses the line, the controller can still recognize the same moving head and avoid a second press.

The [paired rehearsal](../experiments/validation/landings.json) uses the same 22 sets of visual detections as the layout comparison. It compares each forecast with the next DOWN, rounded to a 960 × 540 pixel. The final column averages the 95th percentile of that last step across charts.

| Posture | Final step limited | Approaches with a prior forecast | Over speed limit | Mean chart p95 |
| --- | :---: | ---: | ---: | ---: |
| 148 mm, 4 fingers | Off | 19,522 | 407 | 11.58 mm |
| 148 mm, 4 fingers | On | 19,458 | 0 | 8.72 mm |
| 210 mm, 8 fingers | Off | 19,635 | 277 | 10.52 mm |
| 210 mm, 8 fingers | On | 19,704 | 0 | 7.85 mm |

The limited settings left 284 phone and 607 tablet presses without a preceding visible forecast. These are counted separately. Quick-repeat alternation fell from 91.0% to 87.4% on the phone and from 97.3% to 96.6% on the tablet. The tighter landing area can leave fewer fingers able to take a nearby strike. No human recordings were used to choose these limits.

To compare two settings, supply the same validation folders and choose `--smooth-landings` for one rehearsal and `--no-smooth-landings` for the other. Keep the same width, finger count and `--anticipate` setting.

## Reading the approach over several frames

With `--timing-history`, the fixed-timing controller uses recent observations to adjust the lead for three kinds of cue.

- **Tap**. Two earlier predictions must place the beat near the present. A stable track with a visible, ready head can then start up to 17 ms earlier than the usual prediction allows. This helps when a line turn changes the most recent estimate.
- **Flick**. A high-confidence, isolated approach with at least six consistent observations can start its sweep up to 36 ms sooner. Another approaching head or evidence of a shared hold keeps the usual timing.
- **Drag**. An approaching head at the display edge can leave view between frames. A track with five consecutive observations of the same type, a decreasing time estimate and visible motion can start up to 36 ms sooner.

The learned timing mode uses its own wait-or-touch values for these actions. Both timing modes can use a second check for a combined hold and flick. If the final time estimate shifts, a hold or flick still qualifies with seven matching frames within 92 ms of the predicted beat, including three within the usual 62 ms. A high-confidence patch is required in each of those frames.

## Keeping the rest of the hand in reach

A free index finger and a free middle finger could each reach their own target on time and still be too far apart to belong to the same hand. With `--linked-fingers`, each frame now includes a check across the whole pose.

1. Keep fingers in contact fixed at their current points. Move resting fingers more readily than those already aimed at a cue.
2. Bring each pair toward its allowed span and order. Encourage 7.5 mm of visible separation when one or both tips are approaching a cue. Two fingertips can overlap in projection as one lifts above the other. The full pad clearance still applies when both touch.
3. Recheck travel from the **previous frame** after each correction. Iterate at most 15 times. A fresh landing pins the new contact and triggers a second pass with the same time budget. Corrected positions and velocities feed the next decision.

The [paired trial](../experiments/validation/linked.json) reruns the visual detections from 22 Transfer validation videos with smooth landings enabled. Each pair count is one video frame with at least one visible forecast, so a single sustained stretch can count many times. Contact-only pairs have their own audit. The measurements include pixel and forecast quantization.

| Posture | Linked | Excess span | Same-hand order violations | Opposite-hand crossings | Projections under 6 mm | Approaches over speed limit |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| 148 mm, 4 fingers | Off | 11,572 | 20,937 | 7,665 | 23,088 | 0 |
| 148 mm, 4 fingers | On | 0 | 0 | 0 | 45 | 0 |
| 210 mm, 8 fingers | Off | 24,780 | 25,060 | 1,938 | 28,080 | 0 |
| 210 mm, 8 fingers | On | 0 | 0 | 0 | 58 | 0 |

The linked runs also stayed inside the free-finger speed limit on all 266,228 phone and 327,033 tablet steps between consecutive forecasts. The average chart p95 of the last step to contact increased from 8.53 to 9.62 mm on the phone and from 7.54 to 8.61 mm on the tablet. Fingers now have to leave room for their neighbors. The vertical height of a raised finger is unknown. The 6 mm counts are two-dimensional projections.

To measure a new trial, use the [rehearsal commands](#anticipating-the-next-beat) with both `--anticipate` and `--smooth-landings`. Toggle `--linked-fingers` and `--no-linked-fingers` on the same source recordings and compare the resulting files with `scripts.layouts`.

### Playing full validation songs

The [fixed-lead linked controller](../experiments/validation/transfer-linked.json) completed 22 of 22 validation songs with 24,891 notes. Phira awarded 24,239 Perfect, 60 Good, 34 Bad and 558 Miss judgments, for 97.76% mean accuracy per chart. The [earlier smooth-landing runs](../experiments/validation/transfer-smooth.json) averaged 97.41%. The newer controller paired linked movement with recent timing history. It improved on 12 songs, tied on two and declined on eight. The paired song-group interval for the difference was −0.02 to +0.86 percentage points. Timing variation and changes to multiple settings prevent attributing the score difference to one feature.

The [host audit](../experiments/validation/transfer-linked-host.json) counted 10,000 left and 10,149 right presses. Index and middle fingers handled 16,381 of them. Another finger played while a hold was down on 4,993 presses. The controller changed fingers on 943 of 987 rapid repeats. Of the 143 overlapping hold-and-flick gestures, each used a single pointer. These counts describe attempted gestures and do not classify the game's individual judgments.

| Travel measure on a 210 mm field | Median | 95th percentile |
| --- | ---: | ---: |
| Tap length | 64.5 ms | 83.0 ms |
| Travel from last lift | 14.2 mm | 53.4 mm |
| Speed while moving on glass | 74.8 mm/s | 521.4 mm/s |

All six host contact checks passed. The minimum contact separation at a new press was 9.91 mm. The segment check covered 29,961 moving pairs with a minimum separation of 9.86 mm. One tap ended after 32.7 ms during a cleanup release on chart 2613. Releasing on a loss of gameplay evidence takes priority over the usual 34 ms dwell. The measurements cover host packets and estimated travel. A physical finger or touchscreen can behave differently.

Replaying the [same visual decisions](../experiments/validation/transfer-linked-replayed.json) reproduced the gesture counts on all 22 charts. Of 20,149 presses, 19,632 had a previously planned approach. Among 338,293 free-finger steps, none exceeded the modeled speed limit. The projected paths came within 6 mm of a finger on the glass 51 times. These estimates lack a height measurement, so a near pass in projection may be clear of a lower finger in three dimensions.

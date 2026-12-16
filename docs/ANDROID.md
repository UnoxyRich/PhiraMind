# What Android received

## Articulated hands

Five touchscreen schedules from the [recorded performances](../experiments/physical/summary.json) were replayed on a fresh offline Android 15 guest with a 960 × 540 display. This time the receiving app was a separate [test activity](../scripts/android/receiver/Receiver.java). It records its own touchscreen callbacks, including batched history. It has no access to Phira's input queue. The comparison measures how Android delivered the saved gestures on a second run. It cannot measure end-to-end latency or a physical phone's input behavior.

| Run | Presses and releases | Distinct movement steps in order | Peak contacts | Largest lift difference | p95 absolute duration difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Slipstream, 148 mm | 137 | 393 | 2 | 0 px | 0.951 ms |
| Relay, 148 mm | 220 | 395 | 4 | 1.053 px | 1.063 ms |
| Relay, 210 mm | 222 | 399 | 4 | 0 px | 1.173 ms |
| BenzenE, 180 mm | 713 | 496 | 2 | 1.581 px | 0.950 ms |
| 京剧猫, 210 mm | 1,520 | 3,904 | 8 | 7.071 px | 2.913 ms |

The [receiver logs](../experiments/physical/receiver/summary.json) include 13,868 host packets. All 2,812 landings were at the requested pixels. Android returned a release for each and reported 21 lifts at slightly different coordinates. All 5,587 distinct movement steps appeared at their exact pixels in order across 882 moving strokes. Absolute duration differences compare the replay host against Android. The largest difference was 24.976 ms. One identical repeated move sample had a 2 ms timestamp reversal, which is preserved in the raw log.

Recompute the per-press comparison from Git, or capture the five schedules again on a fresh emulator with the prerequisites below.

```sh
python -m scripts.receipt experiments/physical/receiver --physical --csv presses.csv
python -m scripts.receiver runs/new-receiver --physical
python -m scripts.receipt runs/new-receiver --physical --csv fresh.csv
```

## Previous Relay calibration

The [live player](../phiramind/play.py) sends touchscreen packets to an unmodified Phira client. Its log ends at the host socket. To check delivery separately we replayed the two [Relay](../experiments/calibration) contact streams to a small [Android activity](../scripts/android/receiver/Receiver.java) in a fresh offline Android 15 emulator. This test uses the same transport and screen coordinates. The receiver records events delivered to its own window and has no network or screen-reading permissions.

The guest has a 960 × 540 display. Each profile reuses the packets from an actual 270-note game. The tablet profile offers eight fingers across a simulated 210 mm field. The phone profile offers four across 148 mm. Both source games had a maximum of four simultaneous contacts. Each took 222 presses because a single contact can sweep through more than one note.

## Delivery results

In the [paced replay](../experiments/calibration/native/summary.json), all 444 presses reached the requested pixel, all 444 releases matched a live pointer and all 767 planned movement steps appeared in order. Android classified every pointer as a touchscreen finger. Both profiles included 112 presses while another pointer was already down.

| Measurement | Tablet profile | Phone profile |
| --- | ---: | ---: |
| Host packets | 822 | 833 |
| Strokes with all movement positions in order | 38 of 38 | 38 of 38 |
| Maximum landing deviation | 0 px | 0 px |
| Maximum lift deviation | 0.225 px | 0 px |
| Median absolute change in contact duration from the original gameplay log | 0.609 ms | 0.635 ms |
| 95th percentile of that change | 2.075 ms | 1.943 ms |
| Median absolute duration difference between the new host sends and Android | 0.410 ms | 0.426 ms |

The [first timer trial](../experiments/calibration/native/initial/summary.json) used one sleep per deadline. It also preserved all landings and the ordered moves. Its largest lift deviation was 1.5 px. Median changes in duration from the original logs were 2.353 ms and 2.653 ms. We then changed the replay script to check the remaining interval after shorter waits. This reduced median packet lateness on the host from 3.32 and 4.17 ms to about 0.17 ms for both profiles. The actual game controller was unchanged. These are two measurements on one Mac, with no physical phone involved.

## Eight simultaneous contacts

The [dense delivery measurement](../experiments/calibration/native/dense/summary.json) used the complete 8,145-packet schedule from chart 44539 against the isolated test window. Six other guests and a frame verification job were active. All 1,802 presses landed at the requested pixels. All 1,802 lifts matched the correct pointer, including the sections with eight fingers down. All 872 moving contacts showed movement.

Some motion and timing fidelity was lost under load. Of 4,541 distinct movement steps, 4,535 appeared within one pixel. For 866 of 872 moving strokes the receiver showed the full path in order at exact coordinates. The greatest distance to a received sample was 29.16 px. The median absolute difference in press duration between the transmitting host and the test window was 2.22 ms, rising to 145.93 ms at the 95th percentile. This is a duration comparison. Absolute input latency would require a shared time reference.

Six consecutive pairs of identical MOVE samples had a backward timestamp step of 1 to 8 ms. The raw log preserves callback order. The verifier reports the six steps and rejects a clock regression if the pointer list, motion, or edge changes. The time of a press or lift is never adjusted.

### The same schedule with one guest

We repeated the entire schedule with all other Android guests closed. The [single-guest record](../experiments/calibration/native/quiet/summary.json) independently confirms 1,802 exact landings, 1,802 matched releases, 1,301 presses overlapping another contact and up to eight fingers down at once. All 4,541 distinct movement steps across 872 moving strokes arrived at their exact pixels in order. Android sometimes reported slightly different coordinates at lift.

| Measured at the Android activity | Multiple guests | One guest |
| --- | ---: | ---: |
| Exact lifts | 1,784 / 1,802 | 1,790 / 1,802 |
| Maximum lift deviation | 10.92 px | 6.21 px |
| Median absolute duration error against the new host sends | 2.22 ms | 0.391 ms |
| 95th percentile duration error against the new host sends | 145.93 ms | 1.287 ms |

Press 47 in **Start here.html → Play with eight fingers** is the left little finger. Seven other pointers are down. In the single-guest measurement Android assigned it pointer ID 7, received the landing at (238, 351), all four planned moves and the lift at (238, 244). Host duration was 115.728 ms and the device reported 116 ms. The player models finger positions and timing. The transport uses a fixed binary contact pressure and cannot measure or reproduce a person's touch force.

The prepared folder includes `Evidence/Android-quiet.csv` and `Evidence/Android-dense.csv`. Rows follow the original press order, so press numbers match the game replay. The three start times describe separate recordings and clock origins. Compare durations within each stroke. The signed `dwell_error_ms` is Android duration minus host duration during the diagnostic replay. To regenerate one file without Android, run

```bash
python -m scripts.receipt experiments/calibration/native/quiet --chart 44539 --csv Android-quiet.csv
```

To collect a new sample, pass `--chart 44539` to the receiver and verifier commands below using a fresh directory.

## How to read the records

An Android pointer ID is valid from press to lift. Its array index can change, and a later press can reuse its ID. The [verifier](../scripts/receipt.py) associates the incoming ID at each new press with the next logical finger in the host stream. It checks the active set at every event, the identity of the lifted finger, event source, tool type and pressure. See [Android's multi-touch guide](https://developer.android.com/develop/ui/views/touch-and-input/gestures/multi) and [MotionEvent reference](https://developer.android.com/reference/android/view/MotionEvent).

The device can batch several moves into one callback and provide extra coordinates. Each native row contains elapsed milliseconds, action, pointer index, a history flag, input source, then one array per pointer containing ID, x, y, pressure and tool type. We expand historical samples before the current position. For each stroke, the verifier asks whether all distinct MOVE positions appear in order in that finger's received sequence. It permits intervening samples. It checks the landing and final release coordinates separately.

The time comparison subtracts a finger's press timestamp from its lift timestamp on each clock. Taking the difference of those durations cancels a constant delay. These measurements cannot establish absolute touch latency. They do not include the time between rendering a note and capturing it. Pressure is 1 during contact and 0 on release. The hand planner does not simulate pressure variation, skin deformation or friction.

## Reproduction

Recompute the reports from the two original schedules and the receiver's recorded coordinates. This works offline without the SDK, video recordings or a connected device.

```bash
python -m scripts.receipt
python -m scripts.receipt experiments/calibration/native/initial
python -m pytest -q tests/test_receipt.py
```

For a fresh measurement, use the Mac setup in the [README](../README.md). The test also requires a JDK, zip, OpenSSL, Android platform 35 and Android build tools 35.0.0. It uses port 5588 and refuses to adopt an existing device. The build creates a short-lived local signing key. The test uses its own temporary guest, starts the receiver in the foreground and discards the guest afterward. A separate test process scopes the bridge's foreground package check to the receiver for the duration of the replay.

```bash
python -m scripts.receiver runs/android-receipt
python -m scripts.receipt runs/android-receipt --out runs/android-receipt/summary.json
```

Use a new destination for each test. Add `--single-sleep` to the first command to repeat the initial timer experiment. Values vary with host load and Android event processing. No receiver or signing key is required to play.

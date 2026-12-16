# What Android received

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

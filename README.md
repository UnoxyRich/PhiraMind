# PhiraMind

## Mac desktop app

Build the native macOS window on Apple silicon with `tools/macos/build.sh`. Open the resulting `build/PhiraMind.app` and grant Documents access when macOS asks, because this installation reads the local repository and chart collection. Drag a complete `.pez` or Phira-compatible `.zip` package into the window, or choose **File → Open Chart** (⌘O). The app prepares Phira in the background at launch. Dropping a package or clicking a library chart starts live AI play automatically. The offline emulator stays ready between songs and closes when the app quits. Phira’s original chart music and game hit sounds play through the Mac. The desktop player does not generate extra audio or narration, and the 3D hands appear automatically when live poses arrive. Drag the view to orbit and toggle **X-ray** to inspect the joints. Completed performances show the result and the touch log. The desktop view follows the current game in real time. Imported packages and diagnostic screen recordings are kept in `data/desktop/`.

The app uses the installed Android 15 emulator and Phira package with the hard-chart detector and a judgment-line-centered controller. A press requires the solved fingertip to be within 5 mm perpendicular to the predicted judgment line. Difficult charts may lose accuracy when a finger cannot reach the line in time. It requires the prepared repository, Python environment and Android SDK on this Mac. It is an ad-hoc signed local build, so it is intended for this machine. Live hand rendering reflects the actual modeled touches sent to the offline Android guest.


**Level 16 and above.** Double-click **[Play Hard 16.command](Play%20Hard%2016.command)** to run the new player on *Crystallize* in offline Android. The local replay and scores are in `data/Hard16/`. See the [hard-chart training and evaluation notes](docs/HARD16.md) for other songs, hand checks and limitations.

**Watch the hands play.** Open `data/Hands in 3D.html` or select **Hands in 3D** in Studio. Choose **京剧猫** at 1:18.926 to inspect eight fingers on the glass. Drag to orbit, press **X** for the skeleton and select a finger to track its lift, bend and speed. The [3D guide](docs/HANDS_3D.md) covers the 30-second film, Blender scenes, glTF files and motion checks.

PhiraMind plays local songs in [Phira](https://github.com/TeamFlos/phira) by watching an Android screen and sending multitouch events. It runs on the host computer. The player gets pixels and frame timestamps. The song file, audio, note schedule and game memory stay outside the live decision loop.

**The current controller moves the hands before it sends a touch.** The [articulated planner](docs/BIOMECHANICS.md) checks reach, joint angles, digit separation, wrist travel, lift and recovery. A finger that falls short can miss a note. The visual networks are unchanged. These limits approximate two hands over a horizontal screen. They have not been calibrated to a particular person.

In offline Android games the articulated player scored **168 Perfect out of 168** with two index fingers on Slipstream. On Frog it scored **98.94%** with four fingers on a 148 mm playfield and **99.64%** with eight available on a 210 mm field. On the 4,200-note 京剧猫 chart it reached eight simultaneous contacts and scored **89.63%**, with 414 misses. See [all recorded runs](experiments/physical/summary.json) for individual scores, movement and misses. These demonstrations are separate from the historical benchmarks below.

The earlier [one-attempt evaluation](docs/EVALUATION.md#reserved-android-results) completed **90 of 93 reserved charts** in offline Android 15 emulators. Mean in-game accuracy was **97.61%** on the 90 completed runs, including four All Perfect scores. Three attempts ended without a result. The [finger planner](docs/FINGERING.md#reserved-song-movement) alternated fingers on 96.1% of rapid repeats. Its movement constraints are engineered estimates. No physical phone or human motion capture was used for these measurements.

**Start with the hands.** Open **Start here.html** in the prepared folder. Choose one of six techniques and press **Replay the move**. Playback starts 750 ms before contact at half speed and returns to that finger's landing. Solid rings are dispatched contacts. Dashed rings show estimated positions before a press. To build a standalone tour from the committed touch logs, run `python -m scripts.tour "Start here.html"` after installing the package. It works without the local recordings or Android.

Expand the question below a technique to try a different finger on the same note. **Compare all fingers** checks the time since each lift, occupied fingers, spacing and wrist travel. In the eight-finger example you can also check what a separate [native Android test window](docs/ANDROID.md#the-same-schedule-with-one-guest) received.

The earlier validation build also completed **93 of 94** separate [validation songs](docs/EVALUATION.md#additional-validation-with-the-updated-player), averaging **93.07%** across completed runs. One bright, narrow playfield remained a failure. Heavy host load can severely degrade timing. Open **Evidence/Additional/Results.html** for this second panel.

## Play on a Mac

The prepared GitHub checkout keeps the local collection under `data/`. Open `data/Start here.html` for the guided tour. Studio finds charts and replay videos there automatically. The entire checkout can be moved together. Recreate `.venv/` and the emulator cache in `build/demo/avd/` if the absolute path changes.

Git tracks the source, model weights, chart manifest and compact touch logs. Chart packages, game recordings and training captures stay local. A new clone can play the two calibration songs without that collection. To transfer the collection, copy `data/` to the new checkout and run `(cd data && sha256sum -c SHA256SUMS)`. For documentation commands that use `../Charts`, `../Training` or `../Evidence`, substitute `data/Charts`, `data/Training` or `data/Evidence` in this layout.

Double-click **[PhiraMind Studio.command](PhiraMind%20Studio.command)** in Finder. Select **Slipstream** and click **Play with AI**. This original 55-second calibration chart has 168 notes and all four gesture types. Studio opens a local browser tab, starts its own offline Android emulator and shows the agent's touches over live gameplay.

- Press **/** to search by song, artist, author or chart ID. Select a song to inspect the note mix. The library checks `data/packages/`, `data/Charts/packages/` and `../Charts/packages/` in order.
- Choose **Relay** for a 270-note exercise with repeated taps, chords, anchored holds and flicks. Pick a simulated playfield width and the number of fingers available across both hands. A change takes effect on the next song.
- Choose **Compare hands** between the finger display and width menu to open paired recordings in another tab. Selecting a song with a matching pair first takes you to that example. This viewer works without Android.
- To match a phone, open the width menu and choose **Measure a screen…**. Enter the lit display's landscape width and height in millimeters. The preview shows a 50 mm reach on the playable area. Studio uses this scale for finger travel on the emulator.
- During gameplay press **3D hands** to orbit the live simulation, or **X-ray** to see the skeleton. Choose **Replay in 3D** after play to inspect the saved hand positions. In the viewer, **Recorded motion** uses actual controller poses. **Reconstructed** means an older touch log with simulated motion.
- **Touches on** toggles the contact overlay. **Approach** adds dashed rings for planned fingertips above the glass. The history shows the last six seconds of contact. These graphics are drawn after inference.
- Open **Finger study** after play. Select a technique or fingertip and step through its presses. **Explore landing positions** plots where the two hands touched. Pick a dot to seek to that press. **Download presses (CSV)** saves a row per press with its landing pixel, position in millimeters, lift time, travel budget and gesture. Open **Compare finger travel** to see which fingers were occupied and which had time to reach the note. See [how the hand planner works](docs/FINGERING.md).
- **Stop** ends a session and closes its emulator. After a completed song you can open the result screen, watch the annotated replay or download the touch log. The power button quits Studio.
- **Benchmark** opens the evaluation results when installed. Expand **Find finger techniques** to jump to quick alternations, anchored holds, long slides and wide reaches. Use **Compare note angles and density** to compare chart types. The [evaluation guide](docs/EVALUATION.md) explains the metrics and how to check a run.
- In **Where fingers landed**, select a finger and a region of the screen. The map shows travel distances for presses in that area across the filtered songs. Choose **Replay nearest press** to watch the exact moment.
- For a quick example, search for **24135** and select **View benchmark run**. This opens the archived Lay Down performance without starting a guest. The standalone **Results.html** also accepts links to individual presses. Append `#replay-24135-112` for the left index tapping during a right middle hold, or `#replay-24135-538` for a rapid switch from right to left.

Studio shows how many frames per second reach the controller. If it drops below 40, close other emulators and CPU-heavy jobs. The median processing time for one frame can stay low even when gaps between frames are long.

The prepared Mac has the runtime installed. A fresh checkout on Apple silicon needs Python 3.11+ or uv, Android SDK Platform Tools, the Android emulator and the Android 15 Google APIs ARM64 image. Set `ANDROID_HOME` if the SDK is outside `~/Library/Android/sdk`. Install FFmpeg for MP4 export. The launchers set up a local virtual environment and check the official Phira 0.8.3 ARM64 APK and scrcpy 4.1 server by SHA-256. First launch may need internet access for dependencies. The guest runs in airplane mode. Keep emulator port 5584 free.

With the SDK command line tools on your path, the image and tools can be installed with

```bash
sdkmanager "platform-tools" "emulator" "system-images;android-35;google_apis;arm64-v8a"
```

**[Play PhiraMind.command](Play%20PhiraMind.command)** opens a visible Android window directly. The first command below uses the calibration chart. The others use an installed chart ID or your own local archive.

```bash
./"Play PhiraMind.command"
./"Play PhiraMind.command" --relay --hands --fingers 4 --width-mm 148
./"Play PhiraMind.command" --chart-id 3591
./"Play PhiraMind.command" --chart /path/to/your.pez --headless
```

Each run gets a fresh folder under `runs/`. Allow space for the screen recording, touch log and video. The calibration replay uses a synthesized soundtrack. Community chart replays are silent. PhiraMind uses no account or online score submission.

## Compare the hands without starting Android

Open **Compare-hands.html** in the prepared folder. The two Relay runs scored 270 Perfect judgments apiece. The controller used a different finger on 38 of 214 paired presses. In the opening example the right middle finger reached 1.1 mm on the tablet, while the phone's right index finger reached 37.4 mm. Step between pairs or follow **Full study** to replay one finger in context.

A fresh checkout can generate the same tool from the committed contact logs with `python -m scripts.pairs Compare-hands.html`. Without the local videos, the positions appear over a 20 mm grid. See the [pairing method](docs/FINGERING.md#compare-the-same-passage-on-two-sizes).

Open **Compare-songs.html** to compare 15,094 matching presses from community songs. The viewer starts with a chord where the phone's right index travels 58.3 mm while the tablet's right middle finger moves 0.4 mm. Pick a different song, hand change or gesture to compare both screen recordings at the selected landing. Build the viewer from the repository with `python -m scripts.song_pairs Compare-songs.html`. The [comparison notes](docs/FINGERING.md#same-songs-on-two-layouts) cover matching limits and a run affected by host load.

## Connect a dedicated Android device

Physical phone timing has **not been validated**. The measured setup uses Android 15 on an ARM64 emulator, landscape 960×540, the default resource pack and normal speed. For an authorized Android device install [ADB](https://developer.android.com/tools/adb) and [scrcpy 4.1](https://github.com/Genymobile/scrcpy/releases/tag/v4.1) on the host. Open Phira, use Guest mode, enable **Settings → General → Offline Mode**, and open the details of an imported local song.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
adb devices
phiramind --serial YOUR_SERIAL
```

Replace `YOUR_SERIAL` with the chosen device. The command above observes only. Start the song manually within 45 seconds. Press Ctrl+C to stop. To enable touch injection and press Play once on the open song, use

```bash
phiramind --serial YOUR_SERIAL --touch --start play --record --details --hands --fingers 4 --width-mm 148 --out runs/first
python -m phiramind.kinematics runs/first/trace.jsonl
python -m scripts.hand_audit --session runs/first --out runs/first/hands.json
python -m scripts.study runs/first runs/first/Study.html --title "Local session"
python -m scripts.pixel_check runs/first
python -m phiramind.replay runs/first runs/first/replay.mp4 --title "Local session"
```

Set `--width-mm` to the physical width of the active playfield in landscape. The example assumes 148 mm. On a 20:9 display measuring 150 mm across, the central 16:9 field measures 120 mm. Use `--width-mm 120` in that case. The exported study keeps the full display in view and measures finger travel inside that field. Use `--server /path/to/scrcpy-server-v4.1` if the binary is elsewhere. For manual starts with touch control, omit `--start play`. Keep Phira in the foreground. The player releases contacts on a pause or loss of visual evidence. Recordings can contain anything shown on the device. Keep them private.

## How it works

1. A [431,479-parameter network](phiramind/models/policy.onnx) observes three BGR images spanning 100 ms. It estimates note type, location, landing time, destination, orientation and readiness.
2. A [controller](phiramind/controller.py) tracks notes across frames. The [22-chart comparison](experiments/validation/selection.json) selected `--fixed` for the default gesture lead times. Use `--timing` for the [learned wait-or-touch policy](phiramind/models/timing.npz). Both modes use the same visual model.
3. A [second network](phiramind/chords.py) checks for superimposed holds and flicks. The [hand planner](phiramind/anatomical.py) prepares for visible cues. The [hand solver](tools/biomechanics/hand.cpp) limits the actual position of each fingertip. The [dispatcher](phiramind/dispatch.py) checks the pose and host timing. [The Android bridge](phiramind/android.py) sends independent DOWN, MOVE and UP events through the scrcpy control channel.
4. The launcher reads the result screen after play. Game judgments and visual detection metrics are reported separately.

The [Android input check](docs/ANDROID.md) replays five articulated touch streams to a separate test activity. All 2,812 presses landed at the intended pixels and all 5,587 movement steps appeared in order. Android reported different lift positions for 21 contacts. It compares actual Android finger events to the host's packet sequence. The check measures coordinates, pointer continuity, overlapping contacts and press duration.

The local collection contains 1,300 distinct downloads. The [locked manifest](experiments/manifest.jsonl) covers 1,087 training, 116 validation and 93 test charts. Chart packages, music, screenshots and upstream assets remain outside Git. The [reproduction guide](docs/TRAINING.md) covers data preparation, training, controller selection and evaluation. Full settings and weight hashes are in [training.json](experiments/training.json).

## Development

```bash
python -m pip install -e '.[train,dev]'
ruff check .
ruff format --check .
python -m pytest -q
```

The [CI workflow](.github/workflows/ci.yml) checks Python 3.11 and 3.13, Chrome interaction, wheel installation and CPU training. For local browser tests install Playwright and Google Chrome, then set `STUDIO_BROWSER_TESTS=1`. Android runs require a dedicated guest and are recorded separately.

This is an independent offline research project. Phira and the community charts belong to their respective creators.

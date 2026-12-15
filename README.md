# PhiraMind

A visual agent for offline [Phira](https://github.com/TeamFlos/phira). The host reads an Android screen stream and sends independent touch contacts through scrcpy 4.1. The player has no chart, song audio, replay or game memory input. The policy runs on CPU with ONNX Runtime.

## Try the trained agent

Use a computer with Python 3.11+, ADB, scrcpy **4.1** and a dedicated Android device with USB debugging authorized. The reference configuration is Phira 0.8.3 in landscape at 960×540, Android 15, default visuals, normal speed and Guest mode. Enable **Settings → General → Offline Mode** and select a local chart.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
adb devices
python -m phiramind.drill build/Slipstream.pez
python scripts/import_chart.py --serial emulator-5580 build/Slipstream.pez
```

Replace `emulator-5580` with the serial of the selected device. Open Slipstream from the local library so that its large triangle is visible. The following command presses Play once, observes the screen continuously, injects real multitouch and saves a local recording.

```bash
phiramind --serial emulator-5580 --touch --start play --record --out runs/demo
python -m phiramind.kinematics runs/demo/trace.jsonl
```

For observation alone, omit both `--touch` and `--start` and start a song manually. Use Ctrl+C to stop. Touch control is opt-in. For manual starts, wait until Phira is in front before launching the player. The player checks foreground and gameplay HUD, releases contacts on interruptions and stops after the HUD disappears. Keep the app open. Use `--server /path/to/scrcpy-server-v4.1` if the server is outside the standard search paths. Screen recordings stay on the host and may contain anything shown on the device.

## What it learned

[The deployment checkpoint](phiramind/models/policy.onnx) is a 431,479-parameter convolutional network. It estimates tap, hold, flick, drag and sustained contact locations, landing positions, remaining times, directions and readiness from three frames spanning 100 ms. The controller links detections over time, chooses fingers by reach and recovery, follows moving holds, connects nearby drags and eases flicks over several frames.

The [trainable PyTorch checkpoint](experiments/visual/texture.pt) and all three stages of training history are included. The [corpus manifest](experiments/manifest.jsonl) contains IDs, credits, hashes and song groups. It covers 1,087 training, 116 validation and 93 test charts. Audio, artwork, chart archives and upstream game assets remain local.

The optional fitted Q model decides whether to act now or keep watching a candidate. To try it, add `--timing phiramind/models/timing.npz --threshold .22` to a local play command. [Training settings and checksums](experiments/training.json) and the [validation return](experiments/timing/fit.json) describe this offline experiment. The timing reward measures individual visual tracks, so compare actual Phira judgments before choosing the playing settings.

## Development

Install training and test dependencies with `python -m pip install -e '.[train,dev]'`. Use `ruff check .`, `ruff format --check .` and `python -m pytest -q`. Tests exercise the shipped model, compare PyTorch and ONNX outputs, and check gesture sequences, split isolation and the optional offline fitted Q policy.

PhiraMind is an independent experiment. Phira and community materials belong to their respective creators. Use local play only. The project does not need an account, multiplayer session or score submission.

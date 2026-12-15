# PhiraMind

An experimental vision-to-multitouch agent for **offline Phira**. Live decisions must be based on RGB frames and elapsed time. Chart files are reserved for generating demonstrations and evaluating policies. No game account, multiplayer, or score submission is needed.

## Local research data

Use Python 3.11 in a virtual environment. Install with `python -m pip install -e '.[train,dev]'`. Run `python -m phiramind.collect data --count 1300` to fetch public, reviewed community charts. This can take several GB. Existing packages are reused. Only distinct chart payloads count. Keep archives, artwork, audio and signed URLs out of source control.

## Experiment plan

1. Group charts by song and split before training. Turn note timing, line motion and note types into visual demonstrations.
2. Learn a continuous visual policy. Measure timing, spatial error and false touches on validation songs.
3. Drive the official Android app via its normal touchscreen interface. Verify simultaneous contacts, hold tracking, drag paths and flicks in offline play.
4. Report held-out results separately from calibration drills and simulated metrics.

Run `python -m pytest -q` for offline tests. Upstream game and chart credits belong to [TeamFlos](https://github.com/TeamFlos/phira) and the respective creators.

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_loss_and_gradient_even_when_frame_empty():
    from phiramind.network import PulseNet, encode, objective
    from phiramind.samples import TARGET_SHAPE
    from phiramind.spec import CHANNELS, GRID_H, GRID_W, HEIGHT, WIDTH

    torch.set_num_threads(2)
    labels = np.zeros((2, *TARGET_SHAPE), dtype="f")
    labels[:, :, 2] = -1
    labels[0, 0] = [0.4, 0.6, 0, 0.04, 0.04, 0.4, 0.65, 0.0, 1]
    sparse, negative = encode(labels)
    assert (negative[0] == 0).sum() == 1 and (negative[1] == 0).sum() == 0
    model = PulseNet()
    result = model(torch.rand(2, 9, HEIGHT, WIDTH) * 255)
    assert tuple(result.shape) == (2, CHANNELS, GRID_H, GRID_W)
    loss, terms = objective(result, torch.from_numpy(sparse), torch.from_numpy(negative))
    assert torch.isfinite(terms).all()
    loss.backward()
    assert torch.isfinite(model.head[-1].weight.grad).all()


def test_bellman_bootstraps_wait_and_counts_first_commit_once():
    from phiramind.train_timing import bellman, evaluate

    data = (
        torch.zeros(3, 24),
        torch.tensor([-0.8, 1.0, -0.3]),
        torch.tensor([1, -1, -1]),
        torch.tensor([0.95, 0.0, 0.0]),
    )
    targets = bellman(data, torch.tensor([[0, 0], [0, 1.0], [0.0, 0.3]]))
    torch.testing.assert_close(targets[:, 0], torch.tensor([0.95, 0.0, 0.0]))
    torch.testing.assert_close(targets[:, 1], data[1])
    assert evaluate(data, np.array([False, True, False]))["mean_return"] == 0.475
    report = evaluate(data, np.array([True, True, False]))
    assert report["nonpositive"] == 1 and report["positive"] == 0


def test_trained_weights_agree_with_shipped_onnx():
    import json
    from pathlib import Path

    from phiramind.network import load_model
    from phiramind.play import DEFAULT_MODEL
    from phiramind.vision import Perception

    exp = Path(__file__).resolve().parents[1] / "experiments"
    stage = json.loads((exp / "training.json").read_text())["vision"][-1]["stage"]
    source = exp / "visual" / f"{stage}.pt"
    model = load_model(source)
    x = torch.rand((1, 9, 144, 256), generator=torch.Generator().manual_seed(781)) * 255
    with torch.no_grad():
        expected = model(x).numpy()
    actual = Perception(DEFAULT_MODEL).session.run(["policy"], {"frames": x.numpy()})[0]
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-4)


def test_timing_comparison_respects_the_deployed_confidence_cutoff():
    from phiramind.controller import Tuning
    from phiramind.train_timing import baseline

    samples = torch.zeros(2, 24)
    samples[:, 4] = torch.tensor([Tuning().threshold, Tuning().threshold - 0.01])
    samples[:, 9] = 0.5
    data = (samples, torch.ones(2), torch.full((2,), -1), torch.zeros(2))
    outcome = baseline(data)
    assert outcome["positive"] == 1 and outcome["mean_return"] == 0.5


def test_cpu_training_exports_a_standalone_policy(tmp_path):
    import argparse
    import json

    onnx = pytest.importorskip("onnx")
    from phiramind.samples import IMAGE_SHAPE, TARGET_SHAPE, allocate
    from phiramind.train import train
    from phiramind.vision import Perception

    for split, count in (("train", 8), ("val", 2)):
        folder = tmp_path / split
        allocate(folder, count)
        grid = np.memmap(folder / "frames.u8", dtype="uint8", mode="r+", shape=(count, *IMAGE_SHAPE))
        labels = np.memmap(folder / "labels.f32", dtype="f", mode="r+", shape=(count, *TARGET_SHAPE))
        labels[:, :, 2] = -1
        for n in range(count):
            # A local marker fixture exercises optimization and export without game assets.
            x, y = 64 + n * 5, 72 + n
            grid[n, y - 2 : y + 3, x - 6 : x + 7] = 225
            labels[n, 0] = [x / 256, y / 144, 0, 0.05, 0.05, x / 256, y / 144, 0, n]
        grid.flush()
        labels.flush()
        (folder / "complete").write_text(str(count))
    out = tmp_path / "weights"
    train(
        argparse.Namespace(
            data=tmp_path,
            out=out,
            device="cpu",
            batch=2,
            epochs=1,
            lr=0.001,
            seed=127,
            init=None,
            steps=None,
            smoke=False,
            log_every=100,
        )
    )
    history = json.loads((out / "history.jsonl").read_text())
    assert history["epoch"] == 1 and np.isfinite(history["validation"]).all()
    path = out / "policy.onnx"
    onnx.checker.check_model(str(path))
    policy = Perception(path)
    assert isinstance(policy.predict(np.zeros(IMAGE_SHAPE, dtype=np.uint8)), list)


def test_fit_timing_rejects_overlapping_charts_and_reloads_best_epoch(tmp_path):
    import argparse
    import json

    from phiramind.timing import Timing
    from phiramind.train_timing import fit

    def fixture(split, chart):
        np.savez(
            tmp_path / f"{split}.npz",
            split=split,
            ids=[chart],
            vision="synthetic",
            states=np.zeros((4, 24), dtype="f"),
            reward=np.asarray([-0.7, 0.96, 0, 0.9], dtype="f"),
            successor=np.asarray([1, -1, 3, -1]),
            discount=np.asarray([0.96, 0, 0.96, 0], dtype="f"),
        )

    fixture("train", 12)
    fixture("val", 12)
    args = argparse.Namespace(
        train=tmp_path / "train.npz",
        val=tmp_path / "val.npz",
        out=tmp_path / "fit",
        batch=2,
        epochs=3,
        seed=28,
    )
    with pytest.raises(ValueError, match="disjoint"):
        fit(args)
    fixture("val", 13)
    fit(args)
    meta = json.loads((args.out / "config.json").read_text())
    assert meta["train_tracks"] == 2 and meta["best"]["tracks"] == 2
    q = Timing(args.out / "timing.npz")
    assert np.isfinite(q.values(np.zeros(24))).all()


def test_trained_chord_net_matches_dynamic_onnx_batches(tmp_path):
    from pathlib import Path

    from phiramind.chords import MODEL, Chords
    from phiramind.train_chords import export

    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "new.onnx"
    network = export(root / "experiments/chords/best.pt", output)
    for n in [1, 4]:
        x = torch.rand(n, 3, 48, 48) * 255
        with torch.inference_mode():
            expected = network(x).numpy()
        for path in [MODEL, output]:
            pred = Chords(path).net.run(["overlap"], {"patch": x.numpy()})[0]
            np.testing.assert_allclose(pred, expected, atol=2e-5, rtol=2e-5)


def test_uncertain_regions_are_neither_positive_nor_background():
    from phiramind.network import encode
    from phiramind.spec import GRID_W
    from phiramind.windows import TARGET_SHAPE

    labels = np.zeros((1, *TARGET_SHAPE), dtype="f")
    labels[:, :, 2] = -1
    labels[0, 0, :3] = (0.5, 0.5, -2)
    targets, negatives = encode(labels)
    center = 18 * GRID_W + 32
    assert targets[0, :, 1].sum() == 0
    assert (negatives[0] == 0).sum() == 9 and negatives[0, center] == 0
    assert negatives[0, center - 2] == 255

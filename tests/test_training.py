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

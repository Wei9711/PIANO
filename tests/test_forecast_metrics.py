"""Check paper metric aggregation on small, uneven forecast batches."""

import pytest
import torch

from benchmarks.forecast_metrics import ocean_acc, sevir_metrics


def test_ocean_averages_spatial_cosines_then_batches_then_leads():
    pred = torch.tensor([[[1., 0.], [0., 1.]], [[1., 0.], [0., 1.]], [[-1., 0.], [0., 0.]]])
    target = torch.tensor([[[1., 0.], [1., 0.]], [[2., 0.], [0., 1.]], [[1., 0.], [2., 0.]]])
    # The two batches give [1, 0.5] and [-1, 0] before averaging.
    pairs = zip(pred.unsqueeze(-1).split(2), target.split(2))
    scores = ocean_acc(pairs)
    assert scores["acc_per_lead"] == pytest.approx([0.0, 0.25])
    assert scores["acc_mean"] == pytest.approx(0.125)


def test_ocean_clamps_the_product_of_norms_and_preserves_single_node_axis():
    x = torch.tensor([[[1e-6], [0.0], [1.0]]])
    scores = ocean_acc([(x, x.unsqueeze(-1))])
    assert scores["acc_per_lead"] == pytest.approx([1e-4, 0.0, 1.0])


def test_sevir_mse_weights_batches_equally_but_csi_pools_all_leads_and_pixels():
    target = torch.ones(3, 2, 1, 2)
    pred = target.clone()
    pred[-1] = 0
    scores = sevir_metrics(zip(pred.unsqueeze(2).split(2), target.split(2)))
    assert scores["mse"] == pytest.approx(0.5)
    for q in (0.5, 0.7):
        assert scores[f"tp_{q}"] == 8
        assert scores[f"fp_{q}"] == 0
        assert scores[f"fn_{q}"] == 4
        assert scores[f"csi_{q}_global"] == pytest.approx(2 / 3)


def test_sevir_thresholds_are_strict_for_predictions_and_targets():
    pred = torch.tensor([[[[0.5, 0.7, 0.8, 0.9]]]])
    target = torch.tensor([[[[0.6, 0.8, 0.7, 0.9]]]])
    scores = sevir_metrics([(pred, target.unsqueeze(2))])
    assert scores["csi_0.5_global"] == pytest.approx(3 / 4)
    assert scores["csi_0.7_global"] == pytest.approx(1 / 3)
    assert scores["tp_0.7"] == scores["fp_0.7"] == scores["fn_0.7"] == 1


def test_sevir_no_exceedances():
    x = torch.zeros(1, 2, 1, 2, 2)
    scores = sevir_metrics([(x, x)])
    assert scores["mse"] == scores["csi_0.5_global"] == scores["csi_0.7_global"] == 0


@pytest.mark.parametrize("score, shape", [(ocean_acc, (2, 3, 4)), (sevir_metrics, (2, 3, 4, 4))])
def test_invalid_batches(score, shape):
    x = torch.ones(shape)
    with pytest.raises(ValueError, match="at least one"):
        score([])
    with pytest.raises(ValueError, match="nonempty"):
        score([(x[:0], x[:0])])
    with pytest.raises(ValueError, match="shapes"):
        score([(x, x[:1])])
    with pytest.raises(ValueError, match="changed"):
        score([(x, x), (x[:, :1], x[:, :1])])
    with pytest.raises(ValueError, match="finite"):
        score([(x, x * float("nan"))])

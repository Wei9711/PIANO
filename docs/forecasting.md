# Ocean and radar forecasting

Both experiments are **reference recipes** from Section 5.2. The release
includes both models, [evaluation functions](../benchmarks/forecast_metrics.py)
and a [synthetic shape check](#check-the-model-interfaces).
It omits the datasets, task-specific loaders, training pipelines and weights.
All scores below come from the paper.

Both models use width 64, order 3, state-and-time attention, the full gate
and one RK4 step over [0, 1]. Both minimise MSE with AdamW and cosine
learning-rate decay.

## Ocean ΔSLA

**Data and split** (Appendix E.1, Algorithm 4, Table 26)

1. Crop weekly AVISO sea-surface heights (NOAA CoastWatch ERDDAP
   `erdTAssh1day`, 1993–2011) to 25–45°N, 280–330°E. Mask absolute values
   above 50 m. Compute the fraction of weeks with finite data per fine-grid
   cell. Take 4 × 4 block means of the fractions and the weekly heights,
   keeping 944 cells with ocean fraction above 0.5 and finite heights every week.
2. Split weeks chronologically 70/10/20 for training, validation and test.
   Take first differences, setting the first change to zero. Use the other
   training differences to estimate ±3σ clipping limits. Clip all splits,
   then divide by the standard deviation of the clipped training values.
   Use eight weeks to predict
   four, keeping each window within one split.
3. Connect each cell to its eight nearest neighbours by great-circle distance.
   `build_adjacency_from_edges` symmetrises edges, adds self-loops and
   normalises by degree. Train `PIANOGraph` with 16-dimensional node
   embeddings and batches of 16. Evaluate the final epoch (40).

**ACC** is the uncentred spatial cosine between predicted and observed
changes across ocean nodes. At each lead, average samples within batches,
then average batches equally, including the last partial batch. Mean ACC
averages the four leads. Higher is better.

| PIANO learning rate | Week 1 | Week 2 | Week 3 | Week 4 | Mean ACC ± sample SD, 10 seeds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original 0.001 | 0.7761 | 0.5132 | 0.4279 | 0.3198 | 0.5093 ± 0.0010 |
| Selected 0.003 | 0.7845 | 0.5354 | 0.4462 | 0.3318 | 0.5245 ± 0.0013 |

Table 5 uses the second row. Only PIANO received this additional comparison
on three paired validation seeds (Appendix E.6). Matched graph baselines
retained 0.001. Table 27 includes both rows and native-grid ConvLSTM at
0.547 ± 0.004.

## SEVIR VIL

**Data and split** (Appendix F.1)

1. Divide vertically integrated liquid (VIL) bytes by 255. Resize 384 × 384
   frames to 128 × 128 by bilinear interpolation. Slide windows one frame
   (five minutes) at a time within events.
2. Shuffle 2018 windows, using 90% for training and 5% for validation.
   Leave the rest unused. Test on all 2019 events.
3. `PIANO` encodes five frames on a 32 × 32 latent grid with a fixed
   coordinate-based 8-nearest-neighbour graph. Train separate two- and
   ten-frame forecasts with batches of 32 and 16 respectively, initial
   learning rate 0.001, at most 30 epochs and early stopping patience 8.

**MSE** averages squared errors within each batch, then averages those
batch means equally. For
**CSI**, threshold predictions and targets with `value > q`. Pool counts
across all windows, pixels and leads before computing `TP / (TP + FP + FN)`.

| PIANO window split | 1,000 × MSE ↓ | CSI at 0.5 ↑ | CSI at 0.7 ↑ |
| --- | ---: | ---: | ---: |
| 5 → 2 (Tables 4 and 29) | 5.66 ± 0.08 | 0.7273 ± 0.0050 | 0.7423 ± 0.0063 |
| 5 → 10 (Table 30) | 15.27 ± 0.10 | 0.4641 ± 0.0019 | 0.3817 ± 0.0083 |

Values are means ± sample SD over ten seeds for MSE and five for CSI.
Graph WaveNet leads Table 29. At 5 → 10, PIANO has the lowest MSE and
SimVP the highest CSI at both thresholds.

The same 2018 event can contribute training and validation windows.
Splitting by event gives PIANO a 5 → 2 MSE of 0.00572 ± 0.00021 across
five seeds on the same 2019 test set. The smaller controller study in
Table 3 uses a separate test cohort (Appendix D.11).

## Score a forecast

Pass a sequence of `(prediction, target)` tensor pairs to
`benchmarks.forecast_metrics.ocean_acc` or
`benchmarks.forecast_metrics.sevir_metrics`. Preserve the original batch
boundaries. Ocean expects tensors of shape `[batch, leads, nodes, 1]` and
SEVIR expects `[batch, leads, 1, height, width]`. Either function also accepts
inputs with the singleton channel removed.

## Check the model interfaces

Run this Python snippet from the repository root. The ring stands in for
the ocean graph. For real inputs, replace it with geographic edges and keep
the node order consistent across the edges, observations and targets.

```python
import torch
from models import PIANO, PIANOGraph, build_adjacency_from_edges

ocean = PIANOGraph(num_nodes=944, input_frames=8, output_frames=4,
                   in_features=1, out_features=1, latent_dim=64,
                   max_order=3, node_emb_dim=16).eval()
radar = PIANO(input_frames=5, output_frames=2, knn_k=8).eval()
i = torch.arange(944)
edges = torch.stack((i, (i + 1) % 944))  # Toy ring for this shape check
with torch.no_grad(), torch.sparse.check_sparse_tensor_invariants():
    ocean.bind_graph(build_adjacency_from_edges(edges, 944))
    assert ocean(torch.randn(1, 8, 944, 1)).shape == (1, 4, 944, 1)
    assert radar(torch.rand(1, 5, 1, 128, 128)).shape == (1, 2, 1, 128, 128)
```

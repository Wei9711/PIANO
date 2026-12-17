# PubMed node classification

This benchmark runs the paper’s original ten-split PubMed comparison. The
default command trains the full-gate model on split 0. Run these commands
from the repository root.

```bash
python -m pip install -r requirements.txt
python -m pip install torch-geometric
python -m benchmarks.pubmed
```

PyTorch Geometric downloads the Planetoid graph and Geom-GCN masks on
first use. The cache defaults to `~/.cache/piano/Planetoid`. To reuse an
existing cache, pass `--root` the directory containing the `PubMed`
subdirectory. For an offline machine, first run the command with
`--epochs 1` on a connected machine, then copy the cache and use
`--root` to point to the copy. The script uses CUDA when available and
otherwise uses the CPU. Pass `--device cpu` to force CPU execution.

## Run all ten splits

```bash
python -m benchmarks.pubmed --split all --gate full
python -m benchmarks.pubmed --split all --gate off
```

Each line shows the split, seed, gate, selected epoch and validation and
test accuracies as fractions. Each command ends with the mean and sample
standard deviation of test accuracy. To rerun a single pair, replace
`all` with its split index from 0 to 9. The corresponding seeds are
`42, 1, 2, 3, 7, 5, 11, 13, 17, 23`, in order.

## Protocol

- The PyG loader uses `Planetoid(name="PubMed", split="geom-gcn")` with
  the original 500 features per node. Each split contains 9,463 training,
  6,310 validation and 3,944 test nodes. The model uses all nodes for
  message passing and controller pooling. Only training labels enter the loss.
- The graph is symmetrized, deduplicated and given one self-loop per node.
  PIANO uses symmetric degree normalization, path orders 0 through 3, a
  state-and-time controller and one RK4 step over `[0, 1]`. The full gate
  uses closed-walk diagonals precomputed once per command.
- Both variants use hidden width 64, dropout 0.5, full-batch cross-entropy,
  Adam with learning rate 0.01 and weight decay 0.0005, and gradient norm
  clipping at 5. Training stops after 50 epochs without a strict validation
  accuracy improvement or after 200 epochs. The earliest model attaining
  the best validation accuracy is kept in memory for test evaluation.

The benchmark prints metrics to standard output. Runs on different hardware
or software versions can differ even with the same split and seed.

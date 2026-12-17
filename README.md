# PIANO

**Path-Integral Adaptive Neural ODEs on Graphs** · Accepted at ICLR 2027

Wei Duan, Junyu Xuan, En Yu, Xiaoyu Yang and Jie Lu

University of Technology Sydney

[Quick start](#quick-start) · [Synthetic forecasting](docs/experiments.md) · [PubMed](benchmarks/README.md) · [Ocean and SEVIR](docs/forecasting.md) · [Citation](#citation)

PIANO learns **how far information travels** across a graph and **how strongly each node responds** as the system evolves.

![Figure 1. A calm state favors shorter walks and an extreme event favors longer walks. The gate gives the blue hub a stronger update than the orange peripheral node in this example.](docs/figures/figure-1-piano.png)

**Figure 1. Two controls for propagation.** As the signal changes, the controller adjusts the weights $\alpha$ assigned to short and long walks. The optional gate $\gamma$ scales the update at each node.

At each evaluation of the neural ODE, the controller uses the current hidden state and time to assign probabilities to walk lengths from zero to $L$. The spatial operator is

$$
M_\theta(H,t) H = \sum_{k=0}^{L} \alpha_k(H,t)\, \widehat A^k H,
\qquad \alpha_k \geq 0, \quad \sum_{k=0}^{L} \alpha_k = 1.
$$

The [sparse implementation](models/operators.py) evaluates this polynomial with $L$ sparse matrix products.

![Figure 3. A kite graph and a table of closed walks of lengths one, two and three. The blue hub has counts of 0, 4 and 8. The orange tip has counts of 0, 1 and 0.](docs/figures/figure-3-closed-walks.png)

**Figure 3. How the gate distinguishes a hub from a leaf.** In this graph without self-loops, eight three-step walks return to the blue hub and none return to the orange tip. PIANO adds self-loops, normalizes by degree and combines the resulting return weights with each node’s features to compute its gate.

## Quick start

Use Python 3.10 or newer. The example and tests run on CPU without a dataset or saved model. The commands below use a POSIX shell.

```bash
git clone https://github.com/Wei9711/PIANO.git
cd PIANO
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m examples.synthetic_graph
python -m pytest -q
```

The [six-node example](examples/synthetic_graph.py) constructs a graph, observes three frames of diffusion, predicts two more and takes one optimizer step. It prints the forecast shape `(8, 2, 6, 1)`, the number of vector-field evaluations and the loss before the update.

## Experiments

| Task | What you can run | Guide |
| --- | --- | --- |
| Graph-wave-Scale | Forecast displacement and velocity on a 64-node graph. Compare a state-dependent controller with a fixed one. | [Generator and training](docs/experiments.md) |
| Springs | Forecast ten particles with a different interaction graph per trajectory. Vary spring stiffness. | [Simulator and training](docs/experiments.md#springs) |
| PubMed | Train with the ten Geom-GCN split and seed pairs. Compare the full gate with the gate disabled. | [Data and training](benchmarks/README.md) |
| Ocean and SEVIR | Check model shapes and compute ACC, MSE and CSI on your predictions. The guide documents the data and training recipes. | [Forecasting protocols](docs/forecasting.md) |

For a short training run on each synthetic task, use

```bash
python -m data.graph_wave
python train_synthetic.py --task wave --smoke --device cpu
python train_synthetic.py --task springs --smoke --device cpu
```

The first command checks the simulated wave against physical calibration values. Each smoke run trains on two batches, evaluates on a small validation split and reports test metrics. For PubMed, install the optional dataset loader first. The following command downloads the graph and masks on first use and runs one split.

```bash
python -m pip install torch-geometric
python -m benchmarks.pubmed --split 0 --gate full
```

### Reproduction scope

The release includes the PIANO models, selected training pipelines, [forecast metrics](benchmarks/forecast_metrics.py) and [tests](tests/). It excludes raw datasets, checkpoints, third-party baseline suites and the full Ocean and SEVIR training pipelines. For full Wave training, the simulator reconstructs the original shared-support split from a [small list of initial conditions](data/wave_split.json). The [experiment guide](docs/experiments.md#data-provenance) describes the numerical comparison with the frozen archive.

### Selected results from the paper

Values are the reported means and sample standard deviations over ten seeds or split and seed pairs. The short CPU runs above check the installation.

| Dataset | Measure | PIANO | Table |
| --- | --- | ---: | ---: |
| Wave, shared support | 10⁵ × MSE ↓ | 3.79 ± 0.65 | 2 |
| Springs, stiffness 0.1 | 10⁴ × MSE ↓ | 5.28 ± 0.75 | 2 |
| Springs, stiffness 1.0 | 10³ × MSE ↓ | 3.79 ± 0.13 | 2 |
| SEVIR, 5 → 2 frames | 10³ × MSE ↓ | 5.66 ± 0.08 | 4 |
| Ocean, selected learning rate 0.003 | Mean ACC ↑ | 0.5245 ± 0.0013 | 5 |
| PubMed, full gate | Accuracy (%) ↑ | 89.645 ± 0.534 | 5 |

## Model interfaces

Import these classes from `models`. The example shows how to bind a normalized sparse graph before the first forecast.

| Class | Input | Implementation |
| --- | --- | --- |
| `PIANOGraph` | Time series on a shared graph | [Graph model](models/adapigode.py) |
| `PIANOParticles` | Particle histories and one adjacency per sample | [Particle model](models/adapigode_particles.py) |
| `PIANO` | Sequences of raster frames | [Grid model](models/adapigode.py) |
| `PIANONodeClassifier` | Node features on a static graph | [Node classifier](models/piano_node.py) |

## Citation

```bibtex
@inproceedings{duan2027piano,
  title     = {{PIANO}: Path-Integral Adaptive Neural {ODEs} on Graphs},
  author    = {Duan, Wei and Xuan, Junyu and Yu, En and Yang, Xiaoyu and Lu, Jie},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## Contact and funding

If you have any questions or would like to discuss PIANO further, please contact me at [wei.duan@uts.edu.au](mailto:wei.duan@uts.edu.au).

This work is supported by the Australian Research Council under Australian Laureate Fellowships FL190100149.

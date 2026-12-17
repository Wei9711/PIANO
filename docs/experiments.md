# Synthetic forecasting

Run these commands from the repository root after installing `requirements.txt`. Both tasks simulate data in memory. The smoke runs train on two mini-batches, compute validation MSE and evaluate on a small test split.

```bash
python train_synthetic.py --task wave --smoke --device cpu
python train_synthetic.py --task springs --smoke --device cpu
```

The smoke runs retain the full model and 10-to-20 frame forecast. Use them to check the installation. Quantitative comparisons require full training.

## Full training

Each command runs one seed for 40 epochs. Replace `cuda` with `cpu` for a CPU-only environment. The output file is optional and must be new. The script keeps the selected weights in memory and only writes metrics and settings.

```bash
python train_synthetic.py --task wave --device cuda --seed 42 --output runs/wave-42.json
python train_synthetic.py --task springs --spring-k 0.1 --device cuda --seed 42 --output runs/weak-42.json
python train_synthetic.py --task springs --spring-k 1.0 --device cuda --seed 42 --output runs/strong-42.json
```

| Setting | Graph-wave-Scale | Springs |
|---|---|---|
| Train / validation / test trajectories | 7,998 / 999 / 999 | 8,000 / 1,000 / 1,000 |
| Graph | Fixed degree-four circulant with 64 nodes | Known random graph with 10 particles and edge probability 0.3 |
| Features | Displacement and velocity | 2-D position and velocity |
| Path order, integration horizon | 8, 1.0 | 8, 0.5 |
| Node gate | Off | Full |
| Trainable parameters with `ht` | 33,393 | 41,116 |

Both tasks use a 64-dimensional latent state, standardisation using training statistics, AdamW with initial learning rate 0.003 and weight decay 0.00001, cosine annealing to 0.000001, gradient clipping at norm 5, and batch size 64. Only the training loader drops an incomplete batch. The original ten training seeds are `42, 1, 2, 3, 5, 7, 11, 13, 17, 23`. Use a separate output path per seed.

### Solver and model selection

The default `--solver rk4 --selection last` takes one fourth-order Runge–Kutta step per forecast and evaluates the final epoch. These settings follow the original PIANO runs for Table 2. The Wave runs reached their best validation weights at the last epoch. The Springs trainer recorded validation MSE and evaluated the last model.

For additional experiments, `--selection best` restores the weights with the lowest validation batch MSE. The optional `--solver dopri5` uses relative tolerance 0.001 and absolute tolerance 0.0001. Record these options whenever you compare results.

Use `--alpha-mode` to compare path-weight controllers while keeping the task-specific gate fixed. The default `ht` uses current state and time. Other options are `h` (state), `t` (time), `h0` (initial state), `h0t` (initial state and time), `fixed` (learned global weights), `uniform` and `boltzmann`.

### Metrics

The JSON report includes validation history, the selected epoch and three test metrics on standardised features.

- `batch_mse` gives every test batch equal weight, including the shorter final batch. This is the convention of the original controlled comparison.
- `sample_mse` gives every trajectory equal weight.
- `per_horizon_mse` gives one sample-weighted value for each of the 20 forecast frames.

Values are unscaled. For the paper's controlled comparison table, multiply batch MSE by 100,000 for Wave, 10,000 for weak Springs and 1,000 for strong Springs. Summarise across seeds with the mean and sample standard deviation.

## Data provenance

### Graph-wave-Scale

**The full run reconstructs the shared-support split in Table 2.** The [split metadata](../data/wave_split.json) records the ordered source and sign of each family along with the training means and standard deviations. The [simulator](../data/graph_wave.py) generates three trajectories per family with interaction ranges 1, 2 and 4. The model sees only the base graph and the observed history.

The 2,666 training families and 333 families in each evaluation split can repeat sources and signs across splits. The source-disjoint feedback study and Graph-wave-Speed are outside this runner's scope. The smoke test draws a tiny separate sample with fixed seeds 42, 43 and 44 for training, validation and test.

We compared the reconstructed, standardised features with the frozen archive in their original order. Across all 9,996 trajectories, the maximum absolute difference was 1.20 × 10⁻⁶ or less. Root mean squared differences were approximately 7.15 × 10⁻⁸ on each split. Rounding differences can accumulate during training.

Check the simulator against the recorded calibration with the following command.

```bash
python -m data.graph_wave
```

The check compares the largest eigenvalue of the three coupling operators (approximately 1.8089005959) and the smallest radii containing 90% of squared displacement plus squared velocity at frames 10 and 30. The expected radii are `[2, 2, 4]` and `[4, 5, 8]`. Matching these physical diagnostics does not identify a particular split.

If you already have the frozen Scale archive, supply it explicitly for a full run.

```bash
python train_synthetic.py --task wave --wave-archive graphwave_nonlocal_scale.npz --device cuda
```

The loader checks the base `adj`, the three standardised feature arrays `train`, `val`, `test` of shape `[trajectories, 30, 64, 2]`, and each split's balanced `*_rhos` metadata. It does not rescale archived features. The original calibration record lists MD5 `47b93e9dc8d01a6965e46d46a659833d` for file identification. Archive identity is not enforced by the loader.

### Springs

[The original PIANO simulator](../data/springs.py) follows the interacting-particle setup of Kipf et al., *Neural Relational Inference for Interacting Systems* (2018). It integrates Hookean forces at time step 0.001, records every 100 steps and reflects particles at the box walls. Each trajectory receives its own graph. The training, validation and test simulation seeds are respectively the supplied seed, seed + 1 and seed + 2.

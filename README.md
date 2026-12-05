# Stagewise training data attribution for driving safety

A feasibility pilot in a custom HighwayEnv following scenario. The main outputs are in [REPORT.md](REPORT.md). The [literature record](LITERATURE.md), [protocol](PROTOCOL.md) and [research log](RESEARCH_LOG.md) document how the experiments were selected and what evidence each supports.

## Reproduce the pilot

The recorded runs used the cluster’s CPU modules and a pinned project overlay.

```bash
module load PyTorch/2.6.0-foss-2024a matplotlib/3.9.2-gfbf-2024a
python -m pip install --no-deps --target .deps -r requirements.lock
export PYTHONPATH=".deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$(mktemp -d)"
python -m unittest discover -s tests -v
python -m demo.pilot --config configs/pilot-revised.json --out results/reproduction
```

The default config reproduces the first pilot. A fresh output directory prevents accidental regeneration of an existing dataset and checkpoint series. The optional `--stage` flag permits running E0, dataset generation/training/evaluation, BIF, interventions or plotting separately. Use the same config and output directory for successive stages. Figures and tables arise from completed stages. The runner stops at the documented testbed or E0 gate before neural attribution, and applies the sampler diagnostics gate before interventions.

## Interfaces and outputs

- `demo.driving` controls simulator state, expert labels, action masks, nuisance features and closed-loop episodes.
- `demo.learning` trains the BC checkpoint series and resumes paired weight interventions with matched Adam state and minibatch orders.
- `demo.attribution.sample` accepts a CPU checkpoint model, a per-example loss callable, an observable callable, the training set size and sampler configuration. It returns chain-indexed losses, target values and localisation distances. `influence` returns the signed derivative and chain-based Monte Carlo intervals.
- Run directories contain the resolved config, package versions, immutable sample and episode metadata, physical states, raw and transformed features, minibatch indices, model and optimiser state, rollout-level results, and available statistical outputs.

The dataset archive uses native NumPy arrays and can be loaded with `numpy.load(path, allow_pickle=False)`. CSVs use simulator seeds as paired evaluation keys and `seed:step` as fixed training identities. Safety is collision-free fraction on the specified bank. Progress is ego distance from its start, including early stops, and speed averages the observed step-end speeds of each episode.

For supplementary results after attribution and intervention complete, run

```bash
python -m demo.sensitivity results/reproduction
python -m demo.positive_control results/reproduction
python -m demo.analysis results/reproduction
python -m demo.pilot --stage plot --config configs/pilot-revised.json --out results/reproduction
```

These entry points regenerate the sampler-sensitivity, known-corruption and exploratory uncertainty summaries.

The archived revised pilot also includes an exact shortcut replay with the bit and expert action at each decision. New evaluation runs log these in their rollout CSV.

## Slurm fidelity follow-up

```bash
mkdir -p results/fidelity-reproduction
sbatch --parsable --output=results/fidelity-reproduction/slurm-%j.log \
  scripts/fidelity-followup.sbatch results/fidelity-reproduction
```

This uses the archived revised checkpoints and hazard bank. It compares ±0.25 and ±0.50 reweighting at checkpoints 180 and 600 with two exact passes over the training data in every branch. See the run manifest, effect table and ranking summary in the output directory.

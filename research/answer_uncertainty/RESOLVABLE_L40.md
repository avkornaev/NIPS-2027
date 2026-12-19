# Resolvable Doubt on two L40 GPUs

The [locked protocol](resolvable_uncertainty_spec.md) defines the models, comparisons and primary endpoint. From the checkout root, use Python 3.9 or later with CUDA-enabled PyTorch, NumPy, SciPy and Matplotlib. The launcher expects the original CIFAR-10 Python pickle batches from a trusted source and the original CIFAR-10H counts. Keep both datasets outside Git. The [Minimal Doubt runbook](MINIMAL_DOUBT_L40.md) gives the data paths and the counts download command.

Run a one-epoch CPU smoke test for both class pairs. It reads only the training batches and uses disjoint training-pool holdouts. It requires no human votes and produces local reports under `resolvable_smoke/`. Add `--gpus 0` to test CUDA explicitly.

```sh
python3 -B research/answer_uncertainty/run_resolvable.py \
  --smoke --data "$HOME/cifar-10-batches-py"
```

Start the full run in a persistent session such as tmux. Each GPU handles five Cat vs Dog seeds and five Automobile vs Truck seeds in a serial worker. Both models train fresh students and observers for seeds 200–209. Human votes apply to Cat vs Dog.

```sh
python3 -B research/answer_uncertainty/run_resolvable.py \
  --data "$HOME/cifar-10-batches-py" --human "$HOME/cifar10h-counts.npy" \
  --gpus 0,1 --threads 4 --publish
```

Omit `--publish` to keep the reports local. With publication enabled, the launcher commits the report, summary, configuration and three figures, then pushes the current branch to origin. Publication requires an active branch, a clean Git index, configured author identity and push access.

The outputs are `report.md`, `summary.json`, `configuration.json`, `budgets.png`, `calibration.png` and `human.png` under `research/answer_uncertainty/resolvable_results/`. Check `workers/worker_0.log` and `workers/worker_1.log` there for progress. Only the full run produces `human.png`.

Run one launcher per checkout. Rerun the same command after interruption to reuse completed jobs. The launcher validates each archive against the manifest and checks the input files, source files, runtime versions and worker allocation before resuming. Archive the output directory before running an incompatible configuration.

The optional local audit reads all ten original Minimal Doubt archives under `minimal_doubt_results/workers/` and writes to `resolvable_audit/`. If any archives are absent, it reports the missing count and exits. Run it independently of the new experiment.

```sh
python3 -B research/answer_uncertainty/run_resolvable.py \
  --audit-only --human "$HOME/cifar10h-counts.npy"
```

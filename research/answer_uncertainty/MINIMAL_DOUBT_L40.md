# Minimal Doubt Observer on L40

The [protocol](minimal_doubt_observer_spec.md) trains fresh Cat vs Dog models. The older multiclass caches are unnecessary. Use Python 3.9 or later with CUDA-enabled PyTorch, NumPy, SciPy and Matplotlib. The launcher expects the original trusted CIFAR-10 Python pickle batches. Use only files from a trusted source.

From the checkout root on the GPU host, place the six CIFAR-10 files in `~/cifar-10-batches-py`. If needed, copy the folder from the Mac with `rsync -avP ~/Documents/GitHub/ac-models/data/cifar-10-batches-py/ temp4L40:~/cifar-10-batches-py/`. Fetch the [original CIFAR-10H counts](https://github.com/jcpeterson/cifar-10h) separately. Keep both datasets outside Git.

```sh
nvidia-smi
python3 -c 'import torch, numpy, scipy, matplotlib; print(torch.__version__, torch.cuda.device_count())'
curl -fL https://raw.githubusercontent.com/jcpeterson/cifar-10h/master/data/cifar10h-counts.npy -o "$HOME/cifar10h-counts.npy"
git remote -v
git status -sb
```

The launcher checks SHA-256 for the vote file and canonical test batch. The CPU smoke test uses training images only. Add `--gpus 0` to smoke-test CUDA.

```sh
python3 -B research/answer_uncertainty/run_minimal_doubt.py --smoke --data "$HOME/cifar-10-batches-py"
```

Start the full ten-seed job in a persistent session such as tmux. The publication option requires a checked-out branch, a clean Git index, configured author identity and push access to origin. Omit it for a local report only.

```sh
python3 -B research/answer_uncertainty/run_minimal_doubt.py \
  --data "$HOME/cifar-10-batches-py" --human "$HOME/cifar10h-counts.npy" \
  --gpus all --threads 4 --publish
```

Use `--gpus 0,1` for two visible devices. Each device processes its assigned seeds serially. Worker logs and compressed predictions stay under `research/answer_uncertainty/minimal_doubt_results/workers/`. Run one launcher per checkout. Rerun the same command after interruption to reuse completed compatible seeds. Archive the results folder first if model code, data or runtime versions change.

After all ten seeds succeed, the launcher generates `report.md`, `summary.json`, `configuration.json`, `accuracy_cost.png`, `gain_calibration.png` and `human_strata.png` in `minimal_doubt_results/`. With `--publish` it commits these six files and pushes the current branch to origin. A failed push leaves the commit available for `git push origin HEAD`. Smoke results stay in `minimal_doubt_smoke/` and cannot be published with this launcher.

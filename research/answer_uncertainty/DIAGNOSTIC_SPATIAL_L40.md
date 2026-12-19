# Run the archive diagnostic and spatial study

Use the [two-stage protocol](diagnostic_spatial_spec.md). Run these commands from the root of the **existing L40 checkout** with CUDA-enabled PyTorch, NumPy, SciPy and Matplotlib. Stage A only uses the CPU. Stage B uses both GPUs. Run the commands in sequence, particularly when publishing to the same branch. The scripts do not manage concurrent launches in the same checkout.

## Before starting

Confirm the previous raw archives are present before moving or replacing a checkout. A fresh clone contains only the previous reports. The 20 original NPZs and manifest were intentionally excluded from Git. Updating the existing checkout with a fast-forward preserves ignored workers.

```sh
git status -sb
git pull --ff-only
nvidia-smi
python3 -c 'import torch, scipy, numpy, matplotlib; print(torch.__version__, torch.cuda.device_count())'
ls research/answer_uncertainty/resolvable_results/workers/
```

Use the same original trusted CIFAR-10 Python batches and CIFAR-10H counts as in the [previous setup](MINIMAL_DOUBT_L40.md). Keep these outside Git. Use a checked-out branch, no unrelated staged edits and push access to origin for publication. Omit `--publish` for local-only reports.

## A · Existing worker archives

```sh
python3 -B research/answer_uncertainty/run_diagnostics.py \
  --human "$HOME/cifar10h-counts.npy" --publish
```

Reads the previous resolvable_results/workers directory including manifest.json, cat_dog_200.npz through cat_dog_209.npz and the corresponding auto_truck files. No student training, CUDA or raw CIFAR images are needed. The analysis fits small logistic calibrators to validation errors. If the original files are missing, recover them from the original worker directory. Aggregate JSON cannot replace the per-image outcomes. Proceed with B independently if necessary.

Inspect `research/answer_uncertainty/diagnostic_results/report.md`. Positive conditional Brier improvement favors adding r to the confidence model. The localization table separates random, fixed and learned quadrant choices. Publication includes only report.md, summary.json, configuration.json and localization.png.

## B · New spatial observers

Run a one-epoch verification on GPU 0 before the full experiment. Omit `--gpus 0` for CPU smoke. No official test examples or human votes enter a smoke run.

```sh
python3 -B research/answer_uncertainty/run_spatial.py \
  --smoke --data "$HOME/cifar-10-batches-py" --gpus 0
```

Start the full run in a persistent session. Use GPUs 0 and 1 as indexed within CUDA_VISIBLE_DEVICES.

```sh
python3 -B research/answer_uncertainty/run_spatial.py \
  --data "$HOME/cifar-10-batches-py" --human "$HOME/cifar10h-counts.npy" \
  --gpus 0,1 --threads 4 --publish
```

Each worker processes five seeds of each pair. Check progress in `research/answer_uncertainty/spatial_results/workers/`. Rerun the same command after interruption. Resume requires a compatible manifest. Archive a previous output folder before changing training code or hardware settings. CPU and CUDA smoke runs may also need separate smoke directories.

Read `spatial_results/report.md` for the forced accuracy comparison and `summary.json` for seed details and prices. Publication includes these two files, configuration.json, localization.png and budgets.png. Workers stay local. After a failed push, check the local commit and retry with `git push origin HEAD`.

## Local verification

Run tests inside research/answer_uncertainty. The optional diagnostic smoke command needs the earlier Resolvable Doubt smoke archives, which can be generated from the training batches. It never substitutes these predictions for the full archives.

```sh
cd research/answer_uncertainty
python3 -B -m unittest discover
python3 -B run_resolvable.py --smoke --data "$HOME/cifar-10-batches-py"
python3 -B run_diagnostics.py --smoke
```

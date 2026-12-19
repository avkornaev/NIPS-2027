"""Run the Stage B spatial observer protocol with one serial worker per GPU."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np
import torch

from run_minimal_doubt import HERE, HUMAN_SHA, counts, digest, join_votes
from run_resolvable import SEEDS, TEST_SHA, assign_jobs, write_json
from spatial_observer import MODELS, PAIRS, train


REPORT_FILES = ("configuration.json", "report.md", "summary.json", "localization.png", "budgets.png")


def read_job(path, smoke, pair, seed, manifest_sha):
    with np.load(path, allow_pickle=False) as archive:
        run = dict(archive)
    for key, value in (("pair", pair), ("seed", seed), ("manifest_sha", manifest_sha)):
        if run[key].item() != value:
            raise ValueError(f"{path} has incompatible {key}")
    sizes = (40, 40) if smoke else (1000, 2000)
    n = sum(sizes)
    if any(run[key].shape != (n,) for key in ("test", "ids", "y", "c", "r")):
        raise ValueError(f"{path} has malformed row arrays")
    if run["test"].dtype != np.bool_ or run["pred"].shape != (n, 5):
        raise ValueError(f"{path} has malformed test mask or predictions")
    for key in ("y", "pred"):
        if not np.isin(run[key], (0, 1)).all():
            raise ValueError(f"{path} has invalid binary labels in {key}")
    for mask, size in zip((~run["test"], run["test"]), sizes):
        if len(np.unique(run["ids"][mask])) != size or mask.sum() != size or run["y"][mask].sum() != size // 2:
            raise ValueError(f"{path} has invalid split")
    for key in ("c", "r"):
        if not np.all((run[key] >= 0) & (run[key] <= 1)):
            raise ValueError(f"{path} has invalid {key}")
    for key in MODELS:
        if run[key].shape != (n, 4) or not np.all(np.abs(run[key]) <= 1):
            raise ValueError(f"{path} has invalid {key} gains")
    param_counts = json.loads(str(run["param_counts"]))
    if any(not isinstance(param_counts[k], int) or param_counts[k] <= 0 for k in MODELS):
        raise ValueError(f"{path} has invalid parameter counts")
    return run


def worker(args, work):
    torch.set_num_threads(args.threads)
    manifest_sha = digest(work / "manifest.json")
    for job in args.worker:
        pair, suffix = job.split(":")
        seed = int(suffix)
        target = work / f"{pair}_{seed}.npz"
        if target.exists():
            read_job(target, args.smoke, pair, seed, manifest_sha)
            print("Reusing", target, flush=True)
            continue
        result = train(args.data, seed, args.device, args.smoke, pair)
        result.update(pair=pair, seed=seed, manifest_sha=manifest_sha)
        with tempfile.NamedTemporaryFile(suffix=".npz", dir=work, delete=False) as handle:
            temp = Path(handle.name)
        try:
            np.savez_compressed(temp, **result)
            read_job(temp, args.smoke, pair, seed, manifest_sha)
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)


def publish(out):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=HERE, text=True).strip()

    branch = git("branch", "--show-current")
    if not branch or git("diff", "--cached", "--name-only"):
        raise RuntimeError("Publication requires a branch and no staged edits")
    paths = [str((out / name).relative_to(HERE)) for name in REPORT_FILES]
    git("add", "--", *paths)
    if git("diff", "--cached", "--name-only"):
        git("commit", "-m", "Report spatial observer results on two CIFAR-10 tasks", "--", *paths)
    git("push", "origin", f"HEAD:refs/heads/{branch}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--human", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--gpus", default="all")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--worker", nargs="+", help=argparse.SUPPRESS)
    parser.add_argument("--device", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.publish and args.smoke:
        parser.error("Smoke reports are local only")
    if args.data is None:
        parser.error("--data is required for training")
    if args.threads < 1:
        parser.error("Use at least one CPU thread")
    out = HERE / ("spatial_smoke" if args.smoke else "spatial_results")
    work = out / "workers"
    if args.worker:
        return worker(args, work)

    human = None if args.smoke else counts(args.human)
    seeds = [200] if args.smoke else list(SEEDS)
    devices = ["cpu"]
    if not args.smoke or args.gpus != "all":
        n = torch.cuda.device_count()
        try:
            ids = list(range(n)) if args.gpus == "all" else [int(i) for i in args.gpus.split(",")]
        except ValueError:
            parser.error("--gpus expects all or comma-separated CUDA device indices")
        if not ids or len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= n:
            parser.error("Select distinct visible CUDA devices or use --smoke for CPU")
        devices = [f"cuda:{i}" for i in ids[:len(PAIRS) * len(seeds)]]

    import matplotlib
    import scipy
    from spatial_analysis import analyze

    inputs = [f"data_batch_{i}" for i in range(1, 6)]
    if not args.smoke:
        inputs.append("test_batch")
    jobs = assign_jobs(seeds, devices)
    config = dict(seeds=seeds, pairs={pair: list(labels) for pair, labels in PAIRS.items()},
                  smoke=args.smoke, student_epochs=1 if args.smoke else 20,
                  observer_epochs=1 if args.smoke else 25, split_seed=2027, threads=args.threads,
                  inputs={name: digest(args.data / name) for name in inputs},
                  source_sha256={name: digest(HERE / name) for name in (
                      "minimal_doubt_observer.py", "resolvable_observer.py",
                      "minimal_doubt_analysis.py", "run_minimal_doubt.py", "run_resolvable.py", "resolvable_analysis.py",
                      "run_spatial.py", "spatial_observer.py",
                      "spatial_analysis.py", "diagnostic_localization.py")},
                  human_sha256=None if args.smoke else HUMAN_SHA,
                  python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__),
                  cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                  scipy=scipy.__version__, matplotlib=matplotlib.__version__,
                  hardware=[d if d == "cpu" else torch.cuda.get_device_name(d) for d in devices],
                  jobs=dict(zip(devices, jobs)))
    if not args.smoke and config["inputs"]["test_batch"] != TEST_SHA:
        parser.error("Canonical CIFAR-10 test_batch required for CIFAR-10H alignment")
    work.mkdir(parents=True, exist_ok=True)
    manifest = work / "manifest.json"
    if not manifest.exists():
        if any(work.glob("*.npz")):
            raise RuntimeError(f"Existing archives have no manifest. Archive {out} before restarting.")
        write_json(manifest, config)
    elif json.loads(manifest.read_text()) != config:
        raise RuntimeError(f"Incompatible run. Archive {out} before restarting.")

    def launch(index):
        log = work / f"worker_{index}.log"
        device, batch = devices[index], jobs[index]
        print(device, batch, log, flush=True)
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--data", str(args.data),
               "--threads", str(args.threads), "--device", device, "--worker", *batch]
        with log.open("a") as handle:
            subprocess.run(cmd + (["--smoke"] if args.smoke else []), stdout=handle,
                           stderr=subprocess.STDOUT, check=True)

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        list(pool.map(launch, (i for i, batch in enumerate(jobs) if batch)))

    manifest_sha = digest(manifest)
    runs = {}
    for pair in PAIRS:
        entries = [read_job(work / f"{pair}_{seed}.npz", args.smoke, pair, seed, manifest_sha)
                   for seed in seeds]
        for run in entries:
            for key in ("split_hashes", "ids", "test", "y"):
                np.testing.assert_array_equal(run[key], entries[0][key])
            join_votes(run, human if pair == "cat_dog" else None)
        runs[pair] = entries

    config["split_hashes"] = {pair: json.loads(str(entries[0]["split_hashes"]))
                              for pair, entries in runs.items()}
    config["param_counts"] = json.loads(str(runs[next(iter(PAIRS))][0]["param_counts"]))
    for entries in runs.values():
        for run in entries:
            if json.loads(str(run["param_counts"])) != config["param_counts"]:
                raise ValueError("Observer parameter counts differ between jobs")
    write_json(out / "configuration.json", config)
    analyze(runs, out, args.smoke)
    print(out / "report.md")
    if args.publish:
        publish(out)


if __name__ == "__main__":
    main()

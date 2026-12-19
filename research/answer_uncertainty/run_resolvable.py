"""Run the Resolvable Doubt protocol with one serial worker per GPU."""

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

from resolvable_observer import PAIRS, train
from run_minimal_doubt import HERE, HUMAN_SHA, counts, digest, join_votes, read_run


SEEDS = tuple(range(200, 210))
TEST_SHA = "f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831"
REPORT_FILES = ("configuration.json", "report.md", "summary.json", "budgets.png",
                "calibration.png", "human.png")


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        json.dump(value, handle, indent=2)
        handle.write("\n")
    temp.replace(path)


def read_job(path, smoke, pair, seed, manifest_sha):
    run = read_run(path, smoke)
    for key, value in (("pair", pair), ("seed", seed), ("manifest_sha", manifest_sha)):
        if run[key].item() != value:
            raise ValueError(f"{path} has incompatible {key}")
    n = len(run["y"])
    for key, shape in (("direct", (n, 4)), ("r", (n,)), ("u", (n, 4)), ("gain", (n, 4, 3))):
        values = run[key]
        if values.shape != shape or not np.all((values >= 0) & (values <= 1)):
            raise ValueError(f"{path} has invalid {key}")
    np.testing.assert_allclose(run["gain"].sum(axis=2), 1, atol=1e-6)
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
        git("commit", "-m", "Report Resolvable Doubt results on two CIFAR-10 tasks", "--", *paths)
    git("push", "origin", f"HEAD:refs/heads/{branch}")


def audit_only(human_path):
    paths = [HERE / "minimal_doubt_results" / "workers" / f"{seed}.npz" for seed in SEEDS]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        print(f"Skipped optional audit. Missing {len(missing)} of {len(paths)} original archives.")
        return
    from resolvable_analysis import audit

    human = counts(human_path)
    runs = [read_run(path, False) for path in paths]
    for run in runs:
        for key in ("split_hashes", "ids", "test", "y"):
            np.testing.assert_array_equal(run[key], runs[0][key])
        join_votes(run, human)
    out = HERE / "resolvable_audit"
    out.mkdir(exist_ok=True)
    audit(runs, out)
    print(out)


def assign_jobs(seeds, devices):
    groups = [[] for _ in devices]
    for pair_index, pair in enumerate(PAIRS):
        for seed_index, seed in enumerate(seeds):
            groups[(seed_index + pair_index) % len(devices)].append(f"{pair}:{seed}")
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--human", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--gpus", default="all")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--worker", nargs="+", help=argparse.SUPPRESS)
    parser.add_argument("--device", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.publish and (args.smoke or args.audit_only):
        parser.error("Smoke and audit reports are local only")
    if args.audit_only:
        return audit_only(args.human)
    if args.data is None:
        parser.error("--data is required for training")
    if args.threads < 1:
        parser.error("Use at least one CPU thread")
    out = HERE / ("resolvable_smoke" if args.smoke else "resolvable_results")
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
    from resolvable_analysis import analyze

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
                      "minimal_doubt_analysis.py", "run_minimal_doubt.py", "run_resolvable.py", "resolvable_analysis.py")},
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
    write_json(out / "configuration.json", config)
    analyze(runs, out, args.smoke)
    print(out / "report.md")
    if args.publish:
        publish(out)


if __name__ == "__main__":
    main()

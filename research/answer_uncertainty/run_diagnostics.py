"""Run CPU-only Stage A diagnostics from archived Resolvable Doubt predictions."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import matplotlib
import numpy as np
import scipy

from run_minimal_doubt import HERE, counts, digest, join_votes
from run_resolvable import PAIRS, SEEDS, read_job, write_json


REPORT_FILES = ("configuration.json", "summary.json", "report.md", "localization.png")


def read_manifest(source, smoke):
    manifest_path = source / "workers" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    published = json.loads((HERE / "resolvable_results" / "configuration.json").read_text())
    split_hashes = published.pop("split_hashes")
    if smoke:
        expected = dict(seeds=[SEEDS[0]], pairs={key: list(value) for key, value in PAIRS.items()},
                        smoke=True, student_epochs=1, observer_epochs=1, split_seed=2027,
                        source_sha256=published["source_sha256"], human_sha256=None,
                        inputs={key: value for key, value in published["inputs"].items()
                                if key != "test_batch"})
        if any(manifest.get(key) != value for key, value in expected.items()):
            raise ValueError("Smoke manifest is incompatible with the archived protocol")
    elif manifest != published or manifest["smoke"] or manifest["seeds"] != list(SEEDS):
        raise ValueError("Worker manifest differs from the published Resolvable Doubt configuration")
    return manifest, digest(manifest_path), None if smoke else split_hashes


def read_runs(source, smoke, human):
    manifest, manifest_sha, published_splits = read_manifest(source, smoke)
    runs = {}
    for pair in PAIRS:
        entries = []
        for seed in manifest["seeds"]:
            path = source / "workers" / f"{pair}_{seed}.npz"
            run = read_job(path, smoke, pair, seed, manifest_sha)
            n = len(run["y"])
            expected = dict(ids=(n,), test=(n,), y=(n,), pred=(n, 5), p=(n,), logits=(n, 2),
                            certainty=(n,), recovery=(n, 5), minimal=(n, 5))
            for key, shape in expected.items():
                if run[key].shape != shape or not np.all(np.isfinite(run[key])):
                    raise ValueError(f"{path} has invalid {key}")
            if (run["test"].dtype != bool or run["ids"].dtype.kind not in "iu"
                    or not np.isin(run["y"], (0, 1)).all()
                    or not np.isin(run["pred"], (0, 1)).all()
                    or not np.array_equal(run["logits"].argmax(axis=1), run["pred"][:, 0])):
                raise ValueError(f"{path} has invalid split or predictions")
            hashes = json.loads(run["split_hashes"].item())
            if published_splits is not None and hashes != published_splits[pair]:
                raise ValueError(f"{path} has incompatible published split hashes")
            for key, mask, limit in (("validation", ~run["test"], 50000),
                                     ("test", run["test"], 50000 if smoke else 10000)):
                ids = run["ids"][mask]
                checksum = hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()
                if checksum != hashes[key] or np.any((ids < 0) | (ids >= limit)):
                    raise ValueError(f"{path} has invalid {key} IDs")
            if entries:
                for key in ("split_hashes", "ids", "test", "y"):
                    if not np.array_equal(run[key], entries[0][key]):
                        raise ValueError(f"{path} has unaligned {key}")
            join_votes(run, human if pair == "cat_dog" else None)
            entries.append(run)
        runs[pair] = entries
    return runs, manifest, manifest_sha


def publish(out):
    if out != HERE / "diagnostic_results":
        raise ValueError("Publication requires the full diagnostic results directory")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=HERE, text=True).strip()

    branch = git("branch", "--show-current")
    if not branch or git("diff", "--cached", "--name-only"):
        raise RuntimeError("Publication requires a branch and no staged edits")
    paths = [str((out / name).relative_to(HERE)) for name in REPORT_FILES]
    git("add", "--", *paths)
    if git("diff", "--cached", "--name-only"):
        git("commit", "-m", "Report Stage A answer uncertainty diagnostics", "--", *paths)
    git("push", "origin", f"HEAD:refs/heads/{branch}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--human", type=Path)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if args.smoke and args.publish:
        parser.error("Smoke reports are local only")
    if not args.smoke and args.human is None:
        parser.error("Full diagnostics require the original CIFAR-10H counts file via --human")

    from diagnostic_analysis import analyze

    source = HERE / ("resolvable_smoke" if args.smoke else "resolvable_results")
    out = HERE / ("diagnostic_smoke" if args.smoke else "diagnostic_results")
    required = ['manifest.json'] + [f'{pair}_{seed}.npz' for pair in PAIRS
                                     for seed in (SEEDS[:1] if args.smoke else SEEDS)]
    missing = [n for n in required if not (source / 'workers' / n).is_file()]
    if missing:
        parser.error(f"Missing {len(missing)} archive files in {source / 'workers'} "
                     f"(first missing file {missing[0]}). Use the original L40 checkout for full diagnostics.")
    human = None if args.smoke else counts(args.human)
    runs, manifest, manifest_sha = read_runs(source, args.smoke, human)
    analyze(runs, out, args.smoke)
    write_json(out / "configuration.json",
               dict(source=str(source.relative_to(HERE)), manifest_sha256=manifest_sha,
                    archive_configuration=manifest,
                    split_hashes={pair: json.loads(entries[0]["split_hashes"].item())
                                  for pair, entries in runs.items()},
                    diagnostic_source_sha256={name: digest(HERE / name) for name in (
                        "diagnostic_analysis.py", "diagnostic_localization.py", "run_diagnostics.py")},
                    python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    matplotlib=matplotlib.__version__))
    print(out / "report.md")
    if args.publish:
        publish(out)


if __name__ == "__main__":
    main()

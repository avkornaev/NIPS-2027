"""Run the binary Minimal Doubt Observer protocol, one process per GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
HUMAN_SHA = '9b36b4550349af56c79083356312eb4af856cc5fd3caf1f669d40b9d0bbb69ff'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def counts(path):
    if not path or digest(path) != HUMAN_SHA:
        raise ValueError('Supply the original CIFAR-10H counts file with --human. See MINIMAL_DOUBT_L40.md')
    a = np.load(path, allow_pickle=False)
    if a.shape != (10000, 10) or np.any(a < 0) or np.any(a.sum(1) == 0):
        raise ValueError('Invalid vote counts')
    return a


def join_votes(run, human):
    test = run['test']
    votes = np.zeros((len(test), 10), dtype=int)
    if human is not None:
        votes[test] = human[run['ids'][test]]
    m = votes[:, 3] + votes[:, 5]
    valid = m >= 10
    entropy = np.full(len(test), np.nan)
    p = votes[valid, 3] / m[valid]
    entropy[valid] = sum(-x * np.log2(np.maximum(x, 1e-30)) for x in (p, 1-p))
    run.update(human=entropy, votes=votes)


def read_run(path, smoke):
    with np.load(path, allow_pickle=False) as f:
        r = dict(f)
    for key in ('certainty', 'minimal', 'recovery', 'repair', 'damage', 'p'):
        if not np.all((r[key] >= 0) & (r[key] <= 1)):
            raise ValueError(f'Invalid {key} in {path}')
    for mask, size in zip((~r['test'], r['test']), (40, 40) if smoke else (1000, 2000)):
        if len(np.unique(r['ids'][mask])) != size or mask.sum() != size or r['y'][mask].sum() != size//2:
            raise ValueError(f'Invalid split in {path}')
    return r


def worker(args):
    from minimal_doubt_observer import train
    torch.set_num_threads(args.threads)
    for seed in args.worker:
        target = args.out / 'workers' / f'{seed}.npz'
        if not target.exists():
            result = train(args.data, seed, args.device, args.smoke)
            tmp = target.with_suffix('.partial.npz')
            np.savez_compressed(tmp, **result)
            read_run(tmp, args.smoke)
            tmp.replace(target)
        else:
            read_run(target, args.smoke)
            print('Reusing', target, flush=True)


def publish(out, names):
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=HERE, text=True).strip()
    branch = git('branch', '--show-current')
    if not branch or git('diff', '--cached', '--name-only'):
        raise RuntimeError('Publication requires a branch and no staged edits')
    paths = [str((out / name).relative_to(HERE)) for name in names]
    git('add', '--', *paths)
    if git('diff', '--cached', '--name-only'):
        git('commit', '-m', 'Report Minimal Doubt Observer results on Cat vs Dog', '--', *paths)
    git('push', 'origin', f'HEAD:refs/heads/{branch}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--human', type=Path)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--gpus', default='all')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--publish', action='store_true')
    p.add_argument('--worker', nargs='+', type=int, help=argparse.SUPPRESS)
    p.add_argument('--device', help=argparse.SUPPRESS)
    args = p.parse_args()
    args.out = HERE / ('minimal_doubt_smoke' if args.smoke else 'minimal_doubt_results')
    if args.worker:
        return worker(args)
    if args.smoke and args.publish:
        p.error('Smoke reports cannot be published')
    if args.threads < 1:
        p.error('Use at least one CPU thread')
    human = None if args.smoke else counts(args.human)
    seeds = [200] if args.smoke else list(range(200, 210))
    devices = ['cpu']
    if not args.smoke or args.gpus != 'all':
        n = torch.cuda.device_count()
        ids = list(range(n)) if args.gpus == 'all' else list(map(int, args.gpus.split(',')))
        if not ids or len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= n:
            p.error('Select distinct visible CUDA devices or use --smoke for CPU')
        devices = [f'cuda:{i}' for i in ids[:len(seeds)]]
    import scipy
    import matplotlib
    from minimal_doubt_analysis import analyze
    inputs = [f'data_batch_{i}' for i in range(1, 6)]
    if not args.smoke:
        inputs.append('test_batch')
    config = dict(seeds=seeds, smoke=args.smoke, student_epochs=1 if args.smoke else 20,
                  observer_epochs=1 if args.smoke else 25, split_seed=2027,
                  inputs={name: digest(args.data / name) for name in inputs},
                  training_sha256=digest(HERE / 'minimal_doubt_observer.py'),
                  human_sha256=None if args.smoke else HUMAN_SHA,
                  python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__),
                  cuda=torch.version.cuda, scipy=scipy.__version__, matplotlib=matplotlib.__version__,
                  hardware=sorted(set(torch.cuda.get_device_name(d) if d != 'cpu' else d for d in devices)))
    if not args.smoke and config['inputs']['test_batch'] != 'f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831':
        p.error('Canonical CIFAR-10 test_batch required for CIFAR-10H alignment')
    out = args.out
    work = out / 'workers'
    work.mkdir(parents=True, exist_ok=True)
    manifest = work / 'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise RuntimeError(f'Incompatible run. Archive {out} before restarting.')
    manifest.write_text(json.dumps(config, indent=2))

    def launch(i):
        batch = seeds[i::len(devices)]
        log = work / f'worker_{i}.log'
        print(devices[i], batch, log, flush=True)
        cmd = [sys.executable, '-B', str(Path(__file__).resolve()), '--data', str(args.data),
               '--threads', str(args.threads), '--device', devices[i], '--worker', *map(str, batch)]
        with log.open('a') as f:
            subprocess.run(cmd + (['--smoke'] if args.smoke else []), stdout=f, stderr=subprocess.STDOUT, check=True)

    with ThreadPoolExecutor(len(devices)) as pool:
        list(pool.map(launch, range(len(devices))))
    runs = [read_run(work / f'{s}.npz', args.smoke) for s in seeds]
    for r in runs:
        for key in ('split_hashes', 'ids', 'test', 'y'):
            np.testing.assert_array_equal(r[key], runs[0][key])
        join_votes(r, human)
    config.update(split_hashes=json.loads(str(runs[0]['split_hashes'])),
                  analysis_sha256=digest(HERE / 'minimal_doubt_analysis.py'), launcher_sha256=digest(Path(__file__)))
    (out / 'configuration.json').write_text(json.dumps(config, indent=2) + chr(10))
    analyze(runs, out, args.smoke)
    print(out / 'report.md')
    if args.publish:
        publish(out, ['configuration.json', 'report.md', 'summary.json', 'accuracy_cost.png',
                      'gain_calibration.png', 'human_strata.png'])


if __name__ == '__main__':
    main()

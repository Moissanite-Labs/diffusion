#!/usr/bin/env python3
"""Stdlib audit of two independent five-seed native training runs.

Run with --run to regenerate both native outputs, or --r4 to execute the
three isolated Python modes against the already measured immutable inputs.
Scientific gate failures are recorded as results, while audit defects exit 1.
"""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import statistics
import struct
import subprocess
import sys
from fractions import Fraction

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / 'stage2_audit_results.json'
N1_ARMS = ('naive', 'unhysteretic', 'shared_head', 'full_dense', 'random_reset', 'full_skip')
N2_ARMS = ('vanilla', 'laminar', 'overdamped')
N2_METRICS = ('mse', 'sliced_w2', 'curvature', 'excess', 'curl_rms', 'fd_relative',
              'plane_mse', 'action', 'guard_steps', 'nfe', 'diagnostic_nfe', 'guard_jvp')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes(), parse_constant=lambda value: invalid_number(value))


def invalid_number(value):
    raise ValueError(f'Nonfinite JSON number: {value}')


def stats(values):
    require(len(values) == 5 and all(math.isfinite(v) for v in values), 'Invalid five-seed series')
    return {'values': values, 'mean': statistics.mean(values), 'std': statistics.stdev(values),
            'min': min(values), 'max': max(values)}


def gains(baseline, treatment):
    require(all(x > 0 for x in baseline), 'Nonpositive relative-change denominator')
    return {'relative_reduction_of_means': 1 - statistics.mean(treatment)/statistics.mean(baseline),
            'per_seed_relative_reduction': stats([1 - y/x for x, y in zip(baseline, treatment)]),
            'sign_test': sign_test(baseline, treatment)}


def sign_test(baseline, treatment):
    wins = sum(y < x for x, y in zip(baseline, treatment))
    losses = sum(y > x for x, y in zip(baseline, treatment))
    n = wins + losses
    one = Fraction(sum(math.comb(n, k) for k in range(wins, n+1)), 2**n)
    two = min(Fraction(1), Fraction(2*sum(math.comb(n, k) for k in range(min(wins, losses)+1)), 2**n))
    return {'wins': wins, 'losses': losses, 'ties': 5-n, 'p_one_sided': float(one),
            'p_one_sided_exact': str(one), 'p_two_sided': float(two), 'p_two_sided_exact': str(two)}


def verify_splits(data):
    counts = collections.Counter()
    train = collections.defaultdict(set)
    test = collections.defaultdict(set)
    for lineno, line in enumerate(data.decode('ascii').splitlines(), 1):
        fields = line.split()
        require(len(fields) in (4, 5), f'Bad split record at {lineno}')
        task, seed_text, split, *keys = fields
        seed = int(seed_text)
        require(task in ('N1', 'N2') and 0 <= seed < 5 and split in ('train', 'test'), 'Bad split metadata')
        counts[task, seed, split] += 1
        dest = train if split == 'train' else test
        if task == 'N1':
            require(len(keys) == 1 and len(keys[0]) == 16 and set(keys[0]) <= set('01234567'), 'Invalid N1 target')
            x = list(map(int, keys[0]))
            for g in range(4):
                p, q = 4*g, 4*((g+1)%4)
                require(x[p+3] == (x[p+1]+x[q+2]) % 8, 'Invalid modular target row')
                require((x[p+1]-x[p]) % 8 in (0, 1, 7) and (x[p+2]-x[p+1]) % 8 in (0, 1, 7), 'Invalid N1 generator')
            named = [('N1_target', keys[0])]
        else:
            require(len(keys) == 2 and all(len(k) == 128 for k in keys), 'Invalid N2 float bits')
            for key in keys:
                values = struct.unpack('>16f', bytes.fromhex(key))
                require(all(math.isfinite(v) for v in values), 'Nonfinite split vector')
            named = [('N2_source', keys[0]), ('N2_target', keys[1]), ('N2_pair', ''.join(keys))]
        for name, key in named:
            require(key not in dest[name], f'Duplicate {name} in {split} at line {lineno}')
            dest[name].add(key)
    for task, ntrain, ntest in (('N1', 2048, 512), ('N2', 4096, 1024)):
        for seed in range(5):
            require(counts[task, seed, 'train'] == ntrain and counts[task, seed, 'test'] == ntest,
                    f'Wrong split counts for {task} seed {seed}')
    overlap = {name: len(train[name] & test[name]) for name in sorted(train)}
    require(all(v == 0 for v in overlap.values()), 'Global train/test overlap')
    return {'counts': {f'{task}_{seed}_{split}': count for (task, seed, split), count in sorted(counts.items())},
            'global_exact_overlap': overlap, 'global_unique_train': {k: len(v) for k, v in sorted(train.items())},
            'global_unique_test': {k: len(v) for k, v in sorted(test.items())}}


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def n2_metric_gate(seeds):
    """Check each requested metric for every seed, arm and NFE budget."""
    return len(seeds) == 5 and all(
        len(pair) == 2 and all(
            all(finite_number(row.get(key)) for key in N2_METRICS) for row in pair)
        for seed in seeds
        for pair in (seed['vanilla']['eval'], seed['laminar']['eval'], seed['laminar']['null'])
    )


def n2_reporting_gate(seeds, perf):
    """Check raw training work/footprint and derived timing/throughput."""
    training_fields = ('samples', 'macs', 'sum_worker_seconds',
                       'samples_per_worker_second', 'dense_gflops_per_worker_second')
    phase_fields = ('n2_wall', 'n2_phase_samples_per_wall_second', 'n2_phase_dense_gflops')
    names = ('vanilla', 'laminar')
    def positive(row, keys):
        return all(finite_number(row.get(key)) and row[key] > 0 for key in keys)
    return len(seeds) == 5 and len(perf) == 2 and all(
        positive(seed[name], ('train_macs', 'working_bytes'))
        for seed in seeds for name in names
    ) and all(
        positive(run, phase_fields)
        and all(positive(run.get(name + '_training', {}), training_fields) for name in names)
        and len(run['seeds']) == 5
        and all(positive(seed, ('vanilla_train', 'laminar_train')) for seed in run['seeds'])
        for run in perf
    )


def verify_structure(science, times):
    require(not science['train_only'], 'Training-only result')
    expected = {'n1_train': 2048, 'n1_test': 512, 'n2_train': 4096, 'n2_test': 1024,
                'n1_epochs': 40, 'n2_epochs': 24, 'batch': 32, 'n1_dense_heads_per_case': 192,
                'n1_trunk_macs': 20480, 'n1_head_macs': 4352, 'n2_forward_macs': 60928}
    for k, v in expected.items():
        require(science[k] == v, f'Unexpected protocol field {k}')
    require([s['seed'] for s in science['seeds']] == list(range(5)), 'Missing or reordered seeds')
    gradient = science['curl_gradient_check']
    require(0 <= gradient['jvp_relative'] < 0.05 and 0 <= gradient['parameter_gradient_relative'] < 0.05,
            'Synthetic curl derivative check exceeded 5% relative error')
    for s in science['seeds']:
        n1, v, l = s['n1'], s['vanilla'], s['laminar']
        for model, params, epochs in ((n1, 73312, 40), (v, 61392, 24), (l, 61392, 24)):
            require(model['params'] == params and model['working_bytes'] >= 16*params, 'Bad parameter or footprint count')
            require(len(model['loss']) == epochs and all(math.isfinite(x) and x >= 0 for x in model['loss']), 'Bad loss curve')
            require(model['initial'] != model['final'] and model['loss'][-1] < model['loss'][0], 'Training did not change weights and reduce loss')
        require(v['initial'] == l['initial'] and v['train_macs'] == l['train_macs'] and v['probes'] == l['probes'] == 12288,
                'Unmatched N2 initialization or training budget')
        require(len(n1['arms']) == 6 and n1['budget_diff'] == 0, 'Unmatched N1 reset budget')
        for arm_idx, arm in enumerate(n1['arms']):
            for field, bound in (('violations', 512*8), ('exact', 512), ('wrong', 512*12),
                                 ('resets', 512*15*2), ('released', 512), ('evals', 512*192)):
                require(isinstance(arm[field], int) and 0 <= arm[field] <= bound, f'Invalid N1 {field}')
            if arm_idx != 5:
                require(arm['evals'] == 512*192, 'Unmatched dense neural evaluation count')
        require(n1['arms'][3]['resets'] == n1['arms'][4]['resets'], 'Random reset count mismatch')
        for name, pair in (('vanilla', v['eval']), ('laminar', l['eval']), ('null', l['null'])):
            require(len(pair) == 2, 'Missing NFE arm')
            for nfe, metric in zip((8, 16), pair):
                require(metric['nfe'] == nfe*1024 and metric['diagnostic_nfe'] == 2*1024, f'Bad NFE count in {name}')
                require(all(math.isfinite(metric[k]) for k in N2_METRICS), f'Nonfinite flow metrics in {name}')
                require(metric['mse'] > 0 and metric['sliced_w2'] > 0 and metric['curl_rms'] > 0, 'Invalid flow errors')
                require(metric['fd_relative'] < 0.05, 'Held-out curl directional estimator failed tolerance')
                require(metric['guard_jvp'] <= (nfe-1)*1024 and metric['guard_steps'] <= metric['guard_jvp'], 'Invalid guard count')
    for t in times:
        require([s['seed'] for s in t['seeds']] == list(range(5)), 'Timing seed mismatch')
        require(all(math.isfinite(t[k]) and t[k] > 0 for k in ('generation', 'n1_wall', 'n2_wall', 'total_wall')), 'Invalid wall time')
        for seed in t['seeds']:
            require(all(math.isfinite(v) and v > 0 for k, v in seed.items() if k != 'seed'), 'Invalid worker time')


def audit():
    raw = [(ROOT / f'run{i}.json').read_bytes() for i in (1, 2)]
    split = [(ROOT / f'run{i}.splits').read_bytes() for i in (1, 2)]
    require(raw[0] == raw[1], 'Repeated native scientific output differs')
    require(split[0] == split[1], 'Repeated native split manifests differ')
    science = read_json(ROOT / 'run1.json')
    times = [read_json(ROOT / f'run{i}.timing.json') for i in (1, 2)]
    splits = verify_splits(split[0])
    verify_structure(science, times)
    seeds = science['seeds']
    n1 = {}
    for i, name in enumerate(N1_ARMS):
        arms = [s['n1']['arms'][i] for s in seeds]
        n1[name] = {k: stats([a[k] for a in arms]) for k in arms[0]}
        n1[name]['violation_rate'] = stats([a['violations']/(512*8) for a in arms])
        n1[name]['valid_rate'] = stats([a['released']/512 for a in arms])
        n1[name]['exact_target_rate'] = stats([a['exact']/512 for a in arms])
        n1[name]['token_error_rate'] = stats([a['wrong']/(512*12) for a in arms])
    full = n1['full_dense']
    n1_comparisons = {name: gains(n1[name]['violations']['values'], full['violations']['values'])
                      for name in ('naive', 'unhysteretic', 'shared_head', 'random_reset')}
    skip_counts = n1['full_skip']['evals']['values']
    dense_counts = full['evals']['values']
    skip = stats([1 - a/b for a, b in zip(skip_counts, dense_counts)])
    dense_macs = 512*16*(science['n1_trunk_macs']+12*science['n1_head_macs'])
    sparse_macs = [512*16*science['n1_trunk_macs']+a*science['n1_head_macs'] for a in skip_counts]
    parity = sum(s['n1']['parity_diff'] for s in seeds)
    same_outputs = all(n1['full_dense'][k] == n1['full_skip'][k] for k in full if k != 'evals')
    naive_v = sum(n1['naive']['violations']['values'])
    random_v = sum(n1['random_reset']['violations']['values'])
    full_v = sum(full['violations']['values'])
    fewer_flips = sum(full['flips']['values']) < sum(n1['unhysteretic']['flips']['values'])
    n2 = {}
    for name in N2_ARMS:
        pairs = [s['laminar']['null'] if name == 'overdamped' else s[name]['eval'] for s in seeds]
        n2[name] = {str(nfe): {metric: stats([p[i][metric] for p in pairs]) for metric in N2_METRICS}
                    for i, nfe in enumerate((8, 16))}
        n2[name]['nfe8_over_16'] = {metric: stats([p[0][metric]/p[1][metric] for p in pairs])
                                    for metric in ('mse', 'sliced_w2', 'curvature', 'curl_rms')}
    metrics = ('mse', 'sliced_w2', 'curvature', 'curl_rms')
    comparisons = {metric: gains(n2['vanilla']['8'][metric]['values'], n2['laminar']['8'][metric]['values']) for metric in metrics}
    null_comparisons = {metric: gains(n2['overdamped']['8'][metric]['values'], n2['laminar']['8'][metric]['values']) for metric in metrics}
    checks = {metric: comparisons[metric]['relative_reduction_of_means'] >= (0.15 if metric in ('mse', 'sliced_w2') else 0.25)
              for metric in metrics}
    gates = {
        'N1-1': {'pass': naive_v > 0 and 10*full_v <= 7*naive_v, 'threshold': '>=30% fewer constraint violations'},
        'N1-2': {'pass': fewer_flips and random_v > 0 and 5*full_v <= 4*random_v,
                    'threshold': 'strictly fewer flips than unhysteretic AND >=20% fewer violations than random reset',
                    'fewer_flips': fewer_flips, 'random_reduction_pass': random_v > 0 and 5*full_v <= 4*random_v},
        'N1-3': {'pass': 4*sum(skip_counts) <= 3*sum(dense_counts) and parity == 0 and same_outputs,
                    'threshold': '>=25% token-step head skip AND exact dense/sparse parity'},
        'N1-4': {'pass': all(t['generation']+t['n1_wall'] < 120 for t in times), 'threshold': '<120 seconds N1 wall time, both runs'},
        'N2-1': {'pass': n2_metric_gate(seeds), 'threshold': 'all requested finite metrics across five seeds and two NFE budgets'},
        'N2-2': {'pass': any(checks.values()), 'threshold': '>=15% lower MSE or sliced W2 OR >=25% lower curvature or curl RMS at NFE 8',
                    'metric_pass': checks},
    }
    perf = []
    for t in times:
        entry = dict(t)
        for name, count, model in (('n1', 2048*40, 'n1'), ('vanilla', 4096*24, 'vanilla'), ('laminar', 4096*24, 'laminar')):
            worker_seconds = sum(s[name+'_train'] for s in t['seeds'])
            work = sum(s[model]['train_macs'] for s in seeds)
            entry[name+'_training'] = {
                'samples': 5*count, 'macs': work, 'sum_worker_seconds': worker_seconds,
                'samples_per_worker_second': 5*count/worker_seconds, 'dense_gflops_per_worker_second': 2*work/worker_seconds/1e9,
                'per_seed_samples_per_second': stats([count/s[name+'_train'] for s in t['seeds']]),
                'per_seed_dense_gflops': stats([2*s[model]['train_macs']/w[name+'_train']/1e9 for s, w in zip(seeds, t['seeds'])])}
        entry['n1_phase_samples_per_wall_second'] = 5*2048*40/t['n1_wall']
        entry['n2_phase_samples_per_wall_second'] = 10*4096*24/t['n2_wall']
        entry['n2_phase_dense_gflops'] = 2*sum(s[m]['train_macs'] for s in seeds for m in ('vanilla', 'laminar'))/t['n2_wall']/1e9
        perf.append(entry)
    gates['N2-3'] = {'pass': n2_reporting_gate(seeds, perf),
                     'threshold': 'training work, time, throughput and working-set bytes reported'}
    training = {name: {'parameters': seeds[0][name]['params'], 'working_bytes': seeds[0][name]['working_bytes'],
                       'initial_loss': stats([s[name]['loss'][0] for s in seeds]),
                       'final_loss': stats([s[name]['loss'][-1] for s in seeds]),
                       'last_five_losses': [s[name]['loss'][-5:] for s in seeds]}
                for name in ('n1', 'vanilla', 'laminar')}
    for name in ('vanilla', 'laminar'):
        training[name]['initial_curl_loss'] = stats([s[name]['curl_loss'][0] for s in seeds])
        training[name]['final_curl_loss'] = stats([s[name]['curl_loss'][-1] for s in seeds])
    return {'schema': 1, 'repeatability': {'native_runs': 2, 'science_byte_identical': True, 'splits_byte_identical': True,
                                         'science_sha256': sha(raw[0]), 'splits_sha256': sha(split[0]),
                                         'source_sha256': sha((ROOT/'dssc_stage2_neural.cpp').read_bytes()),
                                         'binary_sha256': sha((ROOT/'dssc_stage2_neural').read_bytes())},
            'splits': splits, 'training': training, 'curl_gradient_check': science['curl_gradient_check'],
            'n1': n1, 'n1_comparisons': n1_comparisons, 'n1_skip': {'head_skip_rate': skip, 'literal_scan_parity_diff': parity,
                       'equal_outcomes': same_outputs, 'matched_reset_budget_diff': sum(s['n1']['budget_diff'] for s in seeds),
                       'dense_macs_per_seed': dense_macs, 'sparse_macs_per_seed': sparse_macs,
                       'dense_macs_saved_fraction': stats([1-x/dense_macs for x in sparse_macs])},
            'n2': n2, 'n2_comparisons_nfe8': comparisons, 'n2_null_comparisons_nfe8': null_comparisons,
            'timing': perf, 'kill_gates': gates, 'passed': sum(g['pass'] for g in gates.values()),
            'failed': sum(not g['pass'] for g in gates.values())}


def run_native():
    for i in (1, 2):
        with (ROOT / f'run{i}.log').open('wb') as log:
            subprocess.run([str(ROOT/'dssc_stage2_neural'), f'run{i}'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def r4():
    outputs, artifacts = [], []
    for label, flags in (('A', ['-I', '-B']), ('B', ['-I', '-O', '-B']), ('C', ['-I', '-B', '-W', 'error'])):
        proc = subprocess.run([sys.executable, *flags, str(Path(__file__).resolve())], capture_output=True, check=True)
        require(not proc.stderr, f'Unexpected R4 stderr in {label}')
        (ROOT/f'r4_out_{label}.txt').write_bytes(proc.stdout)
        outputs.append(proc.stdout)
        artifacts.append(AUDIT.read_bytes())
    require(outputs[0] == outputs[1] == outputs[2], 'R4 stdout parity failed')
    require(artifacts[0] == artifacts[1] == artifacts[2], 'R4 JSON parity failed')
    summary = f'3x R4 byte-identical; stdout SHA-256 {sha(outputs[0])}\nAudit JSON SHA-256 {sha(artifacts[0])}\n'
    (ROOT/'r4_sha256.txt').write_text(summary, encoding='ascii')
    print(summary, end='')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='run both native repetitions before auditing')
    parser.add_argument('--r4', action='store_true', help='also run three independent Python audit modes')
    args = parser.parse_args()
    if args.run:
        run_native()
    result = audit()
    require(result['n1_skip']['literal_scan_parity_diff'] == 0, 'Scan parity failure')
    require(result['n1_skip']['matched_reset_budget_diff'] == 0, 'Reset budget mismatch')
    require(all(value == 0 for value in result['splits']['global_exact_overlap'].values()),
            'Train/test overlap')
    content = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('ascii')
    AUDIT.write_bytes(content)
    print(f"Stage 2 scientific gates: {result['passed']} PASS, {result['failed']} FAIL")
    for name, gate in result['kill_gates'].items():
        print(name, 'PASS' if gate['pass'] else 'FAIL')
    print('Literal scan parity diffs:', result['n1_skip']['literal_scan_parity_diff'])
    print('Matched reset budget diffs:', result['n1_skip']['matched_reset_budget_diff'])
    print('Global train/test overlap:', sum(result['splits']['global_exact_overlap'].values()))
    print(f'Audit SHA-256 {sha(content)}')
    if args.r4:
        r4()


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        print(f'AUDIT ERROR: {exc}', file=sys.stderr)
        sys.exit(1)

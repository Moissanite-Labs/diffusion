"""Portable regressions for scientific outcomes versus audit failures."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / 'cpp20/stage2_neural/verify_stage2_neural.py'
spec = importlib.util.spec_from_file_location('stage2_audit', SOURCE)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def fixture(full_flips):
    def trained(params, epochs):
        return dict(params=params, working_bytes=16*params, loss=[2]*(epochs-1)+[1],
                    initial='before', final='after', train_macs=100, probes=12288,
                    curl_loss=[2, 1])

    def pair(error):
        return [dict.fromkeys(audit.N2_METRICS, error) |
                dict(nfe=nfe*1024, diagnostic_nfe=2048, fd_relative=.01,
                     guard_steps=0, guard_jvp=0) for nfe in (8, 16)]

    def arm(violations, flips, evals=512*192):
        return dict(violations=violations, flips=flips, exact=2, wrong=3,
                    resets=1, released=4, evals=evals)

    seeds = [dict(seed=i, n1=trained(73312, 40) | dict(
        arms=[arm(100, 100), arm(100, 100), arm(100, 100), arm(40, full_flips),
              arm(100, 100), arm(40, full_flips, 512*90)],
        budget_diff=0, parity_diff=0),
        vanilla=trained(61392, 24) | dict(eval=pair(1.0)),
        laminar=trained(61392, 24) | dict(eval=pair(.5), null=pair(2.0)))
        for i in range(5)]
    science = dict(train_only=False, n1_train=2048, n1_test=512, n2_train=4096,
                   n2_test=1024, n1_epochs=40, n2_epochs=24, batch=32,
                   n1_dense_heads_per_case=192, n1_trunk_macs=20480,
                   n1_head_macs=4352, n2_forward_macs=60928, seeds=seeds,
                   curl_gradient_check=dict(jvp_relative=.01, parameter_gradient_relative=.01))
    timing = dict(generation=1, n1_wall=1, n2_wall=1, total_wall=3,
                  seeds=[dict(seed=i, n1_train=1, vanilla_train=1, laminar_train=1)
                         for i in range(5)])
    return science, timing


class AuditTests(unittest.TestCase):
    def run_fixture(self, flips, *, parity=0):
        science, timing = fixture(flips)
        science['seeds'][0]['n1']['parity_diff'] = parity
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in (1, 2):
                (root / f'run{i}.json').write_text(json.dumps(science))
                (root / f'run{i}.splits').write_bytes(b'synthetic')
                (root / f'run{i}.timing.json').write_text(json.dumps(timing))
            for name in ('dssc_stage2_neural.cpp', 'dssc_stage2_neural'):
                (root / name).write_bytes(b'placeholder')
            output = root / 'audit.json'
            # Split parsing and native generation are not the subject of this fixture.
            with patch.multiple(audit, ROOT=root, AUDIT=output), \
                 patch.object(audit, 'verify_splits', return_value={'global_exact_overlap': {}}), \
                 patch('sys.argv', ['verify_stage2_neural.py']), contextlib.redirect_stdout(io.StringIO()):
                audit.main()
            return json.loads(output.read_text())

    def test_gate_may_pass_or_fail_without_breaking_audit(self):
        for flips, passes in ((99, True), (100, False), (101, False)):
            with self.subTest(flips=flips):
                result = self.run_fixture(flips)
                self.assertIs(result['kill_gates']['N1-2']['pass'], passes)
                self.assertEqual(result['failed'], int(not passes))
                self.assertTrue(result['kill_gates']['N2-1']['pass'])
                self.assertTrue(result['kill_gates']['N2-3']['pass'])

    def test_broken_protocol_still_fails(self):
        with self.assertRaisesRegex(ValueError, 'Scan parity failure'):
            self.run_fixture(99, parity=1)

    def test_n2_missing_or_nonfinite_metric_is_not_a_pass(self):
        science, _ = fixture(99)
        seeds = science['seeds']
        self.assertTrue(audit.n2_metric_gate(seeds))
        row = seeds[-1]['laminar']['null'][-1]
        row['mse'] = float('inf')
        self.assertFalse(audit.n2_metric_gate(seeds))
        del row['mse']
        self.assertFalse(audit.n2_metric_gate(seeds))

    def test_n2_reporting_rejects_missing_or_nonpositive_work(self):
        science, timing = fixture(99)
        for name in ('vanilla', 'laminar'):
            timing[name+'_training'] = dict(samples=1, macs=1, sum_worker_seconds=1,
                samples_per_worker_second=1, dense_gflops_per_worker_second=1)
        timing.update(n2_phase_samples_per_wall_second=1, n2_phase_dense_gflops=1)
        seeds = science['seeds']
        self.assertTrue(audit.n2_reporting_gate(seeds, [timing, timing]))
        del timing['laminar_training']['samples_per_worker_second']
        self.assertFalse(audit.n2_reporting_gate(seeds, [timing, timing]))
        timing['laminar_training']['samples_per_worker_second'] = 1
        seeds[0]['vanilla']['train_macs'] = 0
        self.assertFalse(audit.n2_reporting_gate(seeds, [timing, timing]))


if __name__ == '__main__':
    unittest.main()

"""GC experiment controls must preserve defaults and isolate worker processes."""
import gc
import multiprocessing as mp
import os
from pathlib import Path
import json
import shutil
import unittest
from unittest.mock import patch
from uuid import uuid4

from gc_runtime import MainThreadGC
from online_core import Config
from timing_diagnostics import TimingDiagnostics
from online_experiment import run_live


def report_gc(result):
    result.value = int(gc.isenabled())


class GCTests(unittest.TestCase):
    def setUp(self):
        self.enabled = gc.isenabled()
        self.thresholds = gc.get_threshold()

    def tearDown(self):
        if self.enabled:
            gc.enable()
        else:
            gc.disable()
        self.assertEqual(gc.get_threshold(), self.thresholds)

    def test_default_and_precollect(self):
        for mode, expected in (('default', 0), ('precollect', 1)):
            control = MainThreadGC(mode)
            with patch('gc_runtime.gc.collect', return_value=7) as collect:
                control.prepare('training', 'waiting', -1)
                control.end_stimulus('draining', 24000)
                control.prepare('test', 'catchup', 24010)
                self.assertEqual(collect.call_count, expected)
                self.assertEqual(gc.isenabled(), self.enabled)
            control.restore()

    def test_paused_mode_boundaries_and_exception_restore(self):
        for initially_enabled in (True, False):
            gc.enable() if initially_enabled else gc.disable()
            control = MainThreadGC('stimulus_paused')
            with patch('gc_runtime.gc.collect', return_value=0) as collect:
                try:
                    control.prepare('training', 'waiting', -1)
                    self.assertFalse(gc.isenabled())
                    control.end_stimulus('draining', 24000)
                    self.assertEqual(gc.isenabled(), initially_enabled)
                    control.prepare('test', 'catchup', 24010)
                    self.assertFalse(gc.isenabled())
                    self.assertEqual(collect.call_count, 2)
                    raise InterruptedError('simulated abort')
                except InterruptedError:
                    pass
                finally:
                    control.restore()
                self.assertEqual(gc.isenabled(), initially_enabled)

    def test_invalid_policy_and_stimulus_collection_rejected(self):
        with self.assertRaises(ValueError):
            Config(gc_policy='unknown').validate()
        control = MainThreadGC('stimulus_paused')
        with patch('gc_runtime.gc.collect') as collect:
            for stage in ('training', 'test_warmup', 'online'):
                with self.assertRaises(ValueError):
                    control.prepare('test', stage, 0)
            collect.assert_not_called()

    def test_memory_checkpoints_and_gc_event_attribution(self):
        control = MainThreadGC('default')
        count = len(control.checkpoints)
        control.sample(10., 'training', 1)
        control.sample(11., 'training', 2)
        self.assertEqual(len(control.checkpoints), count+1)
        if os.name == 'nt':
            self.assertGreater(control.checkpoints[-1]['memory']['private_bytes'], 0)
        timing = TimingDiagnostics()
        timing.stage, timing.frame = 'catchup', 30
        timing.attach()
        try:
            gc.collect(2)
        finally:
            timing.detach()
        event = next(e for e in timing.gc_events if e['generation'] == 2)
        self.assertEqual(event['stage'], 'catchup')
        self.assertEqual(event['frame_at_start'], 30)
        self.assertGreater(event['thread_native_id'], 0)

    def test_live_exception_restores_gc(self):
        root = Path('smoke_gc_tests').resolve()
        output = root/uuid4().hex
        output.mkdir(parents=True)
        try:
            cfg = Config(gc_policy='stimulus_paused', timing_diagnostics=False).validate()
            with patch('online_experiment.Schedule.advance', side_effect=RuntimeError('injected main failure')):
                result = run_live(cfg, output, simulate=True, headless=True)
            self.assertNotEqual(result, 0)
            self.assertEqual(gc.isenabled(), self.enabled)
            report = json.loads((output/'gc_policy.json').read_text())
            self.assertEqual(report['restored_enabled'], self.enabled)
            prepared = [e for e in report['checkpoints'] if e['event']=='training_prepare_after']
            self.assertEqual(len(prepared), 1)
            self.assertFalse(prepared[0]['enabled'])
            self.assertFalse((output/'fit_input').exists())
        finally:
            self.assertEqual(output.resolve().parent, root)
            shutil.rmtree(output)

    def test_spawned_worker_keeps_automatic_gc(self):
        ctx = mp.get_context('spawn')
        result = ctx.RawValue('i', -1)
        control = MainThreadGC('stimulus_paused')
        p = ctx.Process(target=report_gc, args=(result,))
        try:
            control.prepare('training', 'waiting', -1)
            p.start()
            p.join(10)
            self.assertEqual(result.value, 1)
            self.assertEqual(p.exitcode, 0)
        finally:
            control.restore()
            if p.pid is not None:
                if p.is_alive():
                    p.terminate()
                p.join(5)


if __name__ == '__main__':
    unittest.main()

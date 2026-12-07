"""eTRCA snapshot equivalence and real spawned-process consumption contracts."""
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import time
import unittest
from uuid import uuid4

import joblib
import numpy as np

from fit_runtime import (FitControl, TrainingStore, fitting_worker, load_model,
                         poll_fitter, clear_fit_temporaries)
from online_core import Config, Epoch, TimeModelBank, FIT, TRAIN, metadata_columns
from online_experiment import OnlineState, Schedule, decoder_worker, publish_rows
from test_sliding_etrca import fixture, collect
from util import SharedState


def delayed_fitter(share, cfg, output, control, task_id, entered, release):
    original = TimeModelBank.fit
    def delayed(bank, **kwargs):
        entered.set()
        if not release.wait(15):
            raise RuntimeError('Test fit gate timed out')
        return original(bank, **kwargs)
    TimeModelBank.fit = delayed
    fitting_worker(share, cfg, output, control, task_id)


class FitTests(unittest.TestCase):
    def setUp(self):
        self.output = Path('smoke_fit_tests')/uuid4().hex
        self.output.mkdir(parents=True)
        self.processes = []

    def tearDown(self):
        for p in self.processes:
            if p.is_alive():
                p.terminate()
            p.join(5)
        shutil.rmtree(self.output)

    def spawn(self, target, args):
        p = mp.Process(target=target, args=args)
        self.processes.append(p)
        p.start()
        return p

    def wait_for(self, predicate, timeout=15):
        end = time.perf_counter()+timeout
        while not predicate():
            if time.perf_counter() > end:
                self.fail('Timed out waiting for worker')
            time.sleep(.005)

    def snapshot(self, cfg, task_id):
        original, stored = TimeModelBank(cfg), TimeModelBank(cfg)
        store = TrainingStore(self.output, cfg, chunk_epochs=3)
        rng = np.random.default_rng(42)
        probes = []
        for slot in range(cfg.slot_count):
            for label in range(4):
                for trial in range(cfg.min_samples):
                    x = rng.normal(size=(len(cfg.eeg_channels), cfg.window_size//cfg.decimation))
                    e = Epoch(0, cfg.window_size, x, label, label+1, True, False, 0, 1, slot, slot*cfg.step_frames)
                    original.collect(e)
                    stored.collect(store.append(e))
            probes.append(x)
        store.seal(stored, task_id)
        return original, probes

    def test_spawned_fit_equivalence_and_artifact_validation(self):
        for window, step in ((100, 25), (500, 50)):
            with self.subTest(window=window, step=step):
                cfg = Config(window_ms=window, step_ms=step, min_samples=2, ring_seconds=2).validate()
                original, probes = self.snapshot(cfg, 'test')
                original.fit()
                share, control = OnlineState(cfg), FitControl()
                control.input_ready.set()
                p = self.spawn(fitting_worker, (share, cfg, str(self.output), control, 'test'))
                self.wait_for(lambda: not p.is_alive())
                poll_fitter(p, control)
                self.assertTrue(control.exited.is_set())
                self.assertEqual(control.completed_slots.value, cfg.slot_count)
                model = load_model(self.output/'frozen_model.joblib', cfg, 'test')
                np.testing.assert_array_equal(original.counts, model.counts)
                self.assertEqual(json.loads(json.dumps(original.training_index)), model.training_index)
                for slot, x in enumerate(probes):
                    np.testing.assert_allclose(original.banks[slot].templates, model.banks[slot].templates)
                    a, sa = original.predict(slot, x)
                    b, sb = model.predict(slot, x)
                    self.assertEqual(a, b)
                    np.testing.assert_allclose(sa, sb, rtol=1e-10, atol=1e-10)
                with self.assertRaises(ValueError):
                    load_model(self.output/'frozen_model.joblib', cfg, 'wrong-task')
                artifact = joblib.load(self.output/'frozen_model.joblib')
                artifact['models']['eTRCA'].banks[0].weights[0, 0] = np.nan
                joblib.dump(artifact, self.output/'corrupt.joblib')
                with self.assertRaises(ValueError):
                    load_model(self.output/'corrupt.joblib', cfg, 'test')
                clear_fit_temporaries(self.output)
                self.assertFalse((self.output/'fit_input').exists())

    def test_decoder_consumes_during_fit_and_installs_only_after_exit(self):
        cfg = Config(min_samples=2, ring_seconds=2).validate()
        share, control = OnlineState(cfg), FitControl()
        entered, release = mp.Event(), mp.Event()
        decoder = self.spawn(decoder_worker, (share, cfg, str(self.output), ['eTRCA'], control, 'live'))
        fitter = self.spawn(delayed_fitter, (share, cfg, str(self.output), control, 'live', entered, release))
        def feed(raw, meta):
            rows = np.concatenate((raw, np.zeros((len(raw), len(SharedState.STATE_COLUMNS))), meta), axis=1)
            for start in range(0, len(rows), 200):
                publish_rows(share, rows[start:start+200])
                target = share.buff_idx.value
                self.wait_for(lambda: share.read_idx.value == target or share.failed.value)
                self.assertFalse(share.failed.value)
        expected = []
        for label in range(4):
            raw, meta = fixture(cfg, seconds=5)
            meta[:, 0], meta[:, 3], meta[:, -3] = label+1, label+1, label+1
            meta[:cfg.fs, 1] = 0
            _, epochs = collect(cfg, raw, meta)
            offset = share.buff_idx.value
            expected.extend((e.time_slot, e.start_frame, e.label, e.segment,
                             e.start+offset, e.stop+offset, e.stimulus_id) for e in epochs)
            feed(raw, meta)
        # Drain a full window before requesting the immutable snapshot.
        raw = np.zeros((cfg.window_size+200, 9))
        meta = np.zeros((len(raw), len(metadata_columns(4))))
        meta[:, 2] = FIT
        feed(raw, meta)
        self.assertTrue(share.train_ready.value)
        share.stage.value = FIT
        share.fit_requested.value = True
        self.assertTrue(entered.wait(15))
        self.assertFalse(share.frozen.value)
        before = share.read_idx.value
        for _ in range(10):
            feed(raw, meta)
        self.assertGreater(share.read_idx.value, before)
        self.assertFalse(share.frozen.value)
        release.set()
        self.wait_for(lambda: not fitter.is_alive())
        self.assertFalse(share.frozen.value)  # Parent has not confirmed process exit yet.
        poll_fitter(fitter, control)
        self.wait_for(lambda: share.frozen.value)
        share.is_running.value = False
        decoder.join(10)
        self.assertEqual(decoder.exitcode, 0)
        self.assertFalse(share.failed.value)
        training = json.loads((self.output/'training.json').read_text())
        self.assertEqual(training['windows'], [list(row) for row in expected])
        self.assertEqual(control.completed_slots.value, cfg.slot_count)
        clear_fit_temporaries(self.output)

    def test_cancelled_and_invalid_snapshot_never_publish_model(self):
        cfg = Config(min_samples=2).validate()
        self.snapshot(cfg, 'expected')
        share, control = OnlineState(cfg), FitControl()
        control.input_ready.set()
        p = self.spawn(fitting_worker, (share, cfg, str(self.output), control, 'wrong'))
        self.wait_for(lambda: not p.is_alive())
        with self.assertRaises(RuntimeError):
            poll_fitter(p, control)
        self.assertTrue(share.failed.value)
        self.assertFalse(control.exited.is_set())
        self.assertFalse((self.output/'frozen_model.joblib').exists())
        share, control = OnlineState(cfg), FitControl()
        share.is_running.value = False
        p = self.spawn(fitting_worker, (share, cfg, str(self.output), control, 'expected'))
        self.wait_for(lambda: not p.is_alive())
        self.assertEqual(p.exitcode, 0)
        self.assertFalse(control.archive_ready.is_set())
        clear_fit_temporaries(self.output)

    def test_timeout_and_cancellation_during_fit(self):
        cfg = Config(min_samples=2, fit_timeout_seconds=.1).validate()
        schedule, share = Schedule(cfg), OnlineState(cfg)
        schedule.stage, schedule.stage_start = FIT, 0.
        with self.assertRaisesRegex(RuntimeError, 'fit exceeded'):
            schedule.advance(1., share)
        self.assertIsNone(schedule.test_ready_time)
        for forced in (False, True):
            with self.subTest(forced=forced):
                self.snapshot(cfg, 'cancel')
                share, control = OnlineState(cfg), FitControl()
                entered, release = mp.Event(), mp.Event()
                control.input_ready.set()
                p = self.spawn(delayed_fitter, (share, cfg, str(self.output), control,
                                               'cancel', entered, release))
                self.assertTrue(entered.wait(15))
                share.is_running.value = False
                if forced:
                    p.terminate()
                else:
                    release.set()
                self.wait_for(lambda: not p.is_alive())
                with self.assertRaises(RuntimeError):
                    poll_fitter(p, control)
                self.assertFalse(control.archive_ready.is_set())
                self.assertFalse(share.frozen.value)
                self.assertFalse((self.output/'frozen_model.joblib').exists())
                clear_fit_temporaries(self.output)
                self.assertFalse((self.output/'fit_input').exists())


if __name__ == '__main__':
    mp.freeze_support()
    unittest.main()

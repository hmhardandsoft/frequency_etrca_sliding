"""Software contracts for timing, leakage, eTRCA and balanced scheduling."""
import random
import threading
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.signal import sosfilt
from online_core import (Config, EpochStream, CausalPreprocessor, TimeModelBank, EnsembleTRCA,
                         FrequencyPattern, metadata_columns, TRAIN, ONLINE, WAIT_TEST, WARMUP,
                         END, DRAIN, WAIT, LABEL, TRAIN_VALID, STAGE, SEGMENT, VALID, INTENSITY)
from online_experiment import Schedule, balanced_test_labels, training_ready, draw_frame


def fixture(cfg, seconds=3, stage=TRAIN):
    n = round(seconds*cfg.fs)
    raw = np.random.default_rng(5).normal(size=(n, 9))
    meta = np.zeros((n, len(metadata_columns(4))))
    meta[:, LABEL] = meta[:, TRAIN_VALID] = meta[:, SEGMENT] = meta[:, VALID] = 1
    meta[:, STAGE] = stage
    frames = np.arange(n)*cfg.refresh_rate//cfg.fs
    pattern = FrequencyPattern(cfg)
    meta[:, INTENSITY:INTENSITY+4] = [pattern.intensities(int(f)) for f in frames]
    meta[:, -3], meta[:, -2], meta[:, -1] = 1, frames, 1
    return raw, meta


def collect(cfg, raw, meta, chunk=137):
    stream, epochs = EpochStream(cfg), []
    for i in range(0, len(raw), chunk):
        epochs.extend(stream.feed(raw[i:i+chunk], meta[i:i+chunk]))
    return stream, epochs


class SlidingTests(unittest.TestCase):
    def test_defaults_and_configurable_windows(self):
        for window in (100, 500):
            for refresh in (120, 600):
                cfg = Config(window_ms=window, refresh_rate=refresh).validate()
                self.assertEqual(cfg.slot_count, 40)
                self.assertEqual(cfg.window_size, window*2)
                self.assertFalse(cfg.enable_rereference)
                self.assertEqual(cfg.online_cue_count, 32)
                self.assertEqual(cfg.training_blocks, 10)
        self.assertEqual(Config(step_ms=50).validate().slot_count, 20)
        for kwargs in (dict(step_ms=20), dict(step_ms=30), dict(window_ms=.1),
                       dict(window_ms=4000), dict(step_ms=0), dict(window_ms=float('nan')),
                       dict(training_blocks=1.5), dict(test_trials_per_target=0),
                       dict(task_m=2), dict(train_trial_seconds=4), dict(bandpass=(95, 5))):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Config(**kwargs).validate()
        with self.assertRaises(TypeError):
            Config(online_seconds=120)

    def test_window_grid_crosses_cycle_and_is_causal(self):
        for window in (100, 500):
            cfg = Config(window_ms=window).validate()
            raw, meta = fixture(cfg)
            stream = EpochStream(cfg)
            self.assertEqual(stream.feed(raw[:cfg.window_size-1], meta[:cfg.window_size-1]), [])
            first = stream.feed(raw[cfg.window_size-1:cfg.window_size], meta[cfg.window_size-1:cfg.window_size])
            self.assertEqual(len(first), 1)
            self.assertEqual((first[0].start, first[0].stop), (0, cfg.window_size))
            _, epochs = collect(cfg, raw, meta)
            expected = list(range(0, len(raw)-cfg.window_size+1, cfg.step_samples))
            self.assertEqual([e.start for e in epochs], expected)
            self.assertEqual([e.time_slot for e in epochs], [i % 40 for i in range(len(epochs))])
            cross = next(e for e in epochs if e.start == 1950)
            self.assertEqual(cross.time_slot, 39)
            self.assertEqual(cross.stop, 1950+cfg.window_size)
            self.assertTrue(all(e.x.shape == (6, window) for e in epochs))

    def test_chunk_invariance_and_restart(self):
        cfg = Config(window_ms=500).validate()
        raw, meta = fixture(cfg, seconds=4)
        boundary = 4000
        meta[boundary:, -3] = 2
        meta[boundary:, -2] -= cfg.refresh_rate*2
        _, a = collect(cfg, raw, meta, chunk=10)
        _, b = collect(cfg, raw, meta, chunk=len(raw))
        self.assertEqual([(e.start, e.time_slot, e.stimulus_id) for e in a],
                         [(e.start, e.time_slot, e.stimulus_id) for e in b])
        for x, y in zip(a, b):
            np.testing.assert_allclose(x.x, y.x, atol=1e-12)
        self.assertFalse(any(e.start < boundary < e.stop for e in a))
        restarted = next(e for e in a if e.stimulus_id == 2)
        self.assertEqual((restarted.start, restarted.time_slot), (boundary, 0))

    def test_training_switch_skip_and_invalid_raw_sample(self):
        cfg = Config(window_ms=500).validate()
        raw, meta = fixture(cfg, seconds=5)
        meta[:2000, TRAIN_VALID] = 0
        meta[5000:, LABEL] = 2
        meta[5000:, SEGMENT] = 2
        meta[5000:7000, TRAIN_VALID] = 0
        meta[8001, VALID] = 0  # discarded by decimation, still invalidates window
        _, epochs = collect(cfg, raw, meta)
        self.assertTrue(epochs)
        for e in epochs:
            self.assertGreaterEqual(e.start, 2000)
            self.assertFalse(e.start < 7000 and e.stop > 5000)
            self.assertFalse(e.start <= 8001 < e.stop)

    def test_online_labels_and_switches_do_not_route_or_filter_windows(self):
        cfg = Config(window_ms=500).validate()
        raw, meta = fixture(cfg, stage=ONLINE)
        meta[:500, STAGE] = WARMUP
        meta[2500:, LABEL], meta[2500:, SEGMENT] = 3, 7
        _, a = collect(cfg, raw, meta)
        hidden = meta.copy()
        hidden[:, LABEL] = 0
        hidden[:, TRAIN_VALID] = 0
        hidden[:, SEGMENT] = -1
        hidden[:, INTENSITY:INTENSITY+4] = 0  # no edge/intensity dependence
        _, b = collect(cfg, raw, hidden)
        self.assertEqual([(e.start, e.time_slot) for e in a], [(e.start, e.time_slot) for e in b])
        self.assertTrue(any(e.start < 2500 < e.stop for e in a))
        self.assertTrue(all(e.online and not e.training for e in b))
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x.x, y.x)

    def test_batched_skipped_grid_frame_and_large_gaps(self):
        cfg = Config(refresh_rate=600).validate()
        raw, meta = fixture(cfg)
        # 10-sample snapshots can skip grid frames at 600 Hz.
        for start in range(0, len(meta), 10):
            meta[start:start+10, -2] = meta[start, -2]+1
        stream, epochs = collect(cfg, raw, meta)
        self.assertGreater(stream.mapping['interpolated_events'], 0)
        self.assertEqual(set(e.time_slot for e in epochs), set(range(40)))
        meta[2000:2600, -2] = meta[1999, -2]
        stream, epochs = collect(cfg, raw, meta)
        self.assertGreater(stream.mapping['gap_resets'], 0)
        self.assertFalse(any(e.start < 2400 and e.stop > 2300 for e in epochs))

    def test_preprocessing_matches_full_causal_reference(self):
        for reref in (False, True):
            cfg = Config(enable_rereference=reref).validate()
            raw, _ = fixture(cfg)
            filt = CausalPreprocessor(cfg)
            x = raw[:, cfg.eeg_channels].copy()
            if reref:
                x -= raw[:, cfg.reference_channels].mean(axis=1, keepdims=True)
            expected = sosfilt(filt.sos, sosfilt(filt.notch, x, axis=0), axis=0)[::2].T
            actual = np.concatenate([filt.process(raw[i:i+137])[1] for i in range(0, len(raw), 137)], axis=1)
            np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_etrca_covariance_templates_and_scores(self):
        rng = np.random.default_rng(44)
        groups = [rng.normal(size=(6, 4, 100)) for _ in range(4)]
        model = EnsembleTRCA().fit(groups)
        for c, trials in enumerate(groups):
            np.testing.assert_allclose(model.templates[c], np.mean(trials, axis=0))
            dc = trials-trials.mean(axis=2, keepdims=True)
            q = sum(x@x.T for x in dc)
            s = sum(dc[i]@dc[j].T for i in range(6) for j in range(6) if i != j)
            ridge = max(np.trace(q)/4*1e-8, 1e-12)
            q += np.eye(4)*ridge
            w = model.weights[:, c]
            eigenvalue = (w@s@w)/(w@q@w)
            np.testing.assert_allclose(s@w, eigenvalue*q@w, atol=1e-9)
        x = rng.normal(size=(4,100))
        expected = [np.corrcoef((model.weights.T@x).ravel(),
                               (model.weights.T@t).ravel())[0,1] for t in model.templates]
        np.testing.assert_allclose(model.scores(x), expected)

    def test_fit_all_slots_and_freeze_for_both_window_lengths(self):
        for window in (100, 500):
            cfg = Config(window_ms=window, min_samples=2).validate()
            bank = TimeModelBank(cfg)
            for c in range(4):
                raw, meta = fixture(cfg, seconds=5)
                meta[:, LABEL], meta[:, SEGMENT] = c+1, c+1
                meta[:cfg.fs, TRAIN_VALID] = 0
                _, epochs = collect(cfg, raw*(c+1), meta)
                for e in epochs:
                    bank.collect(e)
            self.assertTrue(bank.ready())
            self.assertEqual(bank.counts.shape, (40,4))
            self.assertGreaterEqual(bank.counts.min(), 3)
            bank.fit()
            self.assertEqual(len(bank.banks), 40)
            label, scores = bank.predict(epochs[-1].time_slot, epochs[-1].x)
            self.assertIn(label, range(4))
            self.assertEqual(scores.shape, (4,))
            with self.assertRaises(ValueError):
                bank.collect(epochs[-1])
            with self.assertRaises(RuntimeError):
                bank.fit()


class ScheduleTests(unittest.TestCase):
    def test_global_balanced_randomization_many_seeds(self):
        sequences = set()
        non_blocked = False
        for count in (1, 2, 8, 15):
            for seed in range(100):
                labels = balanced_test_labels(count, random.Random(seed))
                self.assertEqual(Counter(labels), {1:count, 2:count, 3:count, 4:count})
                self.assertTrue(all(a != b for a,b in zip(labels, labels[1:])))
                sequences.add(tuple(labels))
                non_blocked |= any(len(set(labels[i:i+4])) < 4 for i in range(0,len(labels),4))
        self.assertTrue(non_blocked)
        self.assertGreater(len(sequences), 100)

    def test_training_and_test_durations_reproducible(self):
        cfg = Config(test_seed=123).validate()
        a, b = Schedule(cfg), Schedule(cfg)
        self.assertEqual(a.test_trials, b.test_trials)
        self.assertEqual(len(a.cues), 40)
        self.assertEqual(Counter(l for l,d in a.cues), {1:10,2:10,3:10,4:10})
        self.assertTrue(all(d == 5 for l,d in a.cues))
        self.assertTrue(all(3 <= d <= 5 for l,d in a.test_trials))
        self.assertGreater(len(set(d for l,d in a.test_trials)), 1)
        self.assertEqual(a.method_order, ['eTRCA'])

    def test_only_complete_final_trial_ends_test(self):
        schedule = Schedule(Config(test_seed=3).validate())
        schedule.stage = ONLINE
        schedule.online_start = 0
        schedule.next_online()
        now = 0
        for i in range(32):
            schedule.cue_start = now
            duration = schedule.online_cue[1]
            schedule.advance(now+duration-.001, None)
            self.assertEqual(schedule.stage, ONLINE)
            now += duration+.001
            schedule.advance(now, None)
            self.assertEqual(schedule.stage, END if i == 31 else ONLINE)
        self.assertEqual(schedule.test_records[0]['completed_per_target'], [8]*4)
        self.assertEqual(schedule.test_records[0]['cue_count_completed'], 32)

    def test_test_requires_new_space_after_readiness(self):
        schedule = Schedule(Config().validate())
        schedule.stage = WAIT_TEST
        share = SimpleNamespace(prediction_lock=threading.Lock(),
            predict_label=SimpleNamespace(value=4), prediction_time=SimpleNamespace(value=1),
            prediction_id=SimpleNamespace(value=1))
        with patch.object(schedule, 'decoder_ready', return_value=True):
            schedule.advance(1, share, start_test=True)
            self.assertEqual(schedule.stage, WAIT_TEST)  # prompt not yet shown
            schedule.test_ready_time = 1
            schedule.advance(2, share)
            self.assertEqual(schedule.stage, WAIT_TEST)
            schedule.advance(3, share, start_test=True)
            self.assertEqual(schedule.stage, WARMUP)
            self.assertEqual(share.predict_label.value, 0)
        self.assertEqual(schedule.test_records[0]['space_accepted_at'], 3)

    def test_training_readiness_and_wait_screen(self):
        cfg = Config().validate()
        share = SimpleNamespace(recorder_ready=SimpleNamespace(value=False),
                                buff_idx=SimpleNamespace(value=10), last_batch=SimpleNamespace(value=1))
        self.assertFalse(training_ready(share,cfg,1))
        share.recorder_ready.value = True
        self.assertTrue(training_ready(share,cfg,1))
        self.assertFalse(training_ready(share,cfg,10))
        from unittest.mock import Mock
        stim, graphics = Mock(), Mock()
        draw_frame(stim, graphics, cfg, WAIT_TEST, 0, 0, [0]*4)
        stim._draw_centered_text_5x7.assert_called_once_with('PRESS SPACE TO START', pixel_size=3.)

    def test_no_auto_extra_training_blocks(self):
        schedule = Schedule(Config().validate())
        schedule.stage = DRAIN
        share = SimpleNamespace(drained=SimpleNamespace(value=True), train_ready=SimpleNamespace(value=False))
        with self.assertRaises(RuntimeError):
            schedule.advance(1, share)
        self.assertEqual(schedule.blocks, 10)


if __name__ == '__main__':
    unittest.main()

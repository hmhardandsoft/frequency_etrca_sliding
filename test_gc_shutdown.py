"""Display-boundary cleanup and matching LDA timing classifications."""
from contextlib import ExitStack
import gc
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

import online_experiment as live
from gc_runtime import MainThreadGC
from online_core import Config, CATCHUP, FIT, WAIT_TEST
from timing_diagnostics import TimingDiagnostics, interval_scope, COLUMNS


class GCShutdownTests(unittest.TestCase):
    def setUp(self):
        self.initial = gc.isenabled()
        self.output = Path('smoke_gc_shutdown').resolve()/uuid4().hex
        self.output.mkdir(parents=True)

    def tearDown(self):
        gc.enable() if self.initial else gc.disable()
        root = Path('smoke_gc_shutdown').resolve()
        self.assertEqual(self.output.parent, root)
        shutil.rmtree(self.output)

    def test_defaults_and_formal_configs(self):
        self.assertEqual(Config().gc_policy, 'stimulus_paused')
        for name in ('frequency_config_120hz.json', 'frequency_config_120hz_500ms.json'):
            cfg = Config(**json.loads(Path(name).read_text())).validate()
            self.assertEqual(cfg.gc_policy, 'stimulus_paused')

    def test_presented_boundary_even_without_probes(self):
        t = TimingDiagnostics(False)
        t.presented('training', 10.)
        t.stage = 'draining'  # Schedule changed, blank frame not yet swapped.
        t._on_gc('start', dict(generation=2))
        t._on_gc('stop', dict(generation=2))
        event = t.gc_events[-1]
        self.assertEqual(event['stage_at_start'], 'draining')
        self.assertEqual(event['presented_stage_at_start'], 'training')
        self.assertEqual(event['last_swap_at_start'], 10.)
        t.presented('draining', 11.)
        self.assertEqual(t.presented_stage, 'draining')

    def test_interval_scopes_and_saved_totals(self):
        frames = [dict(frame=i, stage=s, stimulus_id=stimulus, test_id=0) for i,(s,stimulus) in enumerate([
            ('training',1), ('training',1), ('draining',0), ('catchup',0),
            ('test_warmup',2), ('online',2), ('training',3)])]
        expected = ['stimulus','transition','non_stimulus','transition','stimulus','transition']
        self.assertEqual([interval_scope(a,b) for a,b in zip(frames,frames[1:])], expected)
        t = TimingDiagnostics()
        for i in range(len(frames)):
            t.begin(i)
            for column in COLUMNS[1:]:
                t.mark(column, i*.02)
        t.save(self.output, frames, 120)
        report = json.loads((self.output/'timing_diagnostics_summary.json').read_text())
        self.assertEqual(report['long_interval_count'], 6)
        self.assertEqual(report['long_interval_count_by_scope'],
                         dict(stimulus=2, transition=3, non_stimulus=1))

    def test_catchup_hold_restarts_without_resetting_stage_timeout(self):
        cfg = Config()
        schedule = live.Schedule(cfg)
        share = live.OnlineState(cfg)
        share.frozen.value = True
        schedule.stage, schedule.stage_start, schedule.caught_since = CATCHUP, 10., 10.
        # The caller resets the readiness hold after GC, not stage_start.
        schedule.caught_since = None
        share.last_batch.value = 11.
        schedule.advance(11., share)
        self.assertEqual(schedule.caught_since, 11.)
        share.last_batch.value = 11.2
        schedule.advance(11.2, share)
        self.assertEqual(schedule.stage, CATCHUP)
        share.last_batch.value = 11.26
        schedule.advance(11.26, share)
        self.assertEqual(schedule.stage, WAIT_TEST)
        self.assertEqual(schedule.stage_start, 10.)

    def test_outer_guard_preserves_original_error_if_policy_save_fails(self):
        def fail(*args):
            gc.disable()
            raise RuntimeError('original setup failure')
        with patch.object(live, '_run_live', side_effect=fail), \
             patch.object(MainThreadGC, 'save', side_effect=OSError('policy disk failure')):
            with self.assertRaisesRegex(RuntimeError, 'original setup failure'):
                live.run_live(Config(), self.output)
        self.assertEqual(gc.isenabled(), self.initial)

    def test_display_cleanup_failure_isolation(self):
        for fault in (None, 'blank', 'join', 'trace', 'detach', 'report', 'policy'):
            with self.subTest(fault=fault):
                gc.enable()
                cfg = Config(timing_diagnostics=False)
                share = live.OnlineState(cfg)
                observations, processes = [], []
                screen = ['waiting']
                stim = SimpleNamespace(window='window', refresh_rate=120, _space_pressed=False,
                    _draw_waiting_outlines=lambda: None, _draw_centered_text_5x7=lambda *a,**k: None,
                    _phase_intensities_for_frame=lambda f: [1.]*4)
                pending = ['waiting']
                def ready(*args):
                    share.last_batch.value = live.time.perf_counter()
                    return True
                def draw(*args, **kwargs):
                    self.assertFalse(gc.isenabled())
                    pending[0] = 'training'
                    return 0.
                def clear(*args):
                    pending[0] = 'ended' if screen[0]=='training' else 'waiting'
                def swap(*args):
                    if screen[0]=='training':
                        observations.append(('blank_attempt', gc.isenabled()))
                        if fault=='blank': raise RuntimeError('blank injected')
                    screen[0] = pending[0]
                class Process:
                    pid = 1
                    exitcode = 0
                    def __init__(self, **kw):
                        self.name = kw['name']; self.alive = True; self.joined = False
                        processes.append(self)
                    def start(self): pass
                    def is_alive(self): return self.alive
                    def join(self, *args, **kwargs):
                        self.joined = True
                        if fault=='join' and self.alive: raise RuntimeError('join injected')
                        self.alive = False
                    def terminate(self): self.alive = False
                glfw = SimpleNamespace(window_should_close=lambda w: screen[0]=='training',
                    swap_buffers=swap, poll_events=lambda: setattr(stim,'_space_pressed',True),
                    destroy_window=lambda w: None, terminate=lambda: None)
                graphics = SimpleNamespace(SSVEPStimulator=lambda *a,**k: stim,
                                           glClear=clear, GL_COLOR_BUFFER_BIT=1)
                def trace_close(*args):
                    observations.append(('trace', gc.isenabled()))
                    self.assertTrue(all(p.joined and not p.alive for p in processes))
                    if fault=='trace': raise RuntimeError('trace injected')
                write = live.write_json
                def write_json(path, value):
                    if fault=='report' and Path(path).name=='fit_lifecycle.json':
                        raise OSError('report injected')
                    return write(path,value)
                with ExitStack() as stack:
                    for target,value in [('OnlineState',lambda cfg: share),('training_ready',ready),
                                         ('draw_frame',draw),('poll_fitter',lambda *a: None),('write_json',write_json)]:
                        stack.enter_context(patch.object(live,target,value))
                    stack.enter_context(patch.object(live.mp,'Process',Process))
                    stack.enter_context(patch.dict('sys.modules',glfw=glfw,SSVEP_stimulator=graphics))
                    stack.enter_context(patch.object(TimingDiagnostics,'attach',lambda *a: None))
                    stack.enter_context(patch.object(live.RenderTraceContext,'display',lambda *a: None))
                    stack.enter_context(patch.object(live.RenderTraceContext,'close',trace_close))
                    if fault=='detach':
                        stack.enter_context(patch.object(TimingDiagnostics,'detach',side_effect=RuntimeError('detach injected')))
                    if fault=='policy':
                        stack.enter_context(patch.object(MainThreadGC,'save',side_effect=OSError('policy injected')))
                    code=live.run_live(cfg,self.output,simulate=True)
                self.assertEqual(code,0 if fault in (None,'policy') else 1)
                self.assertEqual(observations[0],('blank_attempt',False))
                self.assertTrue(gc.isenabled())
                self.assertTrue(all(p.joined and not p.alive for p in processes))
                if fault!='policy':
                    report=json.loads((self.output/'gc_policy.json').read_text())
                    self.assertTrue(report['restored_enabled'])
                shutdown=json.loads((self.output/'shutdown.json').read_text())
                self.assertEqual(shutdown['blank_swap_completed'],fault!='blank')
                self.assertEqual(shutdown['presented_stage'],'training' if fault=='blank' else 'ended')


if __name__ == '__main__':
    unittest.main()

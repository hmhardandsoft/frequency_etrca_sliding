"""File-backed calibration and process-isolated fitting for time-slot decoders."""
from dataclasses import replace
import json
import multiprocessing as mp
from pathlib import Path
import time
import traceback

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from online_core import TimeModelBank, EnsembleTRCA, ZeroPaddedTDCA


EVENTS = ('snapshot_started', 'snapshot_sealed', 'fit_started', 'fit_finished',
          'archive_finished', 'worker_finished', 'worker_exited', 'model_load_started', 'model_installed')


class FitControl:
    def __init__(self):
        self.input_ready = mp.Event()
        self.archive_ready = mp.Event()
        self.exited = mp.Event()
        self.times = mp.RawArray('d', len(EVENTS))
        self.completed_slots = mp.RawValue('i', 0)

    def mark(self, name):
        self.times[EVENTS.index(name)] = time.perf_counter()

    def report(self):
        return {name: self.times[i] or None for i, name in enumerate(EVENTS)}


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


class TrainingStore:
    def __init__(self, output, cfg, chunk_epochs=64):
        self.root = Path(output)/'fit_input'
        self.root.mkdir(exist_ok=False)
        self.cfg, self.chunk_epochs = cfg, chunk_epochs
        self.current, self.maps, self.entries = {}, [], []

    def append(self, epoch):
        slot = epoch.time_slot
        entry = self.current.get(slot)
        if entry is None or entry[1]['count'] == self.chunk_epochs:
            name = f'slot_{slot}_chunk_{len(self.entries)}.npy'
            array = np.lib.format.open_memmap(self.root/name, mode='w+', dtype=np.float64,
                shape=(self.chunk_epochs, len(self.cfg.eeg_channels),
                       self.cfg.window_size//self.cfg.decimation))
            info = dict(file=name, slot=slot, count=0)
            self.entries.append(info)
            self.maps.append(array)
            entry = self.current[slot] = (array, info)
        array, info = entry
        index = info['count']
        array[index] = epoch.x
        info['count'] += 1
        return replace(epoch, x=array[index])

    def seal(self, bank, task_id):
        if not bank.ready():
            raise RuntimeError('Cannot seal incomplete training groups')
        manifest = dict(schema=1, task_id=task_id, config=self.cfg.to_dict(), chunks=self.entries,
                        labels=bank.labels, counts=bank.counts.tolist(),
                        training_index=bank.training_index)
        bank.samples = bank.labels = None
        self.close()
        atomic_json(self.root/'manifest.json', manifest)

    def close(self):
        self.current.clear()
        for array in self.maps:
            array._mmap.close()
        self.maps.clear()


def load_model(path, cfg, task_id):
    """Load only this run's trusted local artifact, retaining the existing predict()."""
    result = joblib.load(path)
    if (result.get('schema') != 1 or result.get('task_id') != task_id or
            json.dumps(result['config'], sort_keys=True) != json.dumps(cfg.to_dict(), sort_keys=True)):
        raise ValueError('Model task/config mismatch')
    if set(result['models']) != {cfg.method}:
        raise ValueError('Model algorithm mismatch')
    bank = result['models'][cfg.method]
    if (not bank.frozen or len(bank.banks) != cfg.slot_count or
            bank.cfg.to_dict() != cfg.to_dict() or not bank.ready() or
            bank.counts.shape != (cfg.slot_count, cfg.task_m) or
            bank.samples is not None or bank.labels is not None):
        raise ValueError('Invalid frozen time-slot bank')
    for model in bank.banks:
        if cfg.method == 'TDCA':
            if not isinstance(model, ZeroPaddedTDCA):
                raise ValueError('Expected a TDCA model')
            model.validate_state(cfg)
        elif (not isinstance(model, EnsembleTRCA) or
                model.weights.shape != (len(cfg.eeg_channels), cfg.task_m) or
                model.templates.shape != (cfg.task_m, len(cfg.eeg_channels), cfg.window_size//cfg.decimation) or
                not np.isfinite(model.weights).all() or not np.isfinite(model.templates).all()):
            raise ValueError('Invalid eTRCA weights/templates')
    return bank


def fitting_worker(share, cfg, output, control, task_id):
    output = Path(output)
    mappings, bank = [], None
    try:
        while not control.input_ready.wait(.05):
            if not share.is_running.value:
                return
        def check_cancelled():
            if not share.is_running.value:
                raise InterruptedError('Fit cancelled')
        check_cancelled()
        manifest = json.loads((output/'fit_input'/'manifest.json').read_text(encoding='utf-8'))
        if (manifest.get('schema') != 1 or manifest['task_id'] != task_id or
                manifest['config'] != json.loads(json.dumps(cfg.to_dict()))):
            raise ValueError('Training snapshot task/config mismatch')
        bank = TimeModelBank(cfg)
        for info in manifest['chunks']:
            name = info['file']
            if Path(name).name != name:
                raise ValueError('Invalid training chunk path')
            array = np.load(output/'fit_input'/name, mmap_mode='r', allow_pickle=False)
            mappings.append(array)
            bank.samples[info['slot']].extend(array[i] for i in range(info['count']))
        bank.labels = manifest['labels']
        bank.counts = np.asarray(manifest['counts'], dtype=int)
        bank.training_index = manifest['training_index']
        for slot in range(cfg.slot_count):
            if (len(bank.samples[slot]) != len(bank.labels[slot]) or
                    not np.array_equal(np.bincount(bank.labels[slot], minlength=cfg.task_m), bank.counts[slot])):
                raise ValueError('Training snapshot counts mismatch')
        probes = [samples[0].copy() for samples in bank.samples]
        def fitted_slot():
            control.completed_slots.value += 1
        with threadpool_limits(limits=cfg.fit_threads):
            control.mark('fit_started')
            bank.fit(before_slot=check_cancelled, after_slot=fitted_slot)
            control.mark('fit_finished')
            check_cancelled()
            temporary = output/'frozen_model.joblib.tmp'
            joblib.dump(dict(schema=1, task_id=task_id, config=cfg.to_dict(),
                             models={cfg.method: bank}), temporary)
            restored = load_model(temporary, cfg, task_id)
            for slot, x in enumerate(probes):
                label, scores = bank.predict(slot, x)
                actual, values = restored.predict(slot, x)
                np.testing.assert_allclose(values, scores, rtol=1e-10, atol=1e-10)
                if actual != label:
                    raise RuntimeError('Saved model prediction mismatch')
            check_cancelled()
            temporary.replace(output/'frozen_model.joblib')
            control.mark('archive_finished')
        control.mark('worker_finished')
        control.archive_ready.set()
    except BaseException as exc:
        atomic_json(output/'fitter_error.json', dict(error=str(exc), traceback=traceback.format_exc()))
        share.failed.value = True
        raise
    finally:
        if bank is not None:
            bank.samples = bank.labels = None
        for mapping in mappings:
            mapping._mmap.close()


def poll_fitter(process, control):
    if control.exited.is_set() or process.is_alive():
        return
    process.join(timeout=0)
    if process.exitcode != 0 or not control.archive_ready.is_set():
        raise RuntimeError('Fitting worker exited without a verified model')
    control.mark('worker_exited')
    control.exited.set()


def clear_fit_temporaries(output):
    """Parent only, after decoder and fitter exit; delete only known run-local files."""
    output = Path(output).resolve()
    root = output/'fit_input'
    if root.is_symlink():
        raise RuntimeError('Refusing linked training directory')
    if root.exists():
        paths = list(root.iterdir())
        for path in paths:
            if path.is_symlink() or not (path.name.startswith('slot_') and path.suffix == '.npy'
                                        or path.name in ('manifest.json', 'manifest.json.tmp')):
                raise RuntimeError(f'Unexpected training artifact: {path.name}')
        for path in paths:
            path.unlink()
        root.rmdir()
    for name in ('frozen_model.joblib.tmp', 'fitter_error.json.tmp'):
        path = output/name
        if path.is_symlink():
            raise RuntimeError(f'Refusing linked temporary file: {name}')
        path.unlink(missing_ok=True)

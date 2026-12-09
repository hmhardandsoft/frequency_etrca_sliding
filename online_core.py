"""Causal sliding-window eTRCA/TDCA; features are channel x time.

Sample intervals are stop-exclusive. Display metadata is a batched host
snapshot, not a measured physical light onset.
"""
from dataclasses import dataclass, asdict
from collections import deque
from math import gcd
from functools import reduce
import numpy as np
from scipy.signal import butter, iirnotch, tf2sos, sosfilt
from scipy.linalg import eigh
from tdca import ZeroPaddedTDCA

METHODS = ("eTRCA", "TDCA")
WAIT, TRAIN, DRAIN, FIT, CATCHUP, ONLINE, END = range(7)
WAIT_TEST, WARMUP = 7, 8
STAGES = ("waiting", "training", "draining", "fitting", "catchup", "online", "ended",
          "waiting_test", "test_warmup")
FLICKER_STAGES = (TRAIN, WARMUP, ONLINE)
LABEL, TRAIN_VALID, STAGE, SEGMENT, VALID, INTENSITY = range(6)


def metadata_columns(task_m):
    return ["label", "train_valid", "stage", "segment", "valid",
            *[f"intensity_{i+1}" for i in range(task_m)], "stimulus_id", "stimulus_frame", "test_id"]


@dataclass
class Config:
    task_m: int = 4
    method: str = "eTRCA"
    fs: int = 2000
    window_ms: float = 100.
    step_ms: float = 25.
    decimation: int = 2
    eeg_channels: tuple = (0, 2, 3, 4, 5, 6)
    enable_rereference: bool = False
    reference_channels: tuple = (1, 7)
    enable_notch: bool = True
    notch_hz: float = 50.
    notch_q: float = 30.
    filter_order: int = 4
    bandpass: tuple = (5., 95.)
    training_blocks: int = 10
    train_trial_seconds: float = 5.
    skip_seconds: float = 1.
    min_samples: int = 20
    test_trials_per_target: int = 8
    online_cue_seconds: tuple = (3., 5.)
    test_warmup_seconds: float = .5
    feedback: bool = True
    timing_diagnostics: bool = True
    gc_policy: str = 'stimulus_paused'
    refresh_rate: int = 120
    target_frequencies: tuple = (9., 10., 11., 12.)
    initial_phases: tuple = (0., 0., 0., 0.)
    ring_seconds: float = 120.
    catchup_max_seconds: float = .02
    catchup_hold_seconds: float = .25
    max_prediction_lag_seconds: float = .1
    fit_timeout_seconds: float = 90.
    fit_threads: int = 1
    fit_shutdown_seconds: float = 5.
    no_data_timeout_seconds: float = 3.
    mapping_max_gap_seconds: float = .05
    seed: int = 20261104
    test_seed: int | None = None
    tdca_delays: int = 5
    tdca_harmonics: int = 3
    tdca_n_components: int = 8
    tdca_regularization: float = 1e-6

    @property
    def window_size(self):
        return round(self.window_ms*self.fs/1000)

    @property
    def step_samples(self):
        return round(self.step_ms*self.fs/1000)

    @property
    def step_frames(self):
        return round(self.step_ms*self.refresh_rate/1000)

    @property
    def cycle_frames(self):
        return self.refresh_rate // reduce(gcd, (self.refresh_rate, *map(int, self.target_frequencies)))

    @property
    def slot_count(self):
        return self.cycle_frames // self.step_frames

    @property
    def frequency(self):
        return float(self.target_frequencies[0])

    @property
    def online_mode(self):
        return "cued"

    @property
    def online_cue_count(self):
        return 4*self.test_trials_per_target

    @property
    def online_stop_mode(self):
        return "segments"

    def validate(self):
        if self.gc_policy not in ('default', 'precollect', 'stimulus_paused'):
            raise ValueError('gc_policy must be default, precollect or stimulus_paused')
        for key in ("task_m", "fs", "decimation", "filter_order", "training_blocks",
                    "min_samples", "test_trials_per_target", "refresh_rate", "seed", "fit_threads"):
            if isinstance(getattr(self, key), bool) or not isinstance(getattr(self, key), int):
                raise ValueError(f"{key} must be an integer")
        if self.test_seed is not None and (isinstance(self.test_seed, bool) or not isinstance(self.test_seed, int)):
            raise ValueError("test_seed must be an integer or null")
        if self.task_m != 4 or self.method not in METHODS or self.fs != 2000:
            raise ValueError("Require four classes, eTRCA or TDCA, and FS=2000")
        if self.refresh_rate <= 0 or self.decimation not in (1, 2):
            raise ValueError("Invalid refresh rate or decimation")
        if (len(self.target_frequencies) != 4 or len(set(self.target_frequencies)) != 4 or
                any(not float(f).is_integer() or not 0 < f < self.refresh_rate/2 for f in self.target_frequencies) or
                len(self.initial_phases) != 4 or any(p != 0 for p in self.initial_phases)):
            raise ValueError("Use four distinct integer frequencies below refresh/2 and zero phases")
        for name in ("window_ms", "step_ms"):
            value = getattr(self, name)
            points = value*self.fs/1000
            if not np.isfinite(value) or value <= 0 or abs(points-round(points)) > 1e-8:
                raise ValueError(f"{name} must be positive and map to whole samples")
            if round(points) % self.decimation:
                raise ValueError(f"{name} must align with decimation")
        frames = self.step_ms*self.refresh_rate/1000
        if abs(frames-round(frames)) > 1e-8 or self.step_frames < 1 or self.cycle_frames % self.step_frames:
            raise ValueError("step_ms must map to whole display frames and divide the stimulus cycle")
        if self.window_size//self.decimation < 4:
            raise ValueError("Window must contain at least four processed samples")
        if self.training_blocks < 1 or self.min_samples < 2 or self.test_trials_per_target < 1 or self.fit_threads < 1:
            raise ValueError("Invalid trial/sample counts")
        if self.train_trial_seconds != 5.:
            raise ValueError("Training trials are fixed at 5 seconds")
        if not np.isfinite(self.skip_seconds) or self.skip_seconds < 0 or self.skip_seconds+self.window_ms/1000 >= 5:
            raise ValueError("Training skip plus window must be shorter than 5 seconds")
        if tuple(self.online_cue_seconds) != (3., 5.):
            raise ValueError("Testing trial duration range is fixed at 3-5 seconds")
        for key in ("enable_rereference", "enable_notch", "feedback", "timing_diagnostics"):
            if not isinstance(getattr(self, key), bool):
                raise ValueError(f"{key} must be boolean")
        for name, channels in (("EEG", self.eeg_channels), ("reference", self.reference_channels)):
            if (name == "EEG" or self.enable_rereference) and not channels:
                raise ValueError(f"Empty {name} channels")
            if len(set(channels)) != len(channels) or any(not isinstance(c, int) or c not in range(8) for c in channels):
                raise ValueError(f"Invalid {name} channels (zero based EEG 0..7)")
        if (self.filter_order < 1 or len(self.bandpass) != 2 or
                not 0 < self.bandpass[0] < self.bandpass[1] < self.fs/(2*self.decimation)):
            raise ValueError("Invalid single bandpass / decimated Nyquist")
        if not 0 < self.notch_hz < self.fs/2 or not np.isfinite(self.notch_q) or self.notch_q <= 0:
            raise ValueError("Invalid notch")
        for name in ("ring_seconds", "catchup_max_seconds", "catchup_hold_seconds", "max_prediction_lag_seconds",
                     "fit_timeout_seconds", "fit_shutdown_seconds", "no_data_timeout_seconds", "mapping_max_gap_seconds"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not np.isfinite(self.test_warmup_seconds) or self.test_warmup_seconds < 0:
            raise ValueError("Invalid test warmup")
        if int(self.ring_seconds*self.fs) < 1:
            raise ValueError("Ring must hold at least one sample")
        if self.method == 'TDCA':
            for name in ('tdca_delays', 'tdca_harmonics', 'tdca_n_components'):
                value = getattr(self, name)
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ValueError(f'{name} must be an integer')
            points = self.window_size//self.decimation
            if not 0 <= self.tdca_delays < points:
                raise ValueError('tdca_delays must be shorter than the processed window')
            if not 1 <= self.tdca_n_components <= len(self.eeg_channels)*(self.tdca_delays+1):
                raise ValueError('tdca_n_components exceeds augmented channel count')
            if (self.tdca_harmonics < 1 or 2*self.tdca_harmonics >= points or
                    max(self.target_frequencies)*self.tdca_harmonics >= self.fs/(2*self.decimation)):
                raise ValueError('TDCA harmonics require 2*harmonics < points and frequencies below Nyquist')
            if not np.isfinite(self.tdca_regularization) or self.tdca_regularization <= 0:
                raise ValueError('tdca_regularization must be finite and positive')
        return self

    def to_dict(self):
        return asdict(self)


class FrequencyPattern:
    def __init__(self, cfg):
        self.refresh = cfg.refresh_rate
        self.frequencies = tuple(map(int, cfg.target_frequencies))

    def intensities(self, frame):
        if frame < 0:
            return [0.]*4
        return [float(2*((frame*f) % self.refresh) < self.refresh) for f in self.frequencies]


class CausalPreprocessor:
    """One continuous bandpass, optional notch/reference, fixed global decimation."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.notch = tf2sos(*iirnotch(cfg.notch_hz, cfg.notch_q, fs=cfg.fs))
        self.sos = butter(cfg.filter_order, cfg.bandpass, btype="bandpass", fs=cfg.fs, output="sos")
        self.notch_zi = np.zeros((len(self.notch), 2, len(cfg.eeg_channels)))
        self.zi = np.zeros((len(self.sos), 2, len(cfg.eeg_channels)))
        self.position = 0

    def process(self, raw):
        cfg = self.cfg
        raw = np.asarray(raw, dtype=float)
        if raw.ndim != 2 or raw.shape[1] < 8 or not np.isfinite(raw).all():
            raise ValueError("Invalid/nonfinite EEG")
        x = raw[:, cfg.eeg_channels].copy()
        if cfg.enable_rereference:
            x -= raw[:, cfg.reference_channels].mean(axis=1, keepdims=True)
        if cfg.enable_notch:
            x, self.notch_zi = sosfilt(self.notch, x, axis=0, zi=self.notch_zi)
        x, self.zi = sosfilt(self.sos, x, axis=0, zi=self.zi)
        indices = np.arange(self.position, self.position+len(raw))
        keep = indices % cfg.decimation == 0
        self.position += len(raw)
        return indices[keep], x[keep].T


@dataclass
class Epoch:
    start: int
    stop: int
    x: np.ndarray
    label: int
    segment: int
    training: bool
    online: bool
    test_id: int
    stimulus_id: int
    time_slot: int
    start_frame: int


class EpochStream:
    """Regular display-frame grid, independent of rising edges and test cues.

The first raw row observing a frame anchors its sample position. For grid
frames omitted by a batched snapshot, extrapolate backwards by nominal frame
duration, bounded by mapping_max_gap_seconds. Align starts to decimation.
Missing/stalled/backwards display progress invalidates affected windows.
"""
    def __init__(self, cfg):
        self.cfg = cfg
        self.filters = CausalPreprocessor(cfg)
        self.raw_base = self.total = 0
        self.meta = np.empty((0, len(metadata_columns(4))))
        self.ds_indices = np.empty(0, dtype=np.int64)
        self.data = np.empty((len(cfg.eeg_channels), 0))
        self.pending = deque()
        self.previous_stimulus = 0
        self.previous_frame = -1
        self.previous_change_sample = 0
        self.next_frame = 0
        self.last_start = -1
        self.mapping = dict(grid_events=0, interpolated_events=0, gap_resets=0,
                            rejected_windows=0, training_windows=0, online_windows=0)

    def feed(self, raw, metadata):
        cfg = self.cfg
        metadata = np.asarray(metadata, dtype=float).copy()
        if metadata.shape != (len(raw), len(metadata_columns(4))) or not np.isfinite(metadata).all():
            raise ValueError("Invalid metadata")
        if not len(raw):
            return []
        indices, data = self.filters.process(raw)
        stimulus_col = INTENSITY+4
        max_gap = cfg.mapping_max_gap_seconds
        for offset, row in enumerate(metadata):
            i = self.total+offset
            stimulus = int(row[stimulus_col]) if row[STAGE] in FLICKER_STAGES else 0
            frame = int(row[stimulus_col+1]) if stimulus else -1
            if stimulus != self.previous_stimulus:
                self.previous_frame = -1
                self.previous_change_sample = i
                self.next_frame = max(0, ((frame+cfg.step_frames-1)//cfg.step_frames)*cfg.step_frames)
            if stimulus:
                gap = (self.previous_frame >= 0 and
                       (frame < self.previous_frame or
                        (frame-self.previous_frame)/cfg.refresh_rate > max_gap or
                        (i-self.previous_change_sample)/cfg.fs > max_gap))
                if gap:
                    row[VALID] = 0
                    self.next_frame = ((frame//cfg.step_frames)+1)*cfg.step_frames
                    self.mapping['gap_resets'] += 1
                if frame != self.previous_frame:
                    if not gap:
                        while self.next_frame <= frame:
                            anchor = i-round((frame-self.next_frame)*cfg.fs/cfg.refresh_rate)
                            start = round(anchor/cfg.decimation)*cfg.decimation
                            if start >= 0 and start > self.last_start:
                                self.pending.append((start, self.next_frame, stimulus))
                                self.last_start = start
                                self.mapping['grid_events'] += 1
                                self.mapping['interpolated_events'] += int(frame != self.next_frame)
                            self.next_frame += cfg.step_frames
                    self.previous_change_sample = i
            self.previous_frame, self.previous_stimulus = frame, stimulus
        self.meta = np.concatenate((self.meta, metadata))
        self.ds_indices = np.concatenate((self.ds_indices, indices))
        self.data = np.concatenate((self.data, data), axis=1)
        self.total += len(raw)
        result = []
        while self.pending and self.pending[0][0]+cfg.window_size <= self.total:
            start, frame, stimulus = self.pending.popleft()
            stop = start+cfg.window_size
            if start < self.raw_base:
                self.mapping['rejected_windows'] += 1
                continue
            rows = self.meta[start-self.raw_base:stop-self.raw_base]
            first, last = rows[0], rows[-1]
            valid = (len(rows) == cfg.window_size and np.all(rows[:, VALID] == 1)
                     and np.all(rows[:, stimulus_col] == stimulus))
            training = bool(valid and np.all(rows[:, STAGE] == TRAIN)
                            and np.all(rows[:, TRAIN_VALID] == 1)
                            and np.all(rows[:, SEGMENT] == first[SEGMENT])
                            and np.all(rows[:, LABEL] == first[LABEL]) and 1 <= first[LABEL] <= 4)
            online = bool(valid and last[STAGE] == ONLINE and
                          np.all(np.isin(rows[:, STAGE], (WARMUP, ONLINE))) and
                          last[stimulus_col+2] > 0 and
                          np.all(rows[:, stimulus_col+2] == last[stimulus_col+2]))
            if not (training or online):
                self.mapping['rejected_windows'] += 1
                continue
            a, b = np.searchsorted(self.ds_indices, (start, stop))
            x = self.data[:, a:b].copy()
            if x.shape != (len(cfg.eeg_channels), cfg.window_size//cfg.decimation):
                raise RuntimeError("Lost window/decimation alignment")
            result.append(Epoch(start, stop, x, int(first[LABEL])-1, int(first[SEGMENT]),
                                training, online, int(last[stimulus_col+2]), stimulus,
                                (frame % cfg.cycle_frames)//cfg.step_frames, frame))
            self.mapping['training_windows' if training else 'online_windows'] += 1
        retain = max(0, self.total-cfg.window_size-int(np.ceil(max_gap*cfg.fs))-cfg.decimation)
        self.meta = self.meta[retain-self.raw_base:]
        self.raw_base = retain
        cut = np.searchsorted(self.ds_indices, retain)
        self.ds_indices, self.data = self.ds_indices[cut:], self.data[:, cut:]
        return result


def correlation(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    a, b = a-a.mean(), b-b.mean()
    denominator = np.linalg.norm(a)*np.linalg.norm(b)
    if denominator < 1e-12:
        raise ValueError("Degenerate eTRCA projection")
    return float(np.dot(a, b)/denominator)


class EnsembleTRCA:
    def fit(self, groups):
        self.templates = np.stack([x.mean(axis=0) for x in groups])
        weights = []
        for x in groups:
            dc = x-x.mean(axis=2, keepdims=True)
            summed = dc.sum(axis=0)
            q = np.einsum('nct,ndt->cd', dc, dc)
            s = summed@summed.T-q
            ridge = max(float(np.trace(q))/len(q)*1e-8, 1e-12)
            _, vectors = eigh(s, q+np.eye(len(q))*ridge)
            w = vectors[:, -1]
            weights.append(w/np.linalg.norm(w))
        self.weights = np.stack(weights, axis=1)
        for template in self.templates:
            projected = self.weights.T@template
            correlation(projected, projected)
        return self

    def scores(self, x):
        projected = self.weights.T@x
        return np.array([correlation(projected, self.weights.T@t) for t in self.templates])


class TimeModelBank:
    def __init__(self, cfg):
        self.cfg = cfg
        self.samples = [[] for _ in range(cfg.slot_count)]
        self.labels = [[] for _ in range(cfg.slot_count)]
        self.counts = np.zeros((cfg.slot_count, 4), dtype=int)
        self.banks = []
        self.frozen = False
        self.training_index = []

    def collect(self, epoch):
        if self.frozen or not epoch.training or not 0 <= epoch.label < 4:
            raise ValueError("Invalid training epoch or frozen model")
        if not 0 <= epoch.time_slot < self.cfg.slot_count:
            raise ValueError("Invalid time slot")
        k = epoch.time_slot
        self.samples[k].append(epoch.x)
        self.labels[k].append(epoch.label)
        self.counts[k, epoch.label] += 1
        self.training_index.append((k, epoch.start_frame, epoch.label, epoch.segment,
                                    epoch.start, epoch.stop, epoch.stimulus_id))

    def ready(self):
        return bool(np.all(self.counts >= self.cfg.min_samples))

    def fit(self, before_slot=None, after_slot=None):
        if self.frozen or not self.ready():
            raise RuntimeError(f"Fit requires complete unfrozen groups: {self.counts.tolist()}")
        for k in range(self.cfg.slot_count):
            if before_slot is not None:
                before_slot()
            x, y = np.stack(self.samples[k]), np.asarray(self.labels[k])
            if self.cfg.method == 'TDCA':
                model = ZeroPaddedTDCA(
                    self.cfg.window_size//self.cfg.decimation, self.cfg.fs/self.cfg.decimation,
                    self.cfg.target_frequencies, delays=self.cfg.tdca_delays,
                    harmonics=self.cfg.tdca_harmonics, n_components=self.cfg.tdca_n_components,
                    regularization=self.cfg.tdca_regularization)
            elif self.cfg.method == 'eTRCA':
                model = EnsembleTRCA()
            else:
                raise ValueError(f'Unsupported method: {self.cfg.method}')
            self.banks.append(model.fit([x[y == c] for c in range(4)]))
            if after_slot is not None:
                after_slot()
        self.frozen = True
        self.samples = self.labels = None
        return self

    def predict(self, time_slot, x):
        if not self.frozen:
            raise RuntimeError("Prediction before freezing")
        if (not 0 <= time_slot < self.cfg.slot_count or
                x.shape != (len(self.cfg.eeg_channels), self.cfg.window_size//self.cfg.decimation) or
                not np.isfinite(x).all()):
            raise ValueError("Invalid prediction window")
        scores = self.banks[time_slot].scores(x)
        if not np.isfinite(scores).all():
            raise ValueError(f"Nonfinite {self.cfg.method} scores")
        return int(np.argmax(scores)), scores


def _full_time_accuracy(cues, predictions, start, stop, cued=True):
    """Integrate piecewise held outputs at actual publication times, not window times."""
    if stop <= start:
        return dict(duration_seconds=0., correct_seconds=None, time_accuracy=None)
    if not cued:
        return dict(duration_seconds=stop-start, correct_seconds=None, time_accuracy=None)
    changes = [(float(t), 0, int(label)) for t, label in cues]
    changes += [(float(t), 1, int(label)) for t, label in predictions]
    target = prediction = 0
    last, correct = start, 0.
    for t, kind, label in sorted(changes):
        if t > stop:
            break
        if t > start:
            if target > 0 and prediction == target:
                correct += t-last
            last = t
        if kind == 0:
            target = label
        else:
            prediction = label
    if target > 0 and prediction == target:
        correct += stop-last
    return dict(duration_seconds=stop-start, correct_seconds=correct,
                time_accuracy=correct/(stop-start))


def time_accuracy(cues, predictions, start, stop, cued=True):
    """Full accuracy plus a post-hoc mask of actual cue switches + 1 s.

    First cue assignment and repeated labels do not start exclusion intervals.
    Only switches within this scored test start masks; overlapping masks merge.
    Prediction publications inside a mask still update the held output.
    """
    cues, predictions = list(cues), list(predictions)
    result = _full_time_accuracy(cues, predictions, start, stop, cued)
    metric = dict(exclusion_seconds=1.0, switch_count=0,
                  excluded_seconds=0., excluded_correct_seconds=None,
                  duration_seconds=max(0., stop-start), correct_seconds=None,
                  time_accuracy=None)
    result['switch_excluded_1s'] = metric
    if not cued or stop <= start:
        return result
    changes = [(float(t), 0, int(label)) for t, label in cues]
    changes += [(float(t), 1, int(label)) for t, label in predictions]
    # Sentinel closes the final interval without assigning a new cue/prediction.
    changes.append((stop, 2, 0))
    target = prediction = switches = 0
    last = excluded_until = start
    retained = correct = 0.
    for t, kind, label in sorted(changes):
        if t > stop:
            break
        if t > start:
            dt = max(0., t-max(last, excluded_until))
            retained += dt
            if target > 0 and prediction == target:
                correct += dt
            last = t
        if kind == 0:
            if start <= t < stop and target > 0 and label > 0 and label != target:
                excluded_until = max(excluded_until, t+1.0)
                switches += 1
            target = label
        elif kind == 1:
            prediction = label
    metric.update(switch_count=switches,
                  excluded_seconds=max(0., result['duration_seconds']-retained),
                  excluded_correct_seconds=max(0., result['correct_seconds']-correct),
                  duration_seconds=retained, correct_seconds=correct,
                  time_accuracy=correct/retained if retained > 0 else None)
    return result

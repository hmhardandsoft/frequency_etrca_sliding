"""Multi-frequency, zero-padded TDCA for channel x time EEG windows.

Based on the TDCA/DSP construction in MetaBCI (Swolf, MIT) and the
ZeroPaddedTDCA adaptation in ../paired_decoder_1.py. Training and prediction
both use only the supplied window. There is no additional filtering here.
https://github.com/TBC-TJU/MetaBCI/blob/master/metabci/brainda/algorithms/decomposition/tdca.py
"""
import numpy as np
from scipy.linalg import eigh, orth


class ZeroPaddedTDCA:
    def __init__(self, points, sample_rate, frequencies, delays=5, harmonics=3,
                 n_components=8, regularization=1e-6):
        if not isinstance(points, int) or points < 2:
            raise ValueError('TDCA points must be an integer >= 2')
        for name, value in (('delays', delays), ('harmonics', harmonics),
                            ('n_components', n_components)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f'TDCA {name} must be an integer')
        if not 0 <= delays < points:
            raise ValueError('TDCA delays must be shorter than the processed window')
        if harmonics < 1 or 2*harmonics >= points or n_components < 1:
            raise ValueError('TDCA requires positive components and 0 < 2*harmonics < points')
        if not np.isfinite(sample_rate) or sample_rate <= 0:
            raise ValueError('Invalid TDCA sample rate')
        frequencies = tuple(frequencies)
        if (len(frequencies) < 2 or len(set(frequencies)) != len(frequencies) or
                any(not np.isfinite(f) or not 0 < f*harmonics < sample_rate/2 for f in frequencies)):
            raise ValueError('TDCA frequencies must be distinct and harmonics below Nyquist')
        if not np.isfinite(regularization) or regularization <= 0:
            raise ValueError('TDCA regularization must be finite and positive')
        self.points, self.sample_rate, self.frequencies = points, sample_rate, frequencies
        self.delays, self.harmonics = delays, harmonics
        self.n_components, self.regularization = n_components, regularization
        time = np.arange(points)/sample_rate
        self.bases = []
        for frequency in frequencies:
            phase = 2*np.pi*frequency*time
            refs = np.stack([wave(k*phase) for k in range(1, harmonics+1)
                             for wave in (np.sin, np.cos)], axis=1)
            self.bases.append(orth(refs))

    def delayed(self, x):
        """Shift left within the window, padding each delayed copy on the right."""
        x = np.asarray(x, dtype=float)
        if x.ndim not in (2, 3) or x.shape[-1] != self.points or not np.isfinite(x).all():
            raise ValueError('Invalid TDCA input window')
        dc = x-x.mean(axis=-1, keepdims=True)
        pads = [(0, 0)]*dc.ndim
        pads[-1] = (0, self.delays)
        padded = np.pad(dc, pads)
        return np.concatenate([padded[..., lag:lag+self.points]
                               for lag in range(self.delays+1)], axis=-2)

    def augment(self, delayed, candidate):
        # Factoring P=Q Q.T avoids storing/multiplying a dense N x N projector.
        basis = self.bases[candidate]
        x = np.concatenate((delayed, (delayed@basis)@basis.T), axis=-1)
        return x-x.mean(axis=-1, keepdims=True)

    def fit(self, groups):
        """groups[c] contains trials x channels x time for frequencies[c]."""
        groups = [np.asarray(group, dtype=float) for group in groups]
        if (len(groups) != len(self.frequencies) or
                any(x.ndim != 3 or len(x) < 2 for x in groups) or
                any(x.shape[1:] != groups[0].shape[1:] for x in groups)):
            raise ValueError('TDCA requires matching groups with >= 2 trials per class')
        channels = groups[0].shape[1]
        size = channels*(self.delays+1)
        if not 1 <= self.n_components <= size:
            raise ValueError('TDCA components exceed the augmented channel count')
        within = np.zeros((size, size))
        centers, counts = [], np.array([len(x) for x in groups])
        for candidate, group in enumerate(groups):
            x = self.augment(self.delayed(group), candidate)
            center = x.mean(axis=0)
            residual = x-center
            within += np.einsum('nct,ndt->cd', residual, residual)
            centers.append(center)
        centers = np.stack(centers)
        self.mean = np.average(centers, axis=0, weights=counts)
        delta = centers-self.mean
        between = np.einsum('n,nct,ndt->cd', counts, delta, delta)
        scale = float(np.trace(within))/size
        if not np.isfinite(scale) or scale <= np.finfo(float).tiny:
            raise ValueError('Degenerate TDCA within-class scatter')
        within.flat[::size+1] += self.regularization*scale
        _, vectors = eigh(between, within,
                          subset_by_index=[size-self.n_components, size-1])
        self.weights = vectors[:, ::-1].T
        templates = (self.weights@delta).reshape(len(groups), -1)
        templates -= templates.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(templates, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms <= np.finfo(float).tiny):
            raise ValueError('Degenerate TDCA class template')
        self.templates = templates/norms
        return self

    def scores(self, x):
        delayed = self.delayed(x)
        if delayed.ndim != 2 or delayed.shape[0] != self.weights.shape[1]:
            raise ValueError('Invalid TDCA prediction shape')
        scores = []
        for candidate, template in enumerate(self.templates):
            feature = (self.weights@(self.augment(delayed, candidate)-self.mean)).ravel()
            feature -= feature.mean()
            norm = np.linalg.norm(feature)
            if not np.isfinite(norm) or norm <= np.finfo(float).tiny:
                raise ValueError('Degenerate TDCA projection')
            scores.append(float(template@feature/norm))
        return np.asarray(scores)

    def validate_state(self, cfg):
        """Validate the algorithm-specific part of a trusted saved model."""
        points = cfg.window_size//cfg.decimation
        size = len(cfg.eeg_channels)*(cfg.tdca_delays+1)
        if (self.points != points or self.sample_rate != cfg.fs/cfg.decimation or
                self.frequencies != tuple(cfg.target_frequencies) or
                self.delays != cfg.tdca_delays or self.harmonics != cfg.tdca_harmonics or
                self.n_components != cfg.tdca_n_components or
                self.regularization != cfg.tdca_regularization or
                self.weights.shape != (cfg.tdca_n_components, size) or
                self.mean.shape != (size, 2*points) or
                self.templates.shape != (cfg.task_m, cfg.tdca_n_components*2*points) or
                len(self.bases) != cfg.task_m or
                any(q.ndim != 2 or q.shape[0] != points or not 1 <= q.shape[1] <= 2*self.harmonics
                    for q in self.bases) or
                any(not np.isfinite(a).all() for a in
                    [self.weights, self.mean, self.templates, *self.bases])):
            raise ValueError('Invalid TDCA weights/templates/references')

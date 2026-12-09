"""Replay a trusted local sliding-eTRCA/TDCA run and audit its saved artifacts.

Joblib model files execute Python on load; use only this experiment's outputs.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import joblib
import numpy as np
from scipy.signal import sosfilt
from online_core import Config, EpochStream, TimeModelBank, CausalPreprocessor, ONLINE, LABEL


def tdca_reference_augmentation(cfg, x, candidate):
    """Independent, dense-projector formulation for offline audits only."""
    x = np.asarray(x)
    dc = x-x.mean(axis=-1, keepdims=True)
    n, channels = dc.shape[-1], dc.shape[-2]
    delayed = np.zeros((*dc.shape[:-2], channels*(cfg.tdca_delays+1), n))
    for lag in range(cfg.tdca_delays+1):
        delayed[..., lag*channels:(lag+1)*channels, :n-lag] = dc[..., lag:]
    phase = 2*np.pi*cfg.target_frequencies[candidate]*np.arange(n)/(cfg.fs/cfg.decimation)
    refs = np.array([wave(h*phase) for h in range(1, cfg.tdca_harmonics+1)
                     for wave in (np.sin, np.cos)]).T
    u, s, _ = np.linalg.svd(refs, full_matrices=False)
    q = u[:, s > np.finfo(float).eps*max(refs.shape)*s[0]]
    augmented = np.concatenate((delayed, delayed@(q@q.T)), axis=-1)
    return augmented-augmented.mean(axis=-1, keepdims=True)


def tdca_reference_statistics(cfg, groups):
    groups = [tdca_reference_augmentation(cfg, x, c) for c, x in enumerate(groups)]
    counts = np.array([len(x) for x in groups])
    centers = np.stack([x.mean(axis=0) for x in groups])
    mean = np.average(centers, axis=0, weights=counts)
    within = sum((trial-center)@(trial-center).T
                 for group, center in zip(groups, centers) for trial in group)
    between = sum(count*(center-mean)@(center-mean).T for count, center in zip(counts, centers))
    within += np.eye(len(within))*cfg.tdca_regularization*np.trace(within)/len(within)
    return centers, mean, within, between


def tdca_reference_scores(cfg, model, x):
    return np.array([np.corrcoef(
        (model.weights@(tdca_reference_augmentation(cfg, x, c)-model.mean)).ravel(),
        template)[0, 1] for c, template in enumerate(model.templates)])


def validate(run):
    run = Path(run)
    read = lambda name: json.loads((run/name).read_text(encoding='utf-8'))
    cfg = Config(**read('config.json')).validate()
    summary, training, predictions = read('summary.json'), read('training.json'), read('predictions.json')
    errors = []
    def check(condition, message):
        if not condition:
            errors.append(message)
    check(summary['completed'] and not summary['error'], 'Experiment not completed')
    check(summary['test_method_order'] == [cfg.method] and len(summary['tests']) == 1,
          f'Expected one {cfg.method} test')
    check(summary['training_blocks_used'] == cfg.training_blocks, 'Training block count mismatch')
    check(summary['train_space_accepted_at'] is not None, 'Missing training start input')
    events = read('events.json')
    train_events = [e for e in events if e['stage'] == 'training']
    test_events = [e for e in events if e['stage'] == 'online']
    check(Counter(e['cue'] for e in train_events) == {c: cfg.training_blocks for c in range(1,5)}, 'Unbalanced training')
    check(all(e['duration_requested'] == 5 for e in train_events), 'Training duration is not 5 seconds')
    check(Counter(e['cue'] for e in test_events) == {c: cfg.test_trials_per_target for c in range(1,5)}, 'Unbalanced testing')
    check(all(a['cue'] != b['cue'] for a,b in zip(test_events,test_events[1:])), 'Adjacent repeated test targets')
    test = summary['tests'][0]
    check(test['completed_per_target'] == [cfg.test_trials_per_target]*4, 'Incomplete test trials')
    check(test['cue_count_completed'] == cfg.online_cue_count and test['stop_reason'] == 'completed_cue_count', 'Wrong stop condition')
    check(test['space_accepted_at'] is not None, 'Missing test SPACE')
    check(all(3 <= e['duration_requested'] <= 5 for e in test_events), 'Invalid test durations')
    check([(e['cue'],e['duration_requested']) for e in test_events] ==
          [(t['target'],t['seconds']) for t in test['planned_trials']], 'Plan/presentation mismatch')
    # Cue timers start on software swap returns. Permit frame quantization, but never truncation.
    for group, end in ((train_events, next(e['time'] for e in events if e['stage']=='draining')),
                       (test_events, test['online_end'])):
        stops = [e['time'] for e in group[1:]]+[end]
        check(all(stop-e['time'] >= e['duration_requested']-1e-8 for e,stop in zip(group,stops)), 'Truncated trial')
    with (run/'decoder_batches.csv').open(encoding='utf-8-sig', newline='') as f:
        batches = list(csv.DictReader(f))
    model = joblib.load(run/'frozen_model.joblib')['models'][cfg.method]
    check(model.frozen and json.dumps(model.cfg.to_dict(),sort_keys=True) ==
          json.dumps(cfg.to_dict(),sort_keys=True), 'Frozen model/config mismatch')
    check(len(model.banks) == cfg.slot_count, 'Wrong model count')
    saved = {(p['stimulus_id'],p['start_frame'],p['start'],p['stop']):p for p in predictions}
    check(len(saved) == len(predictions), 'Duplicate prediction windows')
    seen, replayed, score_checks = set(), [], 0
    with np.load(run/'recording.npz') as recording:
        raw, meta = recording['eeg'], recording['metadata']
        stream, hidden_stream, bank = EpochStream(cfg), EpochStream(cfg), TimeModelBank(cfg)
        filt = CausalPreprocessor(cfg)
        x = raw[:,cfg.eeg_channels].copy()
        if cfg.enable_rereference:
            x -= raw[:,cfg.reference_channels].mean(axis=1,keepdims=True)
        if cfg.enable_notch:
            x = sosfilt(filt.notch,x,axis=0)
        full_filtered = sosfilt(filt.sos,x,axis=0)[::cfg.decimation].T
        first_slots = set()
        for batch in batches:
            start, stop = int(batch['start']), int(batch['stop'])
            hidden = meta[start:stop].copy()
            hidden[np.isin(hidden[:,2], (ONLINE,8)),LABEL] = 0
            epochs = stream.feed(raw[start:stop],meta[start:stop])
            hidden_epochs = hidden_stream.feed(raw[start:stop],hidden)
            check([(e.start,e.stop,e.time_slot,e.online) for e in epochs] ==
                  [(e.start,e.stop,e.time_slot,e.online) for e in hidden_epochs], 'Test label leakage')
            for e in epochs:
                identity = (e.stimulus_id,e.start_frame,e.start,e.stop)
                if e.training:
                    bank.collect(e)
                if (e.stimulus_id,e.time_slot) not in first_slots:
                    expected = full_filtered[:,e.start//cfg.decimation:e.stop//cfg.decimation]
                    check(np.allclose(e.x,expected,rtol=1e-9,atol=1e-10), 'Independent causal filtering mismatch')
                    first_slots.add((e.stimulus_id,e.time_slot))
                if e.online:
                    replayed.append(identity)
                    check(identity in saved, 'Missing saved prediction window')
                    if identity not in saved:
                        continue
                    p = saved[identity]
                    seen.add(identity)
                    check(p['time_slot'] == e.time_slot, 'Wrong time slot')
                    if p['scores'] is not None:
                        label,scores = model.predict(e.time_slot,e.x)
                        check(label+1 == p['prediction'] and np.allclose(scores,p['scores'],rtol=1e-9,atol=1e-10), 'Prediction replay mismatch')
                        # Independent score formulas, without model.scores/correlation.
                        m = model.banks[e.time_slot]
                        if cfg.method == 'TDCA':
                            direct = tdca_reference_scores(cfg, m, e.x)
                        else:
                            z = (m.weights.T@e.x).ravel()
                            direct = [np.corrcoef(z,(m.weights.T@t).ravel())[0,1] for t in m.templates]
                        check(np.allclose(direct,scores,atol=1e-10), 'Independent score mismatch')
                        score_checks += 1
        check(seen == set(saved), 'Unreconstructed saved predictions')
        check([list(row) for row in bank.training_index] == training['windows'], 'Training index mismatch')
        check(np.array_equal(bank.counts,training['counts']), 'Training counts mismatch')
        check(np.array_equal(bank.counts,model.counts) and bank.ready(), 'Frozen counts/incomplete groups')
        for k,m in enumerate(model.banks):
            samples, labels = np.stack(bank.samples[k]), np.asarray(bank.labels[k])
            if cfg.method == 'TDCA':
                centers, mean, within, between = tdca_reference_statistics(
                    cfg, [samples[labels == c] for c in range(4)])
                check(np.allclose(mean, m.mean, atol=1e-10), 'TDCA mean mismatch')
                templates = (m.weights@(centers-mean)).reshape(4, -1)
                templates -= templates.mean(axis=1, keepdims=True)
                templates /= np.linalg.norm(templates, axis=1, keepdims=True)
                check(np.allclose(templates, m.templates, atol=1e-9), 'TDCA template mismatch')
                for w in m.weights:
                    value = (w@between@w)/(w@within@w)
                    residual = np.linalg.norm(between@w-value*within@w)/max(np.linalg.norm(between@w), 1e-12)
                    check(residual < 1e-6, 'TDCA eigenvector residual')
                continue
            for c in range(4):
                trials = samples[labels==c]
                check(np.allclose(trials.mean(axis=0),m.templates[c],atol=1e-10), 'Template mean mismatch')
                dc = trials-trials.mean(axis=2,keepdims=True)
                q = sum(t@t.T for t in dc)
                total = dc.sum(axis=0)
                s = total@total.T-q
                ridge = max(float(np.trace(q))/len(q)*1e-8,1e-12)
                q += np.eye(len(q))*ridge
                w = m.weights[:,c]
                value = (w@s@w)/(w@q@w)
                residual = np.linalg.norm(s@w-value*q@w)/max(np.linalg.norm(s@w),1e-12)
                check(residual < 1e-6,'TRCA eigenvector residual')
    check(score_checks > 0,'No classified windows')
    feedback = read('feedback_validation.json')
    check(feedback.get('passed',False), 'Feedback audit failed')
    report = dict(passed=not errors, errors=errors, simulated=summary['simulated'], method=cfg.method,
                  window_ms=cfg.window_ms, step_ms=cfg.step_ms, time_slots=cfg.slot_count,
                  training_windows=len(bank.training_index), training_count_min=int(bank.counts.min()),
                  replayed_predictions=len(replayed), independent_score_checks=score_checks,
                  test_trials_completed=test['cue_count_completed'],
                  completed_per_target=test['completed_per_target'],
                  physical_display_or_human_accuracy_validated=False)
    (run/'sliding_validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    report = validate(parser.parse_args().run)
    print(json.dumps(report,indent=2))
    raise SystemExit(0 if report['passed'] else 1)

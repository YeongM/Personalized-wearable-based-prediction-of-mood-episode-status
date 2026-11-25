"""Fixed fit-only replay and source-mass weighting; no date or label simulator."""
import copy
import hashlib
import numpy as np


def make_records(X, y, patient_ids, sample_ids, source_cohort):
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if X.ndim != 2 or not len(X) == len(y) == len(patient_ids) == len(sample_ids):
        raise ValueError('Features, labels, owners and sample IDs must align')
    if not np.isfinite(X).all() or not np.isfinite(y).all() or not np.isin(y, [0, 1]).all():
        raise ValueError('Supply finite prepared features and already available binary labels')
    return [dict(x=x.copy(), y=int(label), patient_id=str(patient),
                 snapshot_id=str(sample), source_cohort=source_cohort, weight=1.)
            for x, label, patient, sample in zip(X, y, patient_ids, sample_ids)]


def mix_replay_sources(personal, global_records, global_mass=.5):
    """Original source-weight arithmetic, applied before the fixed positive cost."""
    if not np.isfinite(global_mass) or not 0 < global_mass < 1:
        raise ValueError('Global replay loss mass must be between zero and one')
    if not personal or not global_records:
        raise ValueError('Replay requires both personal and global-fit records')
    total_mass = len(personal) + len(global_records)
    result = []
    for records, mass in ((personal, 1 - global_mass), (global_records, global_mass)):
        weights = np.asarray([r.get('weight', 1.) for r in records], dtype=float)
        if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError('Invalid replay source weights')
        result.extend(dict(record, weight=float(w * total_mass * mass / weights.sum()))
                      for record, w in zip(records, weights))
    return result


class GlobalReplayPool:
    """Caller supplies only eligible initial-fit examples, in original input order.

    `order` contains chronological numeric order tokens, not a release schedule.
    Sorting by owner, order and sample ID preserves the original sampling order.
    """
    def __init__(self, X, y, patient_ids, sample_ids, order):
        records = make_records(X, y, patient_ids, sample_ids, 'global_fit')
        if not records or len(order) != len(records) or not np.isfinite(order).all():
            raise ValueError('Nonempty fit replay and aligned finite order tokens required')
        if len({r['snapshot_id'] for r in records}) != len(records):
            raise ValueError('Global-fit sample IDs must be unique')
        self.input_dim = np.asarray(X).shape[1]
        self.patient_ids = {r['patient_id'] for r in records}
        for record, ordinal in zip(records, order):
            record['order'] = float(ordinal)
            record['x'].flags.writeable = False
        self._records = sorted(records, key=lambda r: (r['patient_id'], r['order'], r['snapshot_id']))
        self._class_indices = {label: np.asarray([i for i, r in enumerate(self._records)
                                                 if r['y'] == label], dtype=int)
                               for label in (0, 1)}

    def sample(self, personal_count, per_class_cap, key, seed=42):
        if personal_count < 0 or not 0 < per_class_cap <= 15:
            raise ValueError('Invalid personal count or global class cap')
        digest = hashlib.sha256(f'{seed}|{key}'.encode()).digest()
        rng = np.random.RandomState(int.from_bytes(digest[:4], 'little'))
        classes = self._class_indices
        counts = {label: min(personal_count, per_class_cap, len(indices))
                  for label, indices in classes.items()}
        sampled_total = sum(counts.values())
        pool_total = len(self._records)
        result = []
        for label, indices in classes.items():
            n = counts[label]
            for idx in rng.choice(indices, size=n, replace=False):
                record = copy.deepcopy(self._records[idx])
                record['x'] = record['x'].copy()
                record['sampling_probability'] = n / len(indices)
                record['weight'] = sampled_total * len(indices) / (pool_total * n)
                result.append(record)
        return result

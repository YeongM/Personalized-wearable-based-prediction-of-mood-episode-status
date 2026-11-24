"""Seven model states with caller-controlled prediction and update boundaries."""
from collections import defaultdict
import numpy as np

from .adapter import OnlineAdapter
from .config import OnlineConfig, STRATEGIES, SHARED, PERSONAL
from .drift import PatientFeatureDrift
from .replay import make_records, mix_replay_sources


class LearningModels:
    """Frozen, shared and patient-specific SML/CL/streaming CL.

    This object does not decide which labels are available or when to update.
    For a simultaneous group: predict for all, observe features, register only
    newly available input-label pairs, then call update once for the group.
    """
    def __init__(self, base_model, global_pool, learning_rates, config=None):
        self.base_model = base_model
        self.global_pool = global_pool
        self.config = config or OnlineConfig()
        if global_pool.input_dim != base_model.config.input_dim:
            raise ValueError('Replay and model input dimensions must match')
        if set(learning_rates) != set(STRATEGIES) or any(
                not np.isfinite(v) or v <= 0 for v in learning_rates.values()):
            raise ValueError('Explicit positive learning rates for all six strategies required')
        if learning_rates['CL'] != learning_rates['SCL'] or learning_rates['GCL'] != learning_rates['GSCL']:
            raise ValueError('Streaming CL must inherit the corresponding CL learning rate')
        self.learning_rates = dict(learning_rates)
        self.states = {s: {} for s in STRATEGIES}
        for strategy in SHARED:
            self.states[strategy]['shared'] = self._adapter(strategy)
        self.personal_buffers = {}
        self.pending = defaultdict(list)
        self.pending_drift = defaultdict(bool)
        self.feature_drift = PatientFeatureDrift(base_model.feature_names,
            self.config.scl_delta, self.config.scl_min_window, self.config.scl_grace_period)
        self.seen_sample_ids = set()
        self.update_history = []

    def _adapter(self, strategy):
        return OnlineAdapter(self.base_model, self.learning_rates[strategy],
                             self.config.update_epochs, self.config.proximal_strength)

    def _owners(self, patient_ids):
        owners = [str(p) for p in patient_ids]
        if self.global_pool.patient_ids.intersection(owners):
            raise ValueError('Online participants must be disjoint from global-fit replay owners')
        return owners

    def _ensure(self, patient):
        if patient not in self.personal_buffers:
            self.personal_buffers[patient] = []
            for strategy in PERSONAL:
                self.states[strategy][patient] = self._adapter(strategy)

    def predict(self, X, patient_ids):
        """Return seven arrays of positive-class scores; no learning or drift update."""
        X = np.asarray(X, dtype=np.float32)
        owners = self._owners(patient_ids)
        if (X.ndim != 2 or X.shape != (len(owners), self.base_model.config.input_dim)
                or not np.isfinite(X).all()):
            raise ValueError('Prediction requires aligned, finite prepared features')
        if not len(X):
            return {s: np.empty(0, dtype=np.float32) for s in ('F',) + STRATEGIES}
        result = {'F': self.base_model.predict_proba(X)}
        for strategy in SHARED:
            result[strategy] = self.states[strategy]['shared'].predict_proba(X)
        for strategy in PERSONAL:
            result[strategy] = np.empty(len(X), dtype=np.float32)
        for idx, patient in enumerate(owners):
            self._ensure(patient)
            for strategy in PERSONAL:
                result[strategy][idx] = self.states[strategy][patient].predict_proba(X[[idx]])[0]
        return result

    def observe_features(self, patient_ids, raw_X):
        """After predictions, feed current raw feature values to label-free ADWIN.

        NaN values are skipped, as in the original detector. These values are
        not model inputs and do not fit or alter model preprocessing.
        """
        values = np.asarray(raw_X, dtype=float)
        owners = self._owners(patient_ids)
        if values.shape != (len(owners), self.base_model.config.input_dim):
            raise ValueError('Drift observations must align with owners and feature order')
        observations = []
        for patient, row in zip(owners, values):
            self._ensure(patient)
            for record in self.feature_drift.update(patient, row):
                observations.append(dict(patient_id=patient, **record))
                if record['drift_detected']:
                    self.pending_drift[patient] = True
        return observations

    def register_labels(self, X, y, patient_ids, sample_ids):
        """Queue newly usable historical pairs, in original chronological order.

        Use the original prediction-time input, not a reconstructed newer input.
        Availability and correct target alignment are entirely caller obligations.
        """
        owners = self._owners(patient_ids)
        records = make_records(X, y, owners, sample_ids, 'online')
        if np.asarray(X).shape[1] != self.base_model.config.input_dim:
            raise ValueError('Labelled input width differs from model width')
        ids = [r['snapshot_id'] for r in records]
        if len(set(ids)) != len(ids) or self.seen_sample_ids.intersection(ids):
            raise ValueError('Register each available online sample ID only once')
        for record in records:
            patient = record['patient_id']
            self._ensure(patient)
            history = self.personal_buffers[patient]
            history.append(record)
            del history[:-self.config.replay_size]
            self.pending[patient].append(record)
        self.seen_sample_ids.update(ids)

    def _apply(self, strategy, owner, records, update_key, n_new, drift_adjusted=False):
        adapter = self.states[strategy][owner]
        X = np.stack([r['x'] for r in records]).astype(np.float32)
        y = np.asarray([r['y'] for r in records], dtype=np.float32)
        weights = np.asarray([r.get('weight', 1.) for r in records], dtype=np.float32)
        adapter.update(X, y, sample_weight=weights)
        return dict(strategy=strategy, owner=owner, update_key=str(update_key),
                    model_version=adapter.version, n_new_labels=n_new,
                    n_presentations=len(records), learning_rate=adapter.lr,
                    drift_adjusted=bool(drift_adjusted),
                    sample_ids=[r['snapshot_id'] for r in records],
                    sample_owners=[r['patient_id'] for r in records],
                    source_cohorts=[r['source_cohort'] for r in records],
                    sample_weights=[float(w) for w in weights],
                    global_loss_mass=float(sum(w for w, r in zip(weights, records)
                        if r['source_cohort'] == 'global_fit') / weights.sum()))

    def update(self, update_key):
        """Apply newly registered pairs; empty updates are skipped.

        update_key is an external reproducible sampling token. The original run
        used the update date string; no date parsing or scheduling occurs here.
        """
        if not self.pending:
            return []
        patients = sorted(self.pending)
        new = [r for patient in patients for r in self.pending[patient]]
        updates = [self._apply('G', 'shared', new, update_key, len(new))]
        combined, streaming = {}, {}
        for patient in patients:
            own = self.pending[patient]
            history = self.personal_buffers[patient]
            global_records = self.global_pool.sample(len(history), self.config.global_per_class_cap,
                f'{patient}|{update_key}', self.config.replay_seed)
            combined[patient] = mix_replay_sources(history, global_records, self.config.global_replay_mass)
            streaming[patient] = (mix_replay_sources(history, global_records, self.config.scl_global_replay_mass)
                                  if self.pending_drift[patient] else combined[patient])
            updates.append(self._apply('P', patient, own, update_key, len(own)))
            updates.append(self._apply('CL', patient, combined[patient], update_key, len(own)))
            updates.append(self._apply('SCL', patient, streaming[patient], update_key, len(own),
                                       self.pending_drift[patient]))
        # Concatenate presentations, not a set union: repeated global samples retain weight.
        pooled = [r for patient in patients for r in combined[patient]]
        updates.append(self._apply('GCL', 'shared', pooled, update_key, len(new)))
        pooled_streaming = [r for patient in patients for r in streaming[patient]]
        updates.append(self._apply('GSCL', 'shared', pooled_streaming, update_key, len(new),
                                   any(self.pending_drift[p] for p in patients)))
        for patient in patients:
            self.pending_drift[patient] = False
        self.pending.clear()
        self.update_history.extend(updates)
        return updates

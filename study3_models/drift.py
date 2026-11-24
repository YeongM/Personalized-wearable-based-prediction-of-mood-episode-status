"""Patient-specific, label-free feature drift for matched CL/SCL experiments."""

import numpy as np


class PatientFeatureDrift:
    def __init__(self, names, delta, min_window, grace_period, detector_factory=None):
        self.names = list(names)
        self.factory = detector_factory
        self.parameters = dict(delta=delta, clock=1, min_window_length=min_window,
                               grace_period=grace_period)
        self.states = {}

    def _new_detector(self):
        if self.factory is not None:
            return self.factory()
        from river.drift import ADWIN
        return ADWIN(**self.parameters)

    def update(self, patient, values):
        if len(values) != len(self.names):
            raise ValueError('Feature drift input width differs from feature names')
        result = []
        for name, value in zip(self.names, values):
            if not np.isfinite(value):
                continue
            key = (patient, name)
            if key not in self.states:
                self.states[key] = [0, 0., 0., self._new_detector()]
            count, mean, m2, detector = self.states[key]
            count += 1
            difference = float(value) - mean
            mean += difference / count
            m2 += difference * (float(value) - mean)
            std = np.sqrt(max(m2 / max(count - 1, 1), 0.))
            z = (float(value) - mean) / (std if std > 0 else 1.)
            detector.update(z)
            hit = bool(detector.drift_detected)
            result.append(dict(feature=name, feature_value=float(value), detector_value=z,
                drift_detected=hit, detector_width=getattr(detector, 'width', np.nan),
                detector_observations_seen=count))
            # Reset only the signaled detector, retaining chronological normalization.
            self.states[key] = [count, mean, m2, self._new_detector() if hit else detector]
        return result

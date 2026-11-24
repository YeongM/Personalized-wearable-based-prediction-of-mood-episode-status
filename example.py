"""Synthetic API smoke example. No dates, study data or performance evaluation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from study3_models import (FEATURE_NAMES, ModelConfig, TorchRiskModel,
    class_balance_from_fit_labels, GlobalReplayPool, LearningModels,
    save_model, load_model, save_session, load_session)


def main():
    torch.set_num_threads(1)
    rng = np.random.RandomState(42)
    fit_X = rng.normal(size=(24, 13)).astype(np.float32)
    fit_y = np.array([0, 0, 1] * 8, dtype=np.float32)
    # Two epochs for this smoke example only; the study default is 60.
    config = ModelConfig(input_dim=13, epochs=2, device='cpu',
        positive_weight=class_balance_from_fit_labels(fit_y)['positive_weight'])
    base = TorchRiskModel.fit_global(fit_X, fit_y, config, feature_names=FEATURE_NAMES)
    pool = GlobalReplayPool(fit_X, fit_y, ['fit-owner'] * len(fit_y),
                            [f'fit-example-{i}' for i in range(len(fit_y))],
                            list(range(len(fit_y))))
    # Illustrative caller-supplied rates, not selected paper-wide settings.
    rates = {s: 1e-4 for s in ['G', 'P', 'GCL', 'CL', 'GSCL', 'SCL']}
    models = LearningModels(base, pool, rates)
    current_X = rng.normal(size=(2, 13)).astype(np.float32)
    owners = ['online-alpha', 'online-beta']
    scores = models.predict(current_X, owners)
    # Here both arrays are synthetic. Real callers supply original raw values for drift.
    models.observe_features(owners, current_X)

    historical_X = rng.normal(size=(4, 13)).astype(np.float32)
    historical_y = np.array([0, 1, 1, 0], dtype=np.float32)
    # Assume these correctly paired historical outcomes are already available.
    models.register_labels(historical_X, historical_y, owners * 2,
                            [f'online-example-{i}' for i in range(4)])
    updates = models.update('batch-001')
    with TemporaryDirectory() as directory:
        directory = Path(directory)
        save_model(base, directory / 'synthetic_model.pt')
        restored_base = load_model(directory / 'synthetic_model.pt', device='cpu')
        np.testing.assert_array_equal(base.predict_proba(current_X), restored_base.predict_proba(current_X))
        save_session(models, directory / 'synthetic_session.pkl')
        restored = load_session(directory / 'synthetic_session.pkl', device='cpu')
        for code, values in models.predict(current_X, owners).items():
            np.testing.assert_array_equal(values, restored.predict(current_X, owners)[code])
    print(f'Created {len(scores)} prediction methods; completed {len(updates)} owner updates.')
    print('Synthetic prediction, update and checkpoint round-trip checks passed.')
    print('No trained artifacts retained; no performance metrics computed.')


if __name__ == '__main__':
    main()

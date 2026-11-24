"""Synthetic checks only: no study inputs, outcomes or performance metrics."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from study3_models import (FEATURE_NAMES, ModelConfig, OnlineConfig, TorchRiskModel,
                           GlobalReplayPool, LearningModels, class_balance_from_fit_labels,
                           save_model, load_model, save_session, load_session)


def fixture():
    rng = np.random.RandomState(8)
    X = rng.normal(size=(12, 13)).astype(np.float32)
    y = np.array([0, 1] * 6, dtype=np.float32)
    config = ModelConfig(input_dim=13, epochs=2, device='cpu',
                         positive_weight=class_balance_from_fit_labels(y)['positive_weight'])
    base = TorchRiskModel.fit_global(X, y, config, feature_names=FEATURE_NAMES)
    pool = GlobalReplayPool(X, y, ['fit-a'] * 6 + ['fit-b'] * 6,
                            [f'fit-{i}' for i in range(12)], list(range(12)))
    rates = {s: 1e-4 for s in ['G', 'P', 'GCL', 'CL', 'GSCL', 'SCL']}
    return base, pool, rates, X, y


class SmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_create_predict_update_and_restore(self):
        base, pool, rates, X, y = fixture()
        models = LearningModels(base, pool, rates)
        before = models.predict(X[:2], ['alpha', 'beta'])
        self.assertEqual(set(before), {'F', 'G', 'P', 'GCL', 'CL', 'GSCL', 'SCL'})
        for value in before.values():
            # Original inference batches shared owners but predicts personal owners one at a time.
            np.testing.assert_allclose(value, before['F'], atol=1e-7, rtol=0)
        models.observe_features(['alpha', 'beta'], X[:2])
        models.register_labels(X[:2], y[:2], ['alpha', 'beta'], ['a0', 'b0'])
        updates = models.update('batch-1')
        self.assertEqual(len(updates), 9)
        np.testing.assert_array_equal(models.predict(X[:2], ['alpha', 'beta'])['F'], before['F'])
        self.assertEqual(models.states['G']['shared'].version, 1)
        self.assertEqual(models.states['P']['alpha'].version, 1)
        self.assertEqual(models.update('no-new-labels'), [])
        self.assertTrue(models.update_history)
        with tempfile.TemporaryDirectory() as temp:
            save_model(base, Path(temp) / 'model.pt')
            restored_base = load_model(Path(temp) / 'model.pt', device='cpu')
            np.testing.assert_array_equal(base.predict_proba(X), restored_base.predict_proba(X))
            save_session(models, Path(temp) / 'session.pkl')
            restored = load_session(Path(temp) / 'session.pkl', device='cpu')
            for key, value in models.predict(X[:2], ['alpha', 'beta']).items():
                np.testing.assert_array_equal(value, restored.predict(X[:2], ['alpha', 'beta'])[key])
            for system in [models, restored]:
                system.observe_features(['alpha'], X[2:3])
                system.register_labels(X[2:3], y[2:3], ['alpha'], ['a1'])
                system.update('batch-2')
            for key, value in models.predict(X[:2], ['alpha', 'beta']).items():
                np.testing.assert_array_equal(value, restored.predict(X[:2], ['alpha', 'beta'])[key])

    def test_replay_mass_and_personal_isolation(self):
        base, pool, rates, X, y = fixture()
        system = LearningModels(base, pool, rates)
        before = system.predict(X[:2], ['alpha', 'beta'])
        system.pending_drift['alpha'] = True
        system.register_labels(X[:1], y[:1], ['alpha'], ['a0'])
        records = system.update('mass-test')
        after = system.predict(X[:2], ['alpha', 'beta'])
        for key in ['P', 'CL', 'SCL']:
            self.assertEqual(before[key][1], after[key][1])
        personal = {r['strategy']: r for r in records if r['owner'] == 'alpha'}
        self.assertAlmostEqual(personal['CL']['global_loss_mass'], .5)
        self.assertAlmostEqual(personal['SCL']['global_loss_mass'], .2)
        self.assertEqual(personal['CL']['sample_ids'], personal['SCL']['sample_ids'])
        self.assertFalse(system.pending_drift['alpha'])

    def test_no_drift_cl_scl_and_pooled_multiplicity(self):
        base, pool, rates, X, y = fixture()
        system = LearningModels(base, pool, rates)
        system.register_labels(X[:2], y[:2], ['alpha', 'beta'], ['a0', 'b0'])
        records = system.update('same-key')
        for left, right in [('GCL', 'GSCL'), ('CL', 'SCL')]:
            for owner, adapter in system.states[left].items():
                for name, tensor in adapter.state_dict.items():
                    torch.testing.assert_close(tensor, system.states[right][owner].state_dict[name], rtol=0, atol=0)
        personal = [r for r in records if r['strategy'] == 'CL']
        shared = next(r for r in records if r['strategy'] == 'GCL')
        self.assertEqual(shared['sample_ids'], [i for r in personal for i in r['sample_ids']])
        self.assertEqual(shared['sample_weights'], [i for r in personal for i in r['sample_weights']])

    def test_input_guards_and_fifo(self):
        base, pool, rates, X, y = fixture()
        system = LearningModels(base, pool, rates, OnlineConfig(replay_size=2))
        with self.assertRaises(ValueError):
            system.predict(X[:1], ['fit-a'])
        with self.assertRaises(ValueError):
            system.register_labels(X[:1], [np.nan], ['alpha'], ['bad'])
        system.register_labels(X[:3], y[:3], ['alpha'] * 3, ['a0', 'a1', 'a2'])
        self.assertEqual([r['snapshot_id'] for r in system.personal_buffers['alpha']], ['a1', 'a2'])
        self.assertEqual(len(system.pending['alpha']), 3)
        with self.assertRaises(ValueError):
            system.register_labels(X[:1], y[:1], ['alpha'], ['a0'])
        with self.assertRaises(ValueError):
            LearningModels(base, pool, dict(rates, SCL=1e-3))


if __name__ == '__main__':
    unittest.main()

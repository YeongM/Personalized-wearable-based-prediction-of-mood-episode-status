# Shared and Personalized Learning for Mood-Episode State Prediction

Model code for mood-episode state prediction: a residual multilayer perceptron with frozen,
shared and patient-specific learning strategies for wearable inputs.

**This repository provides the modeling components, not the complete experimental
pipeline or a reproduction of the paper's reported results.** No participant data,
trained weights, fitted preprocessing objects, replay contents or research logs
are distributed.

## Included Methods

| Key | Method | Updating data | Model ownership |
|---|---|---|---|
| `F` | Frozen model | No online updates | Initial global model |
| `G` | Shared streaming machine learning (SML) | Newly available online samples | One shared model |
| `P` | Patient-specific SML | Owner's newly available samples | One model per patient |
| `GCL` | Shared continual learning (CL) | Concatenated patient replay blocks | One shared model |
| `CL` | Patient-specific CL | Personal FIFO buffer and global-fit replay | One model per patient |
| `GSCL` | Shared streaming continual learning (SCL) | Concatenated drift-weighted patient replay blocks | One shared model |
| `SCL` | Patient-specific SCL | Same replay samples as CL, with drift-dependent loss weights | One model per patient |

All online methods update the full network. SCL means **streaming continual
learning**. It updates like CL when no drift is detected; drift increases the
personal replay contribution without changing the sampled examples.

## Installation and Quick Check

The checks were run with Python 3.10. Tested dependency versions are pinned in
[requirements.txt](requirements.txt).

```bash
python -m pip install -r requirements.txt
python -B example.py
python -B -m unittest discover -s tests -v
```

The example runs on CPU with randomly generated data. It verifies construction,
prediction, updating and checkpoint restoration; it computes no performance
metrics and retains no trained files. Its two initial-training epochs and
illustrative learning rates are **not the paper-wide experimental settings**.
For GPU use, provide a compatible CUDA-enabled PyTorch installation and set
`device="cuda"`.

## Inputs and Outputs

Provide finite, externally prepared numeric arrays with shape `(n_samples, 13)`.
Use exactly the following order, also available as `FEATURE_NAMES`:

```text
hr_mesor
hr_amplitude
hr_acrophase
hr_r_squared
step_m10
step_m10_start
step_l5
step_l5_start
step_ra
step_iv
step_total
dlmo_fixed_interval
dlmo_linear_regression
```

Apply the same initial-fit preprocessing to global training, prediction, online
learning and replay. The package does not extract features, impute values or fit
a scaler. Supply the original raw feature values separately to the drift detector.

`OnsetMLP.forward` returns one logit per sample. The retained class name does not
construct onset labels or fix a prediction horizon. `predict_proba` returns a
one-dimensional positive-class score array, not a two-column probability array.
`LearningModels.predict` returns one score array for each key in the table above.
The weighted-loss sigmoid outputs are not automatically calibrated probabilities.

Use separate model instances for depressive and manic episode targets. In the
reference 14-day state task, the label for input at time `t` is the state exactly
at `t+14`, not any onset within the intervening period. Target construction is
external to this package.

## Prediction and Updating

Construct the initial model, fixed global-fit replay pool and `LearningModels`
as shown in [example.py](example.py). Supply explicit learning rates for all six
online methods; SCL inherits the corresponding CL rate. No learning-rate search
is performed here.

```python
# First generate predictions for all patients at the current prediction boundary.
scores = models.predict(current_X, current_patient_ids)

# Observe current raw features only after those predictions.
models.observe_features(current_patient_ids, raw_current_X)

# Register original historical inputs with correctly paired, already available labels.
models.register_labels(available_X, available_y, owner_ids, sample_ids)

# The caller defines this update boundary; the token controls replay sampling only.
records = models.update(update_key="batch-001")
```

**The caller must ensure label availability and chronological correctness.**
Preserve historical inputs as they were available at prediction time. Register
each sample once, in chronological order. Do not update the shared model between
patients belonging to the same prediction boundary. No new samples means no update.
The code does not determine a clinical confirmation date or simulate label release.

Shared methods pool updates into one model per method. Personal methods retain
independent weights for each patient; another online patient's labels are not
used directly in that patient's update. Initial-fit replay remains available to
both shared and personal CL/SCL. Fit-pool and online participants must be disjoint.

## Files and Documentation

```text
mood_episode_models/
  model.py         # Residual network, initial training and frozen inference
  adapter.py       # Full-network weighted online update
  online.py        # Shared/personal ownership, buffers and update calls
  replay.py        # Fixed global-fit sampling and source-mass weighting
  drift.py         # Patient-feature ADWIN state
  config.py        # Feature order and confirmed common settings
  persistence.py   # Weight and online-session checkpoint IO
example.py
tests/test_smoke.py
requirements.txt
```

- [Model implementation](MODEL_IMPLEMENTATION.md): architecture, losses, replay,
  drift, settings, and differences from the original experimental code.
- [Code origin](CODE_ORIGIN.md): original component mappings and source hashes.

Excluded: data collection/preprocessing, splitting, cross-validation, tuning,
batch experiments, label-release and update-cycle simulations, healthy-reference
augmentation, evaluation, bootstrap, statistical reporting, figures and SHAP.
The original training-level early-stopping procedure is retained.

## Checkpoints and Publication Scope

`save_model` and `load_model` handle the initial model's configuration, feature
order and weights. `save_session` and `load_session` preserve online weights,
buffers, pending samples, update history and detector state.

Session files contain caller-supplied data and must remain private. Load session
pickle files only from trusted sources, using the same dependency environment:
pickle can execute arbitrary code. No generated checkpoints are part of this
repository. `.gitignore` helps exclude common artifacts but is not a substitute
for checking files before publication.

No license has been selected. Licensing remains an author decision. No claim of
clinical readiness or end-to-end reproduction is made by this code release.

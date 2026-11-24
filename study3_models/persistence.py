"""Weight-only model IO and trusted, private online-session checkpointing."""
import copy
import pickle
from dataclasses import replace
from pathlib import Path
import torch
from .model import ModelConfig, TorchRiskModel
from .online import LearningModels


def save_model(model, path):
    """Save an initial/frozen model. No pre-trained model is distributed."""
    torch.save(model.payload(), Path(path))


def load_model(path, device='auto'):
    payload = torch.load(Path(path), map_location='cpu', weights_only=True)
    config = ModelConfig(**dict(payload['config'], device=device))
    return TorchRiskModel(config, payload['state_dict'], payload['feature_names'])


def save_session(models, path):
    """Save all owners, weights, pending data, FIFO buffers and ADWIN state.

    Contains caller data. Keep private; never distribute as public model code.
    Optimizer moments are not saved: original updates recreate the optimizer.
    """
    memo = {id(models.base_model._inference_modules): {}}
    for owners in models.states.values():
        for adapter in owners.values():
            memo[id(adapter._inference_modules)] = {}
    clean = copy.deepcopy(models, memo)
    with Path(path).open('wb') as stream:
        pickle.dump(dict(format_version=1, session=clean), stream, protocol=pickle.HIGHEST_PROTOCOL)


def load_session(path, device='auto'):
    """Load ONLY trusted local checkpoints; pickle can execute arbitrary code.

    Use the same Python/PyTorch/River environment for continued training.
    """
    with Path(path).open('rb') as stream:
        payload = pickle.load(stream)
    if payload.get('format_version') != 1 or not isinstance(payload.get('session'), LearningModels):
        raise ValueError('Unsupported online session format')
    models = payload['session']
    models.base_model.config = replace(models.base_model.config, device=device)
    models.base_model._inference_modules = {}
    for owners in models.states.values():
        for adapter in owners.values():
            adapter.base_model = models.base_model
            adapter._inference_modules = {}
    return models

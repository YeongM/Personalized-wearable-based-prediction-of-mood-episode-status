"""Original all-layer online update, without unused bias/head experiment paths."""
import numpy as np
import torch
from torch import nn
from .model import OnsetMLP, _fix_torch_seed, resolve_device


class OnlineAdapter:
    def __init__(self, base_model, lr, epochs=3, proximal_strength=1e-3):
        self.base_model = base_model
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.proximal_strength = float(proximal_strength)
        self.state_dict = {key: value.detach().cpu().clone()
                           for key, value in base_model.state_dict.items()}
        self.version = 0
        self._inference_modules = {}

    def build_module(self, device=None):
        device = device or resolve_device(self.base_model.config.device)
        module = OnsetMLP(self.base_model.config).to(device)
        module.load_state_dict({key: value.to(device) for key, value in self.state_dict.items()})
        return module

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        device = resolve_device(self.base_model.config.device)
        module = self._inference_modules.get(str(device))
        if module is None:
            module = self.build_module(device)
            self._inference_modules[str(device)] = module
        module.eval()
        with torch.no_grad():
            logits = module(torch.as_tensor(X, device=device))
            return torch.sigmoid(logits).detach().cpu().numpy()

    def update(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).reshape(-1)
        weights = np.ones(len(y), dtype=np.float32) if sample_weight is None else np.asarray(sample_weight, dtype=np.float32).reshape(-1)
        if (X.ndim != 2 or X.shape[1] != self.base_model.config.input_dim or
                not len(X) == len(y) == len(weights) or not np.isfinite(X).all() or
                not np.isfinite(y).all() or not np.isin(y, [0, 1]).all() or
                not np.isfinite(weights).all() or (weights < 0).any()):
            raise ValueError('Supply finite aligned features, binary labels and nonnegative weights')
        if not len(y):
            return False
        if weights.sum() <= 0:
            raise ValueError('Sample weights must have positive sum')
        device = resolve_device(self.base_model.config.device)
        _fix_torch_seed(self.base_model.config.seed + self.version + 1)
        raw_loss = nn.BCEWithLogitsLoss(reduction='none', pos_weight=torch.tensor(
            self.base_model.config.positive_weight, dtype=torch.float32, device=device))
        weights = torch.as_tensor(weights, device=device)
        xb = torch.as_tensor(X, device=device)
        yb = torch.as_tensor(y, device=device)
        module = self.build_module(device)
        initial = {}
        trainable = []
        for name, parameter in module.named_parameters():
            parameter.requires_grad_(True)
            trainable.append(parameter)
            initial[name] = self.base_model.state_dict[name].to(device)
        # Optimizer moments are recreated each update; proximal anchor is the global model.
        optimizer = torch.optim.AdamW(trainable, lr=self.lr, weight_decay=0.)
        module.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            loss = (raw_loss(module(xb), yb) * weights).sum() / weights.sum()
            if self.proximal_strength:
                penalty = sum((parameter - initial[name]).square().mean()
                              for name, parameter in module.named_parameters()
                              if parameter.requires_grad)
                loss = loss + self.proximal_strength * penalty
            loss.backward()
            optimizer.step()
        self.state_dict = {key: value.detach().cpu().clone()
                           for key, value in module.state_dict().items()}
        self.version += 1
        self._inference_modules = {}
        return True

"""Original residual MLP, initial fitting and frozen inference kernels."""
import copy
import random
from dataclasses import asdict, dataclass
from typing import Dict, Optional, Sequence
import numpy as np
import torch
from torch import nn

def class_balance_from_fit_labels(y) -> dict:
    """Freeze an uncapped square-root positive cost using eligible global-fit labels."""
    labels = np.asarray(y, dtype=float).reshape(-1)
    if not len(labels) or not np.isfinite(labels).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError("Class balancing requires nonempty finite binary global-fit labels")
    negative, positive = int((labels == 0).sum()), int((labels == 1).sum())
    weight = float(max(1., np.sqrt(negative / positive))) if positive and negative else 1.
    return dict(positive_weight=weight, n_negative=negative, n_positive=positive,
                rule='max(1, sqrt(N_negative / N_positive))',
                status='both_classes' if negative and positive else 'single_class_weight_one')


def resolve_device(requested: str = "auto") -> torch.device:
    requested = str(requested).lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but torch.cuda.is_available() is False. "
            "Install a CUDA-enabled PyTorch build or use device=cpu."
        )
    if requested not in {"cpu", "cuda"}:
        raise ValueError("device must be one of: auto, cpu, cuda")
    return torch.device(requested)


def _fix_torch_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass(frozen=True)
class ModelConfig:
    input_dim: int
    hidden_dim: int = 64
    num_blocks: int = 2
    dropout: float = 0.10
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 60
    batch_size: int = 256
    patience: int = 8
    device: str = "auto"
    seed: int = 42
    positive_weight: float = 1.0

    def __post_init__(self):
        if not np.isfinite(self.positive_weight) or self.positive_weight < 1:
            raise ValueError("positive_weight must be finite and at least 1")


class ResidualBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.activation = nn.ReLU()

    def forward(self, inputs):
        return self.activation(inputs + self.layers(inputs))


class OnsetMLP(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        trunk = [
            nn.Linear(config.input_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
        ]
        trunk.extend([
            ResidualBlock(config.hidden_dim, config.dropout)
            for _ in range(config.num_blocks)
        ])
        self.trunk = nn.Sequential(*trunk)
        self.head = nn.Linear(config.hidden_dim, 1)

    def forward(self, inputs):
        return self.head(self.trunk(inputs)).squeeze(-1)


def _finite_xy(X, y):
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional array")
    if len(X) != len(y):
        raise ValueError("X and y must have the same number of rows")
    mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
    return X[mask], y[mask]


class TorchRiskModel:
    """Frozen global checkpoint and sklearn-like probability interface."""

    def __init__(self, config: ModelConfig, state_dict: Dict[str, torch.Tensor],
                 feature_names: Optional[Sequence[str]] = None):
        self.config = config
        self.state_dict = {
            key: value.detach().cpu().clone() for key, value in state_dict.items()
        }
        self.feature_names = list(feature_names or [
            f"x{idx}" for idx in range(config.input_dim)
        ])
        self._inference_modules = {}

    @classmethod
    def fit_global(cls, X, y, config: ModelConfig, X_validation=None,
                   y_validation=None, feature_names=None):
        X, y = _finite_xy(X, y)
        if len(X) == 0:
            raise ValueError("No finite global-training rows are available")
        if X.shape[1] != config.input_dim:
            raise ValueError("ModelConfig.input_dim does not match X")
        if X_validation is not None and y_validation is not None:
            X_validation, y_validation = _finite_xy(X_validation, y_validation)
        else:
            X_validation = np.empty((0, config.input_dim), dtype=np.float32)
            y_validation = np.empty(0, dtype=np.float32)

        _fix_torch_seed(config.seed)
        device = resolve_device(config.device)
        module = OnsetMLP(config).to(device)
        optimizer = torch.optim.AdamW(
            module.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(config.positive_weight, dtype=torch.float32, device=device))
        dataset = torch.utils.data.TensorDataset(
            torch.as_tensor(X), torch.as_tensor(y)
        )
        generator = torch.Generator().manual_seed(config.seed)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=min(config.batch_size, len(dataset)),
            shuffle=True,
            generator=generator,
        )

        best_state = copy.deepcopy(module.state_dict())
        best_loss = float("inf")
        stale = 0
        for _ in range(config.epochs):
            module.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = criterion(module(xb), yb)
                loss.backward()
                optimizer.step()

            module.eval()
            with torch.no_grad():
                if len(X_validation):
                    val_x = torch.as_tensor(X_validation, device=device)
                    val_y = torch.as_tensor(y_validation, device=device)
                    monitor_loss = float(criterion(module(val_x), val_y).item())
                else:
                    train_x = torch.as_tensor(X, device=device)
                    train_y = torch.as_tensor(y, device=device)
                    monitor_loss = float(criterion(module(train_x), train_y).item())
            if monitor_loss < best_loss - 1e-7:
                best_loss = monitor_loss
                best_state = copy.deepcopy(module.state_dict())
                stale = 0
            else:
                stale += 1
                if stale >= config.patience:
                    break
        return cls(config, best_state, feature_names=feature_names)

    def build_module(self, device: Optional[torch.device] = None) -> OnsetMLP:
        device = device or resolve_device(self.config.device)
        module = OnsetMLP(self.config).to(device)
        module.load_state_dict({
            key: value.to(device) for key, value in self.state_dict.items()
        })
        return module

    def predict_proba(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        device = resolve_device(self.config.device)
        cache_key = str(device)
        module = self._inference_modules.get(cache_key)
        if module is None:
            module = self.build_module(device)
            self._inference_modules[cache_key] = module
        module.eval()
        with torch.no_grad():
            logits = module(torch.as_tensor(X, device=device))
            return torch.sigmoid(logits).detach().cpu().numpy()

    def payload(self) -> dict:
        return {
            "config": asdict(self.config),
            "state_dict": self.state_dict,
            "feature_names": self.feature_names,
        }

"""Method settings confirmed in the original no-HC seven-method runs."""
from dataclasses import dataclass

FEATURE_NAMES = (
    'hr_mesor', 'hr_amplitude', 'hr_acrophase', 'hr_r_squared',
    'step_m10', 'step_m10_start', 'step_l5', 'step_l5_start',
    'step_ra', 'step_iv', 'step_total', 'dlmo_fixed_interval',
    'dlmo_linear_regression',
)
STRATEGIES = ('G', 'P', 'GCL', 'CL', 'GSCL', 'SCL')
SHARED = ('G', 'GCL', 'GSCL')
PERSONAL = ('P', 'CL', 'SCL')


@dataclass(frozen=True)
class OnlineConfig:
    replay_size: int = 256
    update_epochs: int = 3
    proximal_strength: float = 1e-3
    global_per_class_cap: int = 15
    global_replay_mass: float = .5
    scl_global_replay_mass: float = .2
    replay_seed: int = 42
    scl_delta: float = .05
    scl_min_window: int = 5
    scl_grace_period: int = 10

    def __post_init__(self):
        if self.replay_size < 1 or self.update_epochs < 1:
            raise ValueError('Replay size and update epochs must be positive')
        if not 1 <= self.global_per_class_cap <= 15:
            raise ValueError('Global class cap must be between 1 and 15')
        if not 0 < self.scl_global_replay_mass < self.global_replay_mass < 1:
            raise ValueError('Require 0 < SCL global mass < CL global mass < 1')
        if not 0 < self.scl_delta < 1 or self.scl_min_window < 2 or self.scl_grace_period < 1:
            raise ValueError('Invalid ADWIN settings')
        if not 0 <= self.proximal_strength < float('inf'):
            raise ValueError('Proximal strength must be finite and nonnegative')

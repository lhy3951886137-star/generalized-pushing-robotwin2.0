"""Explicit versioned command limits shared by planning and physical replay."""
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class ControlContract:
    name: str = 'legacy'
    coarse_delta: float = .020
    fine_delta: float = .004
    final_delta: float = .004
    shrink_coverage: float = .88
    coarse_commands: int = 6
    fine_commands: int = 4
    servo_coverage: float = .78
    servo_yaw_radians: float = .3490658503988659
    short_prefix_coverage: float = 1.01
    short_prefix_commands: int = 3

    def execution_commands(self, coverage, fine=False):
        if coverage >= self.short_prefix_coverage:
            return self.short_prefix_commands
        return self.fine_commands if fine else self.coarse_commands

    def fine_limit(self, coverage):
        return self.final_delta if coverage >= self.shrink_coverage else self.fine_delta

    def json(self):
        return asdict(self)


def contract(name='legacy'):
    if name == 'legacy':
        return ControlContract()
    if name == 'expanded-v1':
        return ControlContract(name=name, fine_delta=.010, final_delta=.006, fine_commands=6)
    if name == 'adaptive-v2':
        return ControlContract(name=name, fine_delta=.010, final_delta=.006,
                               fine_commands=6, short_prefix_coverage=.82)
    if name in ('adaptive-v3','adaptive-v4','adaptive-v5','adaptive-v6'):
        return ControlContract(name=name, fine_delta=.010, final_delta=.006,
                               fine_commands=6, short_prefix_coverage=.82)
    raise ValueError(f'Unknown control contract: {name}')

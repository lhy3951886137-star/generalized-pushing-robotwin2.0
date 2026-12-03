"""Shared constants, shape taxonomy, seed allocation and atomic I/O."""
import hashlib
import json
from pathlib import Path

PROFILE = 'adaptive-v6'
HORIZON = 6
MAX_REPLANS = 20

# Seven training shapes (each gets its own specialist first, then merged into G-merged).
# Three held-out shapes never enter demonstrations or DAgger; evaluated zero-shot only.
TRAIN_SHAPES = ('T', 'L', 'cross', 'rectangle', 'square', 'triangle', 'pentagon')
HELD_OUT = ('trapezoid', 'hexagon', 'asymmetric')
ORDER = TRAIN_SHAPES + HELD_OUT

FORMAL20 = tuple(range(510000, 510010)) + tuple(range(530000, 530010))
CODEX_DEV16 = tuple(range(79200000, 79200016))
PROTECTED = (
    frozenset(FORMAL20)
    | frozenset(range(511000, 511010))
    | frozenset((68000035, 68000065, 68000150, 68000200, 68000495, 68000505, 68000620, 68000750))
)
SEED_BLOCKS = {'catlab': 85000000, 'a800': 87000000}
PURPOSES = dict(
    teacher_gate=0,
    demos=100000,
    dagger=200000,
    dev=800000,
    dev_teacher=900000,
    reset_teacher=1000000,
    multi_object=1100000,
)


def seed_for(block, purpose, shape, index, round_index=0):
    """Deterministic, disjoint seed for every (host, purpose, shape, round, episode)."""
    if purpose == 'multi_object':
        if not 0 <= index < 1000:
            raise ValueError('At most 1000 multi-object evaluation episodes')
        return block + PURPOSES[purpose] + int(round_index) * 1000 + index
    shape_index = ORDER.index(shape)
    if purpose == 'dagger':
        if not 1 <= round_index <= 4 or not 0 <= index < 10000:
            raise ValueError('DAgger rounds are 1..4 with fewer than 10000 episodes per shape')
        return block + PURPOSES[purpose] + round_index * 100000 + shape_index * 10000 + index
    if purpose == 'demos':
        if not 0 <= index < 10000:
            raise ValueError('At most 10000 demonstration attempts per shape')
        return block + PURPOSES[purpose] + shape_index * 10000 + index
    if not 0 <= index < 1000:
        raise ValueError('At most 1000 episodes per shape for this purpose')
    return block + PURPOSES[purpose] + shape_index * 1000 + index


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b''):
            digest.update(block)
    return digest.hexdigest()

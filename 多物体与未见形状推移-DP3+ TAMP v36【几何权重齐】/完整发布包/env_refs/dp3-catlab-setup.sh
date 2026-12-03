#!/usr/bin/env bash
# catlab setup: freeze validated teacher stack locally, run CPU preflight, build demos-T.npz from
# the 2,504 recorded v3 teacher episodes already on catlab, and configure idle-GPU multi-card queue.
set -euo pipefail
b="$HOME/pointworld-robotwin"
r="$b/dp3-dagger-v2-20261125"
python="$HOME/miniconda3/envs/RoboTwin/bin/python"
mkdir -p "$r/source" "$r/data" "$r/logs" "$r/reports"
tar -xzf "$r/pointworld_dp3.tgz" -C "$r/source"

python3 - "$b" "$r" <<'PY'
from pathlib import Path
import hashlib, json, os, shutil, sys

b, r = map(Path, sys.argv[1:])
tree = r / 'teacher-frozen'
layers = [b / 'control-aligned-teacher-v3/source', b / 'control-phase1-v6/source', b]
packages = ('pointworld_robotwin', 'pointworld_robotwin_train', 'pointworld_robotwin_v2')

if not (r / 'teacher-frozen.json').exists():
    for layer in reversed(layers):
        for package in packages:
            src_dir = layer / package
            if not src_dir.is_dir():
                continue
            for source in sorted(src_dir.glob('*.py')):
                target = tree / package / source.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
    manifest = {}
    for path in sorted(tree.rglob('*.py')):
        relative = path.relative_to(tree)
        first = next(layer / relative for layer in layers if (layer / relative).is_file())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == hashlib.sha256(first.read_bytes()).hexdigest(), relative
        manifest[str(relative)] = digest
    (r / 'teacher-frozen.json').write_text(json.dumps(dict(
        layers=[str(x) for x in layers],
        files=manifest,
        modules=len(manifest),
        note='exact resolution order teacher-v3 > control-v6 > base',
    ), indent=2))

info = json.loads((r / 'teacher-frozen.json').read_text())
print('teacher_frozen_modules', info['modules'])
PY

export PYTHONPATH="$r/source:$r/teacher-frozen:$b/robotwin-v2:$HOME/RoboTwin"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
cd "$b/robotwin-v2"

echo "== Running CPU preflight =="
CUDA_VISIBLE_DEVICES='' nice -n 10 "$python" -m pointworld_dp3.preflight \
    --output "$r/preflight.json" > "$r/preflight.log" 2>&1 || { tail -n 40 "$r/preflight.log"; exit 3; }
tail -n 6 "$r/preflight.log"

if [[ ! -f "$r/data/demos-T.json" ]]; then
    echo "== Building demos-T.npz from 2,504 recorded v3 teacher episodes =="
    CUDA_VISIBLE_DEVICES='' nice -n 10 "$python" -m pointworld_dp3.dataset recorded \
        --audit "$b/pointcloud-flow-pilot-v3/training/pilot-audit.json" \
        --output "$r/data/demos-T.npz" --workers 16 \
        > "$r/logs/demos-T.log" 2>&1 || { tail -n 40 "$r/logs/demos-T.log"; exit 4; }
fi
cat "$r/data/demos-T.json"

python3 - "$b" "$r" <<'PY'
from pathlib import Path
import json, os, sys

b, r = map(Path, sys.argv[1:])
home = Path.home()
cores = os.cpu_count() or 16
settings = dict(
    host='catlab',
    seed_block=85000000,
    gpus=None,
    workers_per_gpu=6,
    max_workers=min(18, max(6, cores // 3)),
    cpu_jobs=4,
    python=str(home / 'miniconda3/envs/RoboTwin/bin/python'),
    cwd=str(b / 'robotwin-v2'),
    robotwin=str(b / 'robotwin-v2'),
    pythonpath=[str(r / 'source'), str(r / 'teacher-frozen'), str(b / 'robotwin-v2'), str(home / 'RoboTwin')],
    train_device='cuda',
    train_threads=4,
    demos_T=str(r / 'data/demos-T.npz'),
    authorization='2026-11-25 user: use genuinely idle catlab GPUs for DP3+ DAgger -> per-shape -> merge -> multi-object + 4A shield',
)
(r / 'host.json').write_text(json.dumps(settings, indent=2))
print('wrote host.json:', json.dumps(settings))
PY

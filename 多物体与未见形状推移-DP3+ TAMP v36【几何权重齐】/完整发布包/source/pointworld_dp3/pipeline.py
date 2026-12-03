"""Bounded multi-GPU supervisor for the full DP3+ DAgger -> Per-Shape -> Merge -> Multi-Object pipeline.

Uses ALL genuinely idle GPUs (memory<2048MiB, util<=10%, no compute process, two 30s samples,
re-checked under the shared `/tmp/pw-direction-v2-<uuid>.lock` flock). Never evicts any user job.

Stages:
  1. T-shape Core: DP3+ R0 on 2504 recorded v3 teacher episodes + up to 3 closed-loop DAgger
     rounds (beta 0.5 -> 0.25 -> 0.0). Evaluates CODEX_DEV16 & FORMAL20.
  2. Separate Per-Shape Specialists: For each of the 6 other shapes (L, cross, rectangle, square,
     triangle, pentagon), runs teacher gate -> teacher demos -> specialist R0 -> up to 2 rounds
     of per-shape closed-loop DAgger, fully in parallel across idle GPUs!
  3. Unified Multi-Shape Merge: Combines all 7 shapes' data into a higher-capacity G-merged
     (width=320, depth=5), evaluates on all 7 shapes + T FORMAL20, runs 1 targeted polish DAgger
     round on any shape trailing its specialist, and tests zero-shot on 3 held-out shapes.
  4. Multi-Object Sequential Pushing + PointWorld 4A Safety Shield: Evaluates 2-object and
     3-object mixed-shape sequential pushing with Geometric-Only vs Geometric+4A Safety Shield.
"""
import argparse
import csv
from datetime import datetime, time as wall_time, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from pointworld_dp3.common import (
    CODEX_DEV16, FORMAL20, HELD_OUT, ORDER, TRAIN_SHAPES, atomic, seed_for,
)

DEV_GATE, FORMAL_GATE = 11, 14
BETA = {1: .5, 2: .25, 3: 0.}
BUDGET = dict(
    dagger_T=240,
    teacher_gate=20,
    demos_shape=200,
    dagger_shape=100,
    held_out=12,
    multi_object=12,
)
NOMINAL_MIB = 3000


class Halt(Exception):
    """Orderly stop triggered by a gate or explicit stop file."""


def hardware():
    cards = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu', '--format=csv,noheader,nounits'],
        text=True,
    )
    apps = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'],
        text=True,
    )
    processes = {}
    for row in csv.reader(apps.splitlines()):
        if len(row) != 3:
            continue
        try:
            used = int(row[2])
        except ValueError:
            used = None
        table = processes.setdefault(row[0].strip(), {})
        pid = int(row[1])
        table[pid] = used if table.get(pid) is None or used is None else max(table[pid], used)
    return {
        int(i): dict(uuid=u.strip(), memory_mib=int(m), utilization=int(v), processes=processes.get(u.strip(), {}))
        for i, u, m, v in csv.reader(cards.splitlines())
    }


def tally(folders):
    rows = [json.loads(p.read_text()) for folder in folders for p in sorted(Path(folder).glob('*/trial.json'))]
    statuses = {}
    for row in rows:
        statuses[row['status']] = statuses.get(row['status'], 0) + 1
    return dict(
        episodes=len(rows),
        successes=sum(bool(r['success']) for r in rows),
        errors=statuses.get('error', 0),
        statuses=statuses,
        mean_replans=sum(r['steps'] for r in rows) / len(rows) if rows else None,
        student_holds=sum(r.get('student_holds', 0) for r in rows),
        student_retracts=sum(r.get('student_retracts', 0) for r in rows),
        seeds_succeeded=sorted(r['seed'] for r in rows if r['success']),
    )


def tally_multi(folder):
    rows = [json.loads(p.read_text()) for p in sorted(Path(folder).glob('*/trial.json'))]
    if not rows:
        return dict(episodes=0, all_success=0, mean_objects_succeeded=0., errors=0)
    return dict(
        episodes=len(rows),
        all_success=sum(bool(r['all_success']) for r in rows),
        mean_objects_succeeded=sum(r['objects_succeeded'] for r in rows) / len(rows),
        total_objects=sum(r['n_objects'] for r in rows),
        total_objects_succeeded=sum(r['objects_succeeded'] for r in rows),
        errors=sum(r['status'] == 'error' for r in rows),
        geo_vetoes=sum(r.get('geo_vetoes', 0) for r in rows),
        shield4a_queries=sum(r.get('shield4a_queries', 0) for r in rows),
        shield4a_vetoes=sum(r.get('shield4a_vetoes', 0) for r in rows),
        bystander_disturbances_over_10mm=sum(r.get('bystander_disturbances_over_10mm', 0) for r in rows),
    )


def episodes(block, purpose, shape, count, pattern, round_index=0):
    rows = []
    for k in range(count):
        seed = seed_for(block, purpose, shape, k, round_index)
        if pattern == 'benchmark' or (pattern == 'mixed' and k % 2) or (pattern == 'demo' and k % 5 == 4):
            rows.append(dict(seed=seed, scene='benchmark', hard=False))
        else:
            rows.append(dict(seed=seed, scene='teacher', hard=bool((k // 2) % 2 if pattern == 'mixed' else k % 2)))
    return rows


class Group:
    def __init__(self):
        self.jobs, self.folders = [], []


class Queue:
    def __init__(self, root, config):
        self.root, self.config = root, config
        self.active, self.locks, self.streak, self.unused = [], {}, {}, {}
        self.deadline = time.monotonic() + 7 * 86400
        self.done, self.failed = [], []
        (root / 'logs').mkdir(exist_ok=True)

    def base(self):
        return ['nice', '-n', '10', self.config['python'], '-u', '-m']

    def prepare_job(self):
        meshes = self.root / 'assets/meshes'
        goals = self.root / 'assets/goals'
        return dict(
            label='prepare/meshes', kind='cpu', exclusive=False,
            done=lambda: all((meshes / f'{s}-0.obj').exists() and (goals / f'{s}-0.obj').exists() for s in ORDER),
            command=[*self.base(), 'pointworld_dp3.rollout', '--root', str(self.root),
                     '--robotwin', self.config['robotwin'], '--prepare'],
        )

    def train_job(self, name, data, shapes=None, steps=None, width=256, depth=4):
        output = self.root / 'policies' / name
        command = [
            *self.base(), 'pointworld_dp3.train', '--output', str(output),
            '--data', *map(str, data), '--device', self.config['train_device'],
            '--threads', str(self.config.get('train_threads', 4)),
            '--width', str(width), '--depth', str(depth),
        ]
        if shapes:
            command += ['--shapes', *shapes]
        use_steps = steps or self.config.get('train_steps')
        if use_steps:
            command += ['--steps', str(use_steps)]
        return dict(
            label='train/' + name,
            kind='cpu' if self.config['train_device'] == 'cpu' else 'gpu',
            exclusive=True,
            command=command,
            done=lambda: (output / 'state').exists() and (output / 'state').read_text().strip() == 'complete',
        )

    def merge_job(self, name, folders, source):
        output = self.root / 'data' / f'{name}.npz'
        return dict(
            label='merge/' + name, kind='cpu', exclusive=False,
            done=lambda: output.exists() and output.with_suffix('.json').exists(),
            command=[*self.base(), 'pointworld_dp3.dataset', 'merge', '--folders', *map(str, folders),
                     '--output', str(output), '--source', str(source)],
        )

    def rollouts(self, name, shape, rows, shard, **spec):
        group = Group()
        for index in range(0, len(rows), shard):
            folder = self.root / 'rollouts' / name / shape / str(index // shard)
            folder.mkdir(parents=True, exist_ok=True)
            value = dict(spec, shape=shape, episodes=rows[index:index + shard])
            path = folder / 'spec.json'
            if path.exists() and json.loads(path.read_text()) != value:
                raise ValueError(f'{path}: rollout specification changed; use a new name')
            atomic(path, value)
            count = len(value['episodes'])
            group.folders.append(folder)
            group.jobs.append(dict(
                label=f'rollout/{name}/{shape}/{index // shard}',
                kind='gpu', exclusive=False,
                done=lambda folder=folder, count=count: len(list(folder.glob('*/trial.json'))) == count,
                command=[*self.base(), 'pointworld_dp3.rollout', '--root', str(self.root),
                         '--robotwin', self.config['robotwin'], '--spec', str(path),
                         '--output', str(folder), '--max-new', '6'],
            ))
        return group

    def multi_object_job(self, name, policy, n_objects, seeds, shapes, shield_4a=False):
        folder = self.root / 'rollouts' / 'multi-object' / name
        folder.mkdir(parents=True, exist_ok=True)
        command = [
            *self.base(), 'pointworld_dp3.multi_object',
            '--root', str(self.root), '--robotwin', self.config['robotwin'],
            '--policy', str(self.root / 'policies' / policy / 'best.pt'),
            '--output', str(folder), '--n-objects', str(n_objects),
            '--seeds', *map(str, seeds), '--shapes', *shapes, '--max-new', '4',
        ]
        if shield_4a:
            command.append('--shield-4a')
        return folder, dict(
            label=f'multi/{name}', kind='gpu', exclusive=shield_4a,
            done=lambda folder=folder, count=len(seeds): len(list(folder.glob('*/trial.json'))) == count,
            command=command,
        )

    def student(self, name, shape, rows, policy, shard=4):
        return self.rollouts(name, shape, rows, shard, actor='student',
                             policy=str(self.root / 'policies' / policy / 'best.pt'))

    def dev(self, policy, shape, teacher_scenes=True):
        block = self.config['seed_block']
        seeds = CODEX_DEV16 if shape == 'T' else [seed_for(block, 'dev', shape, k) for k in range(16)]
        groups = {
            'benchmark': self.student(
                f'dev/{policy}/benchmark', shape,
                [dict(seed=s, scene='benchmark', hard=False) for s in seeds], policy,
            ),
        }
        if teacher_scenes:
            groups['teacher_scene'] = self.student(
                f'dev/{policy}/teacher-scene', shape,
                episodes(block, 'dev_teacher', shape, 16, 'teacher'), policy,
            )
        return groups

    # ---- scheduling -------------------------------------------------------
    def state(self, value):
        (self.root / 'state').write_text(value + '\n')

    def stop_requested(self):
        return (self.root / 'stop').exists()

    def launch(self, job, gpu=None, uuid=''):
        stream = (self.root / 'logs' / (job['label'].replace('/', '-') + '.log')).open('a')
        env = dict(
            os.environ, PYTHONPATH=':'.join(self.config['pythonpath']), CUDA_VISIBLE_DEVICES=uuid,
            OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONUNBUFFERED='1',
        )
        proc = subprocess.Popen(
            job['command'], env=env, cwd=self.config['cwd'], stdout=stream,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
        self.active.append(dict(job=job, proc=proc, gpu=gpu, stream=stream))
        print('START', job['label'], 'gpu' if gpu is not None else 'cpu', gpu, proc.pid, flush=True)

    def stop_owned(self):
        for task in self.active:
            if task['proc'].poll() is None:
                os.killpg(task['proc'].pid, signal.SIGTERM)
        for task in self.active:
            try:
                task['proc'].wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(task['proc'].pid, signal.SIGKILL)
            task['stream'].close()
        self.active.clear()

    def reap(self, queue):
        for task in list(self.active):
            code = task['proc'].poll()
            if code is None:
                continue
            task['stream'].close()
            self.active.remove(task)
            job = task['job']
            if code == 75 or (code == 0 and not job['done']()):
                if code == 0:
                    job['attempts'] = job.get('attempts', 0) + 1
                if job.get('attempts', 0) < 3:
                    queue.append(job)
                    continue
                code = 'incomplete'
            if code == 0:
                self.done.append(job['label'])
                print('DONE', job['label'], flush=True)
                continue
            job['attempts'] = job.get('attempts', 0) + 1
            with (self.root / 'failures.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(
                    label=job['label'], exit_code=code, attempt=job['attempts'], time=time.time(),
                )) + '\n')
            if job['attempts'] < 3:
                queue.append(job)
            else:
                self.failed.append(job['label'])
                print('FAILED', job['label'], code, flush=True)

    def idle(self, row):
        return row['memory_mib'] < 2048 and row['utilization'] <= 10 and not row['processes']

    def effective_max_gpus(self, now=None):
        if self.config.get('host') != 'catlab' and 'daytime_max_gpus' not in self.config:
            return self.config.get('max_gpus')
        try:
            beijing = ZoneInfo('Asia/Shanghai')
        except ZoneInfoNotFoundError:
            beijing = timezone(timedelta(hours=8))
        if now is None:
            now = datetime.now(beijing)
        elif now.utcoffset() is not None:
            now = now.astimezone(beijing)
        if wall_time(7, 45) <= now.time() < wall_time(22):
            return int(self.config.get('daytime_max_gpus', 1))
        return self.config.get('nighttime_max_gpus')

    def foreign_mib(self, gpu, row):
        own = 0
        for task in self.active:
            if task['gpu'] == gpu:
                used = row['processes'].get(task['proc'].pid)
                own += NOMINAL_MIB if used is None else used
        return row['memory_mib'] - own

    def run(self, jobs, phase):
        queue = [job for job in jobs]
        self.state(phase)
        before = set(self.failed)
        allowed = self.config.get('gpus')
        per_card = int(self.config.get('workers_per_gpu', 4))
        max_workers = int(self.config.get('max_workers', 16))
        while queue or self.active:
            if time.monotonic() > self.deadline:
                self.stop_owned()
                raise Halt('seven_day_deadline')
            self.reap(queue)
            for job in list(queue):
                if job['done']():
                    queue.remove(job)
                    self.done.append(job['label'] + '@already_complete')
            stopping = self.stop_requested()
            snapshot = hardware()
            max_gpus = self.effective_max_gpus()
            notes = {}
            if not stopping:
                cpu_running = sum(t['gpu'] is None for t in self.active)
                for job in [j for j in queue if j['kind'] == 'cpu'][:max(0, int(self.config.get('cpu_jobs', 2)) - cpu_running)]:
                    queue.remove(job)
                    self.launch(job)
            for gpu, row in sorted(snapshot.items()):
                if allowed is not None and gpu not in allowed:
                    continue
                on_card = [t for t in self.active if t['gpu'] == gpu]
                mine = len(on_card)
                has_exclusive = any(t['job'].get('exclusive', False) for t in on_card)
                if gpu not in self.locks:
                    self.streak[gpu] = self.streak.get(gpu, 0) + 1 if self.idle(row) else 0
                if max_gpus is not None:
                    active_gpus = sorted({t['gpu'] for t in self.active if t['gpu'] is not None})
                    if len(active_gpus) >= max_gpus and gpu not in active_gpus[:max_gpus]:
                        continue
                pending = [j for j in queue if j['kind'] == 'gpu']
                if stopping or not pending or has_exclusive:
                    continue
                if gpu not in self.locks:
                    if self.streak[gpu] < 2:
                        continue
                    handle = Path('/tmp', 'pw-direction-v2-' + row['uuid'] + '.lock').open('a')
                    try:
                        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        handle.close()
                        notes[gpu] = 'locked by another project queue'
                        continue
                    if not self.idle(hardware()[gpu]):
                        handle.close()
                        self.streak[gpu] = 0
                        continue
                    self.locks[gpu] = handle
                elif self.foreign_mib(gpu, row) >= 2048:
                    notes[gpu] = 'memory used by another process; no new worker'
                    continue
                # Prefer exclusive jobs on empty cards; pack non-exclusive rollout jobs up to per_card
                total_gpu_active = sum(t['gpu'] is not None for t in self.active)
                if mine == 0 and any(j.get('exclusive', False) for j in pending) and total_gpu_active < max_workers:
                    ex_job = next(j for j in pending if j.get('exclusive', False))
                    queue.remove(ex_job)
                    self.launch(ex_job, gpu, row['uuid'])
                    continue
                non_ex = [j for j in pending if not j.get('exclusive', False)]
                room = min(per_card - mine, max_workers - total_gpu_active)
                for job in non_ex[:max(0, room)]:
                    queue.remove(job)
                    self.launch(job, gpu, row['uuid'])
            active_gpus = {t['gpu'] for t in self.active if t['gpu'] is not None}
            idle_locks = sorted(self.locks.keys() - active_gpus)
            excess_locks = set() if max_gpus is None else set(idle_locks[max(0, max_gpus - len(active_gpus)):])
            for gpu in list(self.locks):
                self.unused[gpu] = 0 if gpu in active_gpus else self.unused.get(gpu, 0) + 1
                if gpu in excess_locks or self.unused[gpu] >= 2:
                    self.locks.pop(gpu).close()
                    self.streak[gpu] = 0
            atomic(self.root / 'progress.json', dict(
                phase=phase,
                queued=[j['label'] for j in queue],
                active=[dict(label=t['job']['label'], pid=t['proc'].pid, gpu=t['gpu']) for t in self.active],
                done=len(self.done),
                failed=self.failed,
                held_gpus=sorted(self.locks),
                notes=notes,
                allowed_gpus=allowed,
                max_gpus=max_gpus,
                idle_streaks=self.streak,
                stop_requested=stopping,
                hardware={g: dict(memory_mib=r['memory_mib'], utilization=r['utilization'], processes=len(r['processes']))
                          for g, r in snapshot.items()},
                idle_rule='memory<2048MiB; util<=10%; no compute process; two 30s samples; recheck under UUID flock',
                waiting_for_idle_gpu=bool(queue and not self.active),
                updated_unix=time.time(),
            ))
            if stopping and not self.active:
                raise Halt('stopped_by_request')
            if queue or self.active:
                time.sleep(30)
        return sorted(set(self.failed) - before)

    def require(self, jobs, phase):
        failed = self.run(jobs, phase)
        if failed:
            atomic(self.root / 'reports/blocked.json', dict(phase=phase, failed_jobs=failed, time=time.time()))
            raise Halt('worker_failed_in_' + phase)


def report(q, name, value):
    atomic(q.root / 'reports' / f'{name}.json', dict(value, updated_unix=time.time()))


def evaluate_many(q, specs, phase_name):
    """Evaluate a list of (key, policy_name, shape, teacher_scenes) concurrently across all idle GPUs."""
    all_groups = {}
    all_jobs = []
    for key, policy, shape, teacher_scenes in specs:
        groups = q.dev(policy, shape, teacher_scenes)
        all_groups[key] = (policy, shape, groups)
        for g in groups.values():
            all_jobs.extend(g.jobs)
    q.require(all_jobs, phase_name)
    out = {}
    for key, (policy, shape, groups) in all_groups.items():
        res = {name: tally(g.folders) for name, g in groups.items()}
        if any(2 * r['errors'] > r['episodes'] for r in res.values()):
            report(q, f'blocked-{policy}-{shape}', res)
            raise Halt(f'program_errors_while_evaluating_{policy}_on_{shape}')
        best = q.root / 'policies' / policy / 'best.json'
        res['offline'] = json.loads(best.read_text()) if best.exists() else None
        res['dev_gate_passed'] = res['benchmark']['successes'] >= DEV_GATE and res['benchmark']['errors'] == 0
        out[key] = res
    return out


def stage1_t_core(q):
    cfg, root, block = q.config, q.root, q.config['seed_block']
    demos = Path(cfg['demos_T'])
    if not demos.exists():
        raise Halt('missing_demos_T_dataset')
    # Prepare meshes + train T-r0 + validate teacher on this host concurrently!
    check = q.rollouts('teacher-check', 'T', episodes(block, 'teacher_gate', 'T', 16, 'teacher'), 4,
                       actor='teacher', teacher_memory='persistent')
    reset = q.rollouts('label-teacher', 'T', episodes(block, 'reset_teacher', 'T', 16, 'benchmark'), 4,
                       actor='teacher', teacher_memory='fresh')
    q.require([q.prepare_job(), q.train_job('T-r0', [demos])] + check.jobs + reset.jobs,
              'stage1_train_T_r0_and_verify_teacher')
    teacher, label = tally(check.folders), tally(reset.folders)
    memory = 'fresh' if label['successes'] >= 12 and not label['errors'] else 'persistent'
    report(q, 'teacher-check', dict(
        validated_teacher=teacher, teacher_without_plan_memory=label, label_memory=memory,
        note='privileged teacher results; never a student score',
    ))
    if teacher['errors'] or teacher['successes'] < 13:
        raise Halt('teacher_not_reproduced_on_this_host')

    rounds, data, best_formal_policy, best_formal_score = {}, [demos], None, -1
    for index in range(0, 4):
        name = f'T-r{index}'
        if index:
            rows = episodes(block, 'dagger', 'T', cfg.get('budget', {}).get('dagger_T', BUDGET['dagger_T']), 'mixed', index)
            group = q.rollouts(
                f'dagger-r{index}', 'T', rows, 16, actor='mixture', beta=BETA[index], label=True,
                teacher_memory=memory, policy=str(root / 'policies' / f'T-r{index - 1}' / 'best.pt'),
            )
            q.require(group.jobs, f'stage1_dagger_T_round{index}_rollouts')
            q.require([q.merge_job(f'dagger-T-r{index}', group.folders, index)], f'stage1_dagger_T_round{index}_merge')
            data = data + [root / 'data' / f'dagger-T-r{index}.npz']
            q.require([q.train_job(name, data)], f'stage1_dagger_T_round{index}_train')
            rounds[name] = dict(collection=tally(group.folders), beta=BETA[index])
        ev = evaluate_many(q, [('T', name, 'T', True)], f'stage1_eval_{name}')['T']
        rounds.setdefault(name, {}).update(ev)
        if rounds[name]['dev_gate_passed']:
            formal = q.student(f'formal/{name}', 'T',
                               [dict(seed=s, scene='benchmark', hard=False) for s in FORMAL20], name, 4)
            q.require(formal.jobs, f'stage1_formal20_{name}')
            rounds[name]['formal'] = tally(formal.folders)
            f_succ = rounds[name]['formal']['successes']
            passed = f_succ >= FORMAL_GATE and rounds[name]['formal']['errors'] == 0
            rounds[name]['formal_gate_passed'] = passed
            if passed and f_succ > best_formal_score:
                best_formal_score = f_succ
                best_formal_policy = name
        report(q, 'T', dict(
            rounds=rounds, label_memory=memory,
            dev_gate=f'>={DEV_GATE}/16 on CODEX_DEV16, zero errors',
            formal_gate=f'>={FORMAL_GATE}/20 on FORMAL20, zero errors',
            world_model_in_loop=False,
        ))
        # Early stop only when FORMAL20 reaches >=17/20 (or after at least 2 DAgger rounds and >=15/20)
        if best_formal_score >= 17 or (index >= 2 and best_formal_score >= 15):
            break
    ranked = sorted(rounds, key=lambda k: (rounds[k]['benchmark']['successes'], k))
    return dict(
        memory=memory, policy=best_formal_policy or ranked[-1], data=data, rounds=rounds,
        dev_passed=any(r['dev_gate_passed'] for r in rounds.values()),
        formal_passed=best_formal_policy is not None,
    )


def stage2_per_shape_specialists(q, t_outcome):
    """Train a separate dedicated specialist + 1-2 DAgger rounds for EACH other shape in parallel."""
    cfg, root, block = q.config, q.root, q.config['seed_block']
    budget = dict(BUDGET, **cfg.get('budget', {}))
    other_shapes = [s for s in TRAIN_SHAPES if s != 'T']

    # 2a. Validate teacher on all 6 other shapes concurrently
    gates = {
        s: q.rollouts('teacher-gate', s, episodes(block, 'teacher_gate', s, budget['teacher_gate'], 'teacher'), 5,
                      actor='teacher', teacher_memory='persistent')
        for s in other_shapes
    }
    q.require([j for g in gates.values() for j in g.jobs], 'stage2_teacher_gate_other_shapes')
    teacher_scores = {s: tally(g.folders) for s, g in gates.items()}
    passing = [s for s in other_shapes if teacher_scores[s]['errors'] == 0
               and teacher_scores[s]['successes'] >= .8 * teacher_scores[s]['episodes']]
    report(q, 'teacher-shapes', dict(
        teacher=teacher_scores, passing=passing,
        gate='>=80% success and zero errors per shape',
        note='privileged teacher results; never a student score',
    ))
    if not passing:
        raise Halt('teacher_below_gate_on_every_other_shape')

    # 2b. Collect demonstrations for all passing shapes concurrently
    demos = {
        s: q.rollouts('demos', s, episodes(block, 'demos', s, budget['demos_shape'], 'demo'), 16,
                      actor='teacher', teacher_memory='persistent', label=True)
        for s in passing
    }
    q.require([j for g in demos.values() for j in g.jobs], 'stage2_collect_demos_per_shape')
    q.require([q.merge_job(f'demos-{s}', demos[s].folders, 0) for s in passing], 'stage2_merge_demos_per_shape')

    # 2c. Train separate per-shape specialists R0 (each on ONLY its own shape's data!)
    shape_data = {'T': list(t_outcome['data'])}
    for s in passing:
        shape_data[s] = [root / 'data' / f'demos-{s}.npz']
    q.require([q.train_job(f'spec-{s}-r0', shape_data[s], shapes=[s]) for s in passing],
              'stage2_train_per_shape_specialists_r0')
    spec_results = {s: {} for s in passing}
    ev0 = evaluate_many(q, [(s, f'spec-{s}-r0', s, False) for s in passing], 'stage2_eval_specialists_r0')
    for s in passing:
        spec_results[s]['r0'] = ev0[s]
    report(q, 'specialists', dict(passing=passing, results=spec_results))

    # 2d. Up to 2 rounds of per-shape closed-loop DAgger (in parallel across shapes!)
    best_spec = {'T': dict(policy=t_outcome['policy'],
                           dev=t_outcome['rounds'][t_outcome['policy']]['benchmark']['successes'])}
    active_shapes = list(passing)
    for r_idx in (1, 2):
        need_round = [
            s for s in active_shapes
            if spec_results[s][f'r{r_idx - 1}']['benchmark']['successes'] < 14
        ]
        if not need_round:
            break
        dag_groups = {
            s: q.rollouts(
                f'dagger-spec-{s}-r{r_idx}', s,
                episodes(block, 'dagger', s, budget['dagger_shape'], 'mixed', r_idx), 16,
                actor='mixture', beta=BETA[r_idx], label=True, teacher_memory=t_outcome['memory'],
                policy=str(root / 'policies' / f'spec-{s}-r{r_idx - 1}' / 'best.pt'),
            )
            for s in need_round
        }
        q.require([j for g in dag_groups.values() for j in g.jobs], f'stage2_dagger_r{r_idx}_rollouts')
        q.require([q.merge_job(f'dagger-{s}-r{r_idx}', dag_groups[s].folders, r_idx) for s in need_round],
                  f'stage2_dagger_r{r_idx}_merge')
        for s in need_round:
            shape_data[s] = shape_data[s] + [root / 'data' / f'dagger-{s}-r{r_idx}.npz']
        q.require([q.train_job(f'spec-{s}-r{r_idx}', shape_data[s], shapes=[s]) for s in need_round],
                  f'stage2_train_specialists_r{r_idx}')
        ev_r = evaluate_many(q, [(s, f'spec-{s}-r{r_idx}', s, False) for s in need_round],
                             f'stage2_eval_specialists_r{r_idx}')
        for s in need_round:
            spec_results[s][f'r{r_idx}'] = dict(collection=tally(dag_groups[s].folders), beta=BETA[r_idx], **ev_r[s])
        report(q, 'specialists', dict(passing=passing, results=spec_results))

    for s in passing:
        best_r = max(spec_results[s], key=lambda rk: (spec_results[s][rk]['benchmark']['successes'], rk))
        best_spec[s] = dict(policy=f'spec-{s}-{best_r}',
                            dev=spec_results[s][best_r]['benchmark']['successes'])
    report(q, 'specialists', dict(passing=passing, results=spec_results, best_per_shape=best_spec))
    return dict(shapes=['T'] + passing, shape_data=shape_data, best_spec=best_spec)


def stage3_unified_merge(q, t_outcome, s2):
    """Merge all per-shape datasets into one higher-capacity unified generalist G-merged."""
    cfg, root, block = q.config, q.root, q.config['seed_block']
    budget = dict(BUDGET, **cfg.get('budget', {}))
    shapes = s2['shapes']
    all_data = []
    for s in shapes:
        all_data.extend(s2['shape_data'][s])

    # Higher-capacity unified generalist (width=320, depth=5, 50k steps)
    q.require([q.train_job('G-merged-r0', all_data, steps=50000, width=320, depth=5)], 'stage3_train_G_merged_r0')
    ev_g0 = evaluate_many(q, [(s, 'G-merged-r0', s, False) for s in shapes], 'stage3_eval_G_merged_r0')
    formal_g0 = q.student('formal/G-merged-r0', 'T',
                          [dict(seed=s, scene='benchmark', hard=False) for s in FORMAL20], 'G-merged-r0', 4)
    q.require(formal_g0.jobs, 'stage3_formal20_G_merged_r0')
    g0_formal = tally(formal_g0.folders)

    final_policy = 'G-merged-r0'
    final_eval = ev_g0
    final_formal = g0_formal

    # If any shape trails its per-shape specialist by >1/16, run 1 targeted polish DAgger round!
    weak = [s for s in shapes if ev_g0[s]['benchmark']['successes'] < s2['best_spec'][s]['dev'] - 1]
    if weak:
        dag_polish = {
            s: q.rollouts(
                f'dagger-G-polish-{s}', s,
                episodes(block, 'dagger', s, budget['dagger_shape'], 'mixed', 3 if s != 'T' else 4), 16,
                actor='mixture', beta=.25, label=True, teacher_memory=t_outcome['memory'],
                policy=str(root / 'policies' / 'G-merged-r0' / 'best.pt'),
            )
            for s in weak
        }
        q.require([j for g in dag_polish.values() for j in g.jobs], 'stage3_polish_dagger_rollouts')
        q.require([q.merge_job('dagger-G-polish', [f for g in dag_polish.values() for f in g.folders], 3)],
                  'stage3_polish_dagger_merge')
        all_data_polish = all_data + [root / 'data' / 'dagger-G-polish.npz']
        q.require([q.train_job('G-merged-r1', all_data_polish, steps=50000, width=320, depth=5)],
                  'stage3_train_G_merged_r1')
        ev_g1 = evaluate_many(q, [(s, 'G-merged-r1', s, False) for s in shapes], 'stage3_eval_G_merged_r1')
        formal_g1 = q.student('formal/G-merged-r1', 'T',
                              [dict(seed=s, scene='benchmark', hard=False) for s in FORMAL20], 'G-merged-r1', 4)
        q.require(formal_g1.jobs, 'stage3_formal20_G_merged_r1')
        g1_formal = tally(formal_g1.folders)
        if sum(ev_g1[s]['benchmark']['successes'] for s in shapes) >= sum(ev_g0[s]['benchmark']['successes'] for s in shapes):
            final_policy, final_eval, final_formal = 'G-merged-r1', ev_g1, g1_formal

    # Zero-shot evaluation on 3 held-out unseen shapes
    zero_groups = {}
    zero_jobs = []
    for s in HELD_OUT:
        rows = [dict(seed=seed_for(block, 'dev', s, k), scene='benchmark', hard=False) for k in range(budget['held_out'])]
        g = q.student(f'held-out/{final_policy}', s, rows, final_policy, 4)
        zero_groups[s] = g
        zero_jobs.extend(g.jobs)
    q.require(zero_jobs, 'stage3_zero_shot_held_out')
    zero = {s: tally(g.folders) for s, g in zero_groups.items()}

    comparison = {}
    for s in shapes:
        g_succ = final_eval[s]['benchmark']['successes']
        sp_succ = s2['best_spec'][s]['dev']
        comparison[s] = dict(
            specialist_policy=s2['best_spec'][s]['policy'],
            specialist_dev16=sp_succ,
            generalist_dev16=g_succ,
            keeps_specialist_level=g_succ >= sp_succ - 1,
            errors=final_eval[s]['benchmark']['errors'],
        )
    report(q, 'merge', dict(
        final_generalist=final_policy,
        per_shape=comparison,
        formal20_T=final_formal,
        held_out_zero_shot=zero,
        weak_shapes_polished=weak,
        merged=all(v['keeps_specialist_level'] and not v['errors'] for v in comparison.values()),
    ))
    return dict(generalist=final_policy, shapes=shapes)


def stage4_multi_object(q, s3):
    """Multi-object sequential pushing to designated target zones with 4A Safety Shield ablation."""
    cfg, block = q.config, q.config['seed_block']
    budget = dict(BUDGET, **cfg.get('budget', {}))
    policy = s3['generalist']
    shapes = s3['shapes']
    if len(shapes) < 2:
        raise Halt('need_at_least_two_shapes_for_multi_object')
    n_eps = budget['multi_object']
    seeds2 = [seed_for(block, 'multi_object', 'T', k, round_index=2) for k in range(n_eps)]
    seeds3 = [seed_for(block, 'multi_object', 'T', k, round_index=3) for k in range(n_eps)]

    jobs, folders = [], {}
    for n_obj, seeds in ((2, seeds2), (3, seeds3)):
        if len(shapes) < n_obj:
            continue
        for shield_4a in (False, True):
            tag = f'n{n_obj}-{"shield4a" if shield_4a else "geo-only"}'
            # Check if 4A checkpoint exists before queuing shield_4a
            if shield_4a:
                ckpt = Path.home() / 'pointworld-robotwin/checkpoints/large-droid+behavior/model-best.pt'
                delta = Path.home() / 'pointworld-robotwin/scale-4a-v1/training/best.pt'
                if not (ckpt.exists() and delta.exists()):
                    continue
            folder, job = q.multi_object_job(tag, policy, n_obj, seeds, shapes, shield_4a=shield_4a)
            folders[tag] = folder
            jobs.append(job)

    q.require(jobs, 'stage4_multi_object_sequential_pushing')
    summary = {tag: tally_multi(folder) for tag, folder in folders.items()}
    report(q, 'multi-object', dict(
        generalist=policy,
        shapes=shapes,
        results=summary,
        note='Sequential multi-object pushing with SE(2)-invariant DP3+ policy; 4A used solely as collision/stability Safety Shield',
    ))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    config = json.loads((root / 'host.json').read_text())
    lock = (root / 'supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    q = Queue(root, config)
    try:
        t_out = stage1_t_core(q)
        if not t_out['dev_passed']:
            raise Halt('T_below_dev_gate_after_dagger_other_shapes_not_started')
        s2 = stage2_per_shape_specialists(q, t_out)
        s3 = stage3_unified_merge(q, t_out, s2)
        stage4_multi_object(q, s3)
        q.state('complete')
    except Halt as halt:
        q.stop_owned()
        q.state(str(halt))
        print('HALT', halt, flush=True)
    except BaseException as exc:
        q.stop_owned()
        atomic(root / 'supervisor-error.json', dict(type=type(exc).__name__, error=str(exc), time=time.time()))
        q.state('supervisor_error_inspect_logs')
        raise


if __name__ == '__main__':
    main()

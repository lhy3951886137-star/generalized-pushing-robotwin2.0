"""Compare archived teacher waypoint units with the student's control caps."""
import argparse
import json
from pathlib import Path

import numpy as np

from pointworld_robotwin_train.geometry import Geometry
from pointworld_robotwin_v2.geometry import Pose, wrap


def audit(manifest_path,source):
    manifest=json.loads(manifest_path.read_text())
    assert manifest['shape']=='T' and manifest['single_object'] and manifest['audit']=='passed'
    raw={file.stem:file for file in (source/'data').glob('*/success-*.npz')}
    geom=Geometry('T'); episodes=[]; displacements=[]; fine_displacements=[]
    coarse_exceed=fine_exceed=total_commands=macros=0
    for name in manifest['files']:
        file=raw[Path(name).stem]
        with np.load(file,allow_pickle=False) as data:
            assert str(data['shape'])=='T' and not bool(data['clutter']) and bool(data['success'])
            poses=data['poses'][:,0]; goal=data['goal']; chosen=data['chosen']; executed=data['executed']
            paths=data['paths'][chosen]
            assert len(chosen)<=20 and len(executed)==len(chosen)
            ec=ef=commands=0
            for i,(path,count) in enumerate(zip(paths,executed)):
                path=path[:int(count)+1]
                delta=np.linalg.norm(np.diff(path,axis=0),axis=1)
                matrix=poses[i]
                pose=Pose(matrix[:2,3],float(np.arctan2(matrix[1,0],matrix[0,0])))
                fine=np.linalg.norm(pose.xy-goal[:2])<.04 and abs(float(wrap(pose.yaw-goal[2])))<.4
                contact=(np.minimum(path[:-1,2],path[1:,2])<.775)&(
                    np.minimum(geom.distance(pose.local(path[:-1,:2])),geom.distance(pose.local(path[1:,:2])))<.025)
                mask=contact&fine
                ec+=int((delta>.02001).sum()); ef+=int((mask&(delta>.00401)).sum())
                displacements.extend(delta.tolist()); fine_displacements.extend(delta[mask].tolist())
                commands+=len(delta)
            coarse_exceed+=ec; fine_exceed+=ef; total_commands+=commands; macros+=len(chosen)
            episodes.append(dict(seed=int(data['seed']),hard=bool(data['hard']),macros=len(chosen),
                commands=commands,commands_over_20mm=ec,fine_contact_commands_over_4mm=ef))
    assert len(episodes)==manifest['episodes']
    return dict(audit='complete',episodes=len(episodes),teacher_macro_transitions=macros,
        teacher_commands=total_commands,mean_commands_per_teacher_macro=total_commands/macros,
        median_teacher_command_mm=1000*float(np.median(displacements)),
        maximum_teacher_command_mm=1000*float(np.max(displacements)),
        teacher_commands_over_student_global_20mm=coarse_exceed,
        fine_contact_commands=len(fine_displacements),
        median_fine_contact_command_mm=1000*float(np.median(fine_displacements)) if fine_displacements else None,
        fine_contact_commands_over_student_4mm=fine_exceed,
        episodes_over_student_absolute_120_command_budget=sum(e['commands']>120 for e in episodes),
        teacher_discount_unit='one archived macro transition; each may contain up to16 commands',
        mppi_discount_unit='one predicted waypoint command, horizon20',
        student_reference='max20mm per command; fine contact max4mm; execute6 orfine4 commands/replan',
        rows=episodes,
        limitation='Archive waypoint-length audit using GT pose as an analogue of the observed-geometry fine/contact test. Not a matched-control physical rollout; differing teacher/student limits do not alone prove the cause of failure. Do not interpolate rigid-body states to fabricate intermediate point-flow labels.')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=audit(args.manifest,args.source)
    from pointworld_robotwin_train.train_shared_heads import write_json
    write_json(args.output,result)
    print(json.dumps({key:value for key,value in result.items() if key!='rows'},indent=2),flush=True)


if __name__=='__main__': main()

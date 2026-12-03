"""Offline calibration audit: ground truth is used only after image fitting."""
import argparse
import json
from pathlib import Path
import numpy as np
from pointworld_robotwin_v2.geometry import PoseEstimator,wrap
from pointworld_robotwin_v2.observation import observe


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('results')
    parser.add_argument('--views',type=int,default=1)
    args=parser.parse_args()
    root=Path(args.results)
    summary=json.loads((root/'summary.json').read_text())
    records=[]
    for trial in summary['episodes']:
        raw=dict(np.load(root/f"seed-{trial['seed']}"/'initial-rgbd.npz'))
        observations=[raw]
        if args.views==2:
            observations.append(dict(np.load(root/f"seed-{trial['seed']}"/'initial-side-rgbd.npz')))
        scene=observe(observations)
        pose=PoseEstimator().estimate(scene['top_points'],scene['cameras'])
        ground_truth=trial['initial_metrics']
        record=dict(seed=trial['seed'],position_error_mm=float(np.linalg.norm(pose.xy-ground_truth['object_xy'])*1000),
                    yaw_error_deg=float(abs(wrap(pose.yaw-ground_truth['object_yaw_rad']))*180/np.pi),
                    visible_top_points=len(scene['top_points']),fit_error_mm=pose.fit_error*1000)
        records.append(record)
        print(json.dumps(record),flush=True)
    report=dict(records=records,mean_position_error_mm=float(np.mean([r['position_error_mm'] for r in records])),
                mean_yaw_error_deg=float(np.mean([r['yaw_error_deg'] for r in records])))
    (root.parent/'v2-perception-audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()

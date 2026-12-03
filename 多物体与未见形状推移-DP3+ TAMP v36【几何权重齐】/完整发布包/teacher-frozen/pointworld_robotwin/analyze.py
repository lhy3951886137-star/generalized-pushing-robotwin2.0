"""Audit real rollout artifacts and produce a compact results figure."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def rotation(angle):
    return np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('results')
    args = parser.parse_args()
    root = Path(args.results)
    summary = json.loads((root/'summary.json').read_text())
    rows = summary['episodes']
    assert summary['status']=='completed'
    assert len(rows)==summary['requested_episodes']
    assert summary['checkpoint']['strict_load']
    assert summary['checkpoint']['missing_keys']==[]
    assert summary['checkpoint']['unexpected_keys']==[]
    diagnostics, details, step_records = [], [], {}
    all_planning = []
    for row in rows:
        trial = root/f"seed-{row['seed']}"
        assert row['status'] in ['success','time_limit','ik_failure'],row
        steps = [json.loads(line) for line in (trial/'steps.jsonl').read_text().splitlines()]
        assert len(steps)==row['replans'] and steps
        assert all(step['planning']['refinements'] for step in steps)
        assert np.isfinite(row['position_error_m']) and np.isfinite(row['yaw_error_deg'])
        assert row['success']==(row['coverage']>=0.9 and abs(row['object_z_m']-0.755)<0.01)
        capture = cv2.VideoCapture(str(trial/'rollout.mp4'))
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        okay, frame = capture.read()
        capture.release()
        assert okay and frames>10 and frame is not None
        initial = row['initial_metrics']
        detail = dict(seed=row['seed'],success=row['success'],status=row['status'],
                      initial_position_error_cm=100*initial['position_error_m'],
                      final_position_error_cm=100*row['position_error_m'],
                      position_improvement_cm=100*(initial['position_error_m']-row['position_error_m']),
                      final_yaw_error_deg=row['yaw_error_deg'],final_coverage=row['coverage'],
                      max_coverage=max(step['metrics']['coverage'] for step in steps),
                      final_iou=row['iou'],replans=row['replans'],video_frames=frames,
                      ik_failures=row['ik_failures'],tracking_error_cm=100*row['tracking_error_m'])
        details.append(detail)
        step_records[row['seed']] = steps
        all_planning.extend(step['planning']['planning_seconds'] for step in steps)
        for index in range(min(3,len(steps))):
            saved = np.load(trial/f'prediction-{index:03d}.npz')
            before = initial if index==0 else steps[index-1]['metrics']
            after = steps[index]['metrics']
            observed = saved['observed'][saved['object_mask']]
            # Scoring only: transport observed T surface points using the actual
            # planar rigid-body displacement. No simulator pose enters planning.
            local_xy = (observed[:,:2]-before['object_xy']) @ rotation(before['object_yaw_rad'])
            actual_xy = local_xy @ rotation(after['object_yaw_rad']).T + after['object_xy']
            actual = np.column_stack([actual_xy,observed[:,2]+after['object_z_m']-before['object_z_m']])
            prediction = saved['predicted_object'][steps[index]['executed']]
            endpoint_error = float(np.linalg.norm(prediction-actual,axis=1).mean())
            diagnostics.append(dict(seed=row['seed'],replan=index,
                                    endpoint_point_error_m=endpoint_error,
                                    predicted_centroid_motion_m=float(np.linalg.norm(prediction.mean(0)-observed.mean(0))),
                                    actual_centroid_motion_m=float(np.linalg.norm(actual.mean(0)-observed.mean(0)))))
    report = dict(audit='PASS',episodes=len(rows),successes=summary['successes'],
                  all_videos_decodable=True,all_models_strictly_loaded=True,
                  mean_initial_position_error_cm=float(np.mean([x['initial_position_error_cm'] for x in details])),
                  mean_final_position_error_cm=float(np.mean([x['final_position_error_cm'] for x in details])),
                  mean_position_improvement_cm=float(np.mean([x['position_improvement_cm'] for x in details])),
                  mean_planning_seconds=float(np.mean(all_planning)),
                  p95_planning_seconds=float(np.quantile(all_planning,0.95)),
                  mean_tracking_error_cm=float(np.mean([x['tracking_error_cm'] for x in details])),
                  total_ik_failures=sum(x['ik_failures'] for x in details),
                  diagnostic_mean_endpoint_error_m=float(np.mean([x['endpoint_point_error_m'] for x in diagnostics])),
                  diagnostic_note='First 3 replans per trial. Prediction at executed command index compared against the observed rigid T displacement after 0.1 s settling, using a planar pose approximation; not the official DROID flow metric.',
                  prediction_diagnostics=diagnostics,episodes_detail=details)
    (root/'audit-and-diagnostics.json').write_text(json.dumps(report,indent=2))
    with (root/'episodes-detailed.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    fig,axes = plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
    seeds = [str(row['seed']) for row in rows]
    x = np.arange(len(rows))
    axes[0,0].bar(x,[row['coverage'] for row in rows],color='#3984b6')
    axes[0,0].axhline(0.9,color='#c4483c',linestyle='--',label='Success threshold 0.90')
    axes[0,0].set(xticks=x,xticklabels=seeds,ylim=(0,1.02),ylabel='Final goal coverage',title=f"Success: {summary['successes']}/{len(rows)} | small-droid + MPPI")
    axes[0,0].legend(frameon=False)
    axes[0,1].bar(x-0.18,[d['initial_position_error_cm'] for d in details],0.36,label='Initial',color='#a7b8c8')
    axes[0,1].bar(x+0.18,[d['final_position_error_cm'] for d in details],0.36,label='Final',color='#3984b6')
    axes[0,1].set(xticks=x,xticklabels=seeds,ylabel='Position error (cm)',title='T origin distance to goal')
    axes[0,1].legend(frameon=False)
    colors = plt.cm.tab10(np.linspace(0,1,len(rows)))
    for row,color in zip(rows,colors):
        positions = np.array([row['initial_metrics']['object_xy']]+[step['metrics']['object_xy'] for step in step_records[row['seed']]])
        axes[1,0].plot(positions[:,0],positions[:,1],color=color,label=str(row['seed']))
        axes[1,0].scatter(*positions[0],color=color,marker='o',s=15)
        # Ground-truth paths are used here for post-evaluation visualization only.
    axes[1,0].set(xlabel='World x (m)',ylabel='World y (m)',title='Actual T motion during evaluation')
    axes[1,0].set_aspect('equal',adjustable='datalim')
    axes[1,0].legend(frameon=False,ncol=2,fontsize=8)
    best = max(rows,key=lambda row:row['coverage'])
    frame = cv2.cvtColor(cv2.imread(str(root/f"seed-{best['seed']}"/'final.png')),cv2.COLOR_BGR2RGB)
    axes[1,1].imshow(frame)
    axes[1,1].axis('off')
    axes[1,1].set_title(f"Best final coverage: {best['coverage']:.3f} | seed {best['seed']}")
    for axis in axes.flat[:3]:
        axis.spines[['top','right']].set_visible(False)
        axis.grid(axis='y',alpha=0.15)
    fig.suptitle('RoboTwin 2.0 custom Push-T | RGB-D -> PointWorld -> MPPI -> physics feedback',fontsize=14)
    fig.savefig(root/'results-overview.png',dpi=160)
    plt.close(fig)
    (root/'representative-video.txt').write_text(str(root/f"seed-{best['seed']}"/'rollout.mp4'))
    print(json.dumps({k:v for k,v in report.items() if k not in ['prediction_diagnostics','episodes_detail']},indent=2))


if __name__=='__main__':
    main()

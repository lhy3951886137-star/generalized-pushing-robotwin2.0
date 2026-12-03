"""Audit completed physical rollouts and compare paired seeds without dropping failures."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('results')
    parser.add_argument('--baseline')
    args=parser.parse_args()
    root=Path(args.results)
    summary=json.loads((root/'summary.json').read_text())
    assert summary['status']=='completed'
    assert len(summary['episodes'])==summary['requested_episodes']
    assert summary['checkpoint']['strict_load']
    assert summary['checkpoint']['missing_keys']==summary['checkpoint']['unexpected_keys']==[]
    manifest=root/'source-sha256.json'
    if manifest.exists():
        for relative,digest in json.loads(manifest.read_text()).items():
            assert hashlib.sha256((root/'source'/relative).read_bytes()).hexdigest()==digest,relative
    details=[]
    fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    for row in summary['episodes']:
        folder=root/f"seed-{row['seed']}"
        steps_file=folder/'steps.jsonl'
        steps=[json.loads(s) for s in steps_file.read_text().splitlines()] if steps_file.exists() else []
        assert len(steps)==row['replans']
        assert bool(row['success'])==bool(row.get('coverage',0)>=.90 and abs(row.get('object_z_m',0)-.755)<.01)
        for step in steps:
            assert step['planning']['refinements']
            assert all(np.isfinite(step['metrics'][key]) for key in ['coverage','position_error_m','yaw_error_deg'])
        video=cv2.VideoCapture(str(folder/'rollout.mp4'))
        declared=int(video.get(cv2.CAP_PROP_FRAME_COUNT)); decoded=0
        while True:
            ok,frame=video.read()
            if not ok: break
            assert frame is not None
            decoded+=1
        video.release()
        assert decoded==declared and decoded>10,(row['seed'],decoded,declared)
        cover=[s['metrics']['coverage'] for s in steps]
        success_by_30=any(s['metrics']['success'] for s in steps[:30])
        detail=dict(seed=row['seed'],success=bool(row['success']),status=row['status'],
                    final_coverage=row.get('coverage'),max_coverage=max(cover,default=0),
                    success_by_30=success_by_30,video_frames=decoded,replans=len(steps),
                    mean_planning_seconds=float(np.mean([s['planning']['planning_seconds'] for s in steps])) if steps else None,
                    mean_tracking_mm=1000*row['tracking_error_m'] if row.get('tracking_error_m') is not None else None,
                    final_position_cm=100*row['position_error_m'] if row.get('position_error_m') is not None else None,
                    final_yaw_deg=row.get('yaw_error_deg'))
        details.append(detail)
        axes[0].plot(np.arange(1,len(steps)+1),cover,label=str(row['seed']))
        axes[1].plot(np.arange(1,len(steps)+1),[100*s['metrics']['position_error_m'] for s in steps])
        axes[2].plot(np.arange(1,len(steps)+1),[s['metrics']['yaw_error_deg'] for s in steps])
    report=dict(audit='PASS',episodes=len(details),successes=sum(d['success'] for d in details),
                successes_by_30=sum(d['success_by_30'] for d in details),all_video_frames_decoded=True,
                source_snapshot_verified=manifest.exists(),details=details)
    assert report['successes']==summary['successes']
    if args.baseline:
        baseline=json.loads((Path(args.baseline)/'summary.json').read_text())
        previous={r['seed']:r for r in baseline['episodes']}
        paired=[r for r in summary['episodes'] if r['seed'] in previous]
        report['paired_comparison']=dict(seeds=[r['seed'] for r in paired],
            baseline_successes=sum(bool(previous[r['seed']]['success']) for r in paired),
            current_successes=sum(bool(r['success']) for r in paired),
            baseline_mean_coverage=float(np.mean([previous[r['seed']]['coverage'] for r in paired])) if paired else None,
            current_mean_coverage=float(np.mean([r['coverage'] for r in paired])) if paired else None,
            note='Same seeds and success criterion; controller, views, candidates, horizons and budget may differ. See settings.')
    axes[0].axhline(.9,color='red',linestyle='--')
    axes[0].set(ylabel='Goal coverage',ylim=(0,1.02),title=f"Success {report['successes']}/{len(details)}")
    axes[1].set(ylabel='Position error (cm)',title='Actual physical block')
    axes[2].set(ylabel='Yaw error (deg)',title='Actual physical block')
    for axis in axes: axis.set_xlabel('Replans'); axis.grid(alpha=.2)
    if len(details)<=10: axes[0].legend(fontsize=7,ncol=2)
    fig.savefig(root/'v2-results.png',dpi=160)
    plt.close(fig)
    (root/'audit-v2.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()

"""Regression checks for pose recovery, robust flow and MPPI scale invariance."""
import unittest
import numpy as np
from pointworld_robotwin_v2.geometry import Pose,template,rotation,rigid_fit,predicted_pose,coverage,wrap
from pointworld_robotwin_v2.mppi import importance_weights,MPPI,landing_collision


class GeometryTests(unittest.TestCase):
    def test_pose_from_corresponding_flow_with_outliers(self):
        rng=np.random.default_rng(7)
        shape=template(.005)
        initial=Pose(np.array([.12,-.04]),.5)
        final=Pose(np.array([.13,-.02]),-.3)
        source=np.column_stack([initial.world(shape),np.full(len(shape),.77)])
        future=np.column_stack([final.world(shape),np.full(len(shape),.77)])
        future[:len(shape)//8,:2]+=rng.normal(0,.06,(len(shape)//8,2))
        recovered=predicted_pose(source,future,initial)
        self.assertLess(np.linalg.norm(recovered.xy-final.xy),1e-6)
        self.assertLess(abs(float(wrap(recovered.yaw-final.yaw))),1e-6)

    def test_coverage_distinguishes_translation_and_half_turn(self):
        goal=Pose(np.zeros(2),.2)
        self.assertAlmostEqual(coverage(goal,goal),1.)
        self.assertLess(coverage(Pose(np.array([.08,0]),.2),goal),.6)
        self.assertLess(coverage(Pose(np.zeros(2),.2+np.pi),goal),.8)

    def test_importance_weights_keep_contrast_for_millimeter_costs(self):
        values=np.array([1.,1.2,1.8,2.,1000.])
        a,_=importance_weights(values)
        b,_=importance_weights(np.r_[values[:-1]*1e-4+.4,1000.])
        np.testing.assert_allclose(a,b,atol=1e-9)
        self.assertGreater(a[0],.85)
        self.assertEqual(a[-1],0.)

    def test_no_feasible_samples_are_rejected_explicitly(self):
        with self.assertRaises(RuntimeError):
            importance_weights([1000.,1001.])

    def test_contact_approach_survives_replanning_and_advances(self):
        observed=np.column_stack([template(.02),np.full(len(template(.02)),.77)])
        class StationaryDynamics:
            def predict(self,paths,current):
                return np.broadcast_to(observed,(len(paths),11,*observed.shape)).copy()
        pose=Pose(np.zeros(2),0.)
        planner=MPPI(StationaryDynamics(),Pose(np.array([0.,.1]),0.),7,
                     lambda paths:np.zeros(len(paths)),samples=8,iterations=1,horizon=10)
        pending=np.array([[.01,-.15,.82],[.02,-.15,.82],[.03,-.15,.82]])
        planner.approach=pending.copy(); planner.approach_pose=pose.xy.copy()
        path,_,info=planner.plan(np.array([0.,-.15,.82]),observed,pose)
        np.testing.assert_allclose(path[1:4],pending,atol=1e-7)
        self.assertEqual(info['contact_mode'],'committed_approach')
        planner.advance(2)
        path,_,_=planner.plan(pending[1],observed,pose)
        np.testing.assert_allclose(path[1],pending[2],atol=1e-7)

    def test_landing_rejects_top_collision_but_allows_side_push(self):
        paths=np.array([[[0.,.04,.82],[0.,.04,.755]],
                        [[.15,.04,.82],[.15,.04,.755]],
                        [[.11,.04,.755],[.085,.04,.755]]])
        np.testing.assert_array_equal(landing_collision(paths,Pose(np.zeros(2),0.)),[True,False,False])

    def test_contact_gate_excludes_above_far_and_t_notch(self):
        import torch
        from pointworld_robotwin_v2.dynamics import swept_contact
        shape=template(.02)
        source=torch.tensor(np.column_stack([shape,np.full(len(shape),.77)]),dtype=torch.float32)
        previous=source[None].repeat(4,1,1)
        p0=torch.tensor([[.13,.04,.755],[.13,.04,.82],[.16,.04,.755],[.06,-.04,.755]])
        p1=torch.tensor([[.085,.04,.755],[.085,.04,.82],[.14,.04,.755],[.06,-.04,.755]])
        tip=torch.tensor([.13,.04,.755])
        result=swept_contact(source,previous,torch.zeros(2),0.,.77,tip[None],p0,p1,tip)
        self.assertEqual(result.tolist(),[True,False,False,False])

    def test_auxiliary_contact_prior_translation_rotation_and_no_contact(self):
        from pointworld_robotwin_v2.contact import contact_rollout
        pose=Pose(np.zeros(2),0.)
        centered=np.array([[0.,-.12,.755],[0.,-.075,.755]])
        end=contact_rollout(centered,pose)[-1]
        self.assertGreater(end.xy[1],.02)
        self.assertLess(abs(end.yaw),1e-6)
        left=centered.copy(); left[:,0]=-.018
        self.assertLess(contact_rollout(left,pose)[-1].yaw,-.03)
        high=centered.copy(); high[:,2]=.82
        np.testing.assert_allclose(contact_rollout(high,pose)[-1].xy,pose.xy)
        hold=np.repeat(centered[-1,None],2,axis=0)
        np.testing.assert_allclose(contact_rollout(hold,pose)[-1].xy,pose.xy)

    def test_precision_phase_limits_pushes_to_four_millimeters(self):
        shape=template(.02)
        observed=np.column_stack([shape,np.full(len(shape),.77)])
        class Dynamics:
            def predict(self,paths,current):
                return np.broadcast_to(observed,(len(paths),11,*observed.shape)).copy()
        checked=[]
        def feasible(paths):
            checked.append(paths.copy())
            return np.zeros(len(paths))
        planner=MPPI(Dynamics(),Pose(np.array([0.,.02]),0.),7,feasible,
                     samples=8,iterations=1,horizon=10,contact_weight=2.,precision=True)
        _,_,info=planner.plan(np.array([0.,-.107,.755]),observed,Pose(np.zeros(2),0.))
        self.assertTrue(info['precision_phase'])
        import json
        json.dumps(info)
        self.assertLessEqual(np.linalg.norm(checked[-1][:,1]-checked[-1][:,0],axis=1).max(),.004001)


if __name__=='__main__':
    unittest.main()

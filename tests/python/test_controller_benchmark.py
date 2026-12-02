import unittest
import numpy as np
from src.experiments.controller_benchmark import actions,initialize,policy,observation_vector
from src.simulation.hunger_tree import BASELINE,PREDATOR_BASELINE,DEFAULTS,episode,decide,FEATURES,PREDATOR_FEATURES
from src.simulation.vision_pilot import setup


class CommonBenchmarkChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.world=setup(dict(resolution=96,solid=[0]*96**2))

    def test_callback_matches_tree_and_does_not_change_scored_physics(self):
        expected=episode(BASELINE,780000000,self.world,dict(DEFAULTS,seconds=2),predator_tree=PREDATOR_BASELINE)
        callback=lambda obs:decide(BASELINE,obs['features'])
        predator=lambda obs:decide(PREDATOR_BASELINE,obs['features'])
        self.assertEqual(expected,episode(callback,780000000,self.world,dict(DEFAULTS,seconds=2),predator_tree=predator))

    def test_neural_action_policies_only_emit_legal_role_actions(self):
        for role,features in [('prey',FEATURES),('predator',PREDATOR_FEATURES)]:
            obs=dict(features={k:(lo+hi)/2 for k,(lo,hi) in features.items()},objects=[])
            genomes=initialize('neural-actions',role,np.random.default_rng(42),4)
            for genome in genomes:self.assertIn(policy(genome,'neural-actions',role)(obs),actions(role))

    def test_movement_is_bounded_and_repeatable(self):
        move=lambda obs:dict(action='move',dx=1.,dy=1.)
        cfg=dict(DEFAULTS,seconds=2,predator=False);trace=[]
        a=episode(move,780000000,self.world,cfg,trace)
        self.assertEqual(a,episode(move,780000000,self.world,cfg))
        for before,after in zip(trace,trace[1:]):
            self.assertLessEqual(np.linalg.norm(np.array(after['prey'])-before['prey']),DEFAULTS['prey_speed']*.1+1e-8)
            self.assertTrue(self.world[0].clear(after['prey']))

    def test_neural_policy_receives_target_direction_and_masks_missing_objects(self):
        obs=dict(features={k:(lo+hi)/2 for k,(lo,hi) in FEATURES.items()},objects=[])
        self.assertEqual(observation_vector(obs,'prey')[-6:].tolist(),[0.]*6)
        obs['objects']=[dict(type='food',distance=5.,relative_position=[3.,4.])]
        np.testing.assert_allclose(observation_vector(obs,'prey')[-6:],[.6,.8,1.,0.,0.,0.])


if __name__=='__main__':unittest.main()

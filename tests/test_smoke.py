import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from demo import driving, learning
from demo.attribution import influence


class DrivingSmoke(unittest.TestCase):
    def test_action_and_replay(self):
        sim = driving.Following(1)
        scene = driving.Scenario(983, 25, 4, 17)
        try:
            raw = sim.reset(scene)
            self.assertEqual(raw[6], 25)
            self.assertEqual(raw[8], -4)
            for action, acceleration in enumerate(driving.ACCELERATIONS):
                np.testing.assert_array_equal(raw, sim.reset(scene))
                sim.advance(action)
                self.assertAlmostEqual(sim.ego.speed, 21 + acceleration / driving.POLICY_HZ, places=5)
                self.assertAlmostEqual(sim.lead.speed, 17, places=5)
            sim.reset(scene)
            for _ in range(driving.POLICY_HZ):
                done, timeout = sim.advance(1)
            self.assertTrue(done and timeout and not sim.collision)
        finally:
            sim.close()

    def test_collect_contract(self):
        config = json.loads(Path("configs/pilot-revised.json").read_text())
        config["episodes"] = dict.fromkeys(config["episodes"], 3)
        data = driving.collect(config)
        self.assertEqual(len(set(data["sample_id"])), len(data["label"]))
        self.assertEqual(len(set(data["seed"])), 3)
        np.testing.assert_array_equal(data["label"], [driving.expert(x) for x in data["raw"]])
        np.testing.assert_allclose(data["x"].mean(axis=0), 0, atol=1e-12)
        np.testing.assert_array_equal(data["x_correlated"][:, :-1], data["x"])
        self.assertEqual(data["hazard_safe"].shape, (3, 3))

    def test_influence_sign_and_scaling(self):
        target = np.tile([0., .3, .7, 1.], (4, 1))
        losses = np.stack((target, -target), axis=-1)
        estimate, *_ = influence(losses, target, 2)
        np.testing.assert_allclose(estimate, [-2 * target.var(ddof=1), 2 * target.var(ddof=1)])

    def test_resume_matches_checkpoint(self):
        torch.set_num_threads(1)
        x = torch.linspace(-1, 1, 40).reshape(10, 4)
        y = torch.arange(10) % 3
        config = {"seed": 41, "lr": 0.001, "checkpoints": [0, 3, 5], "batch": 4}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            learning.train(config, x, y, path)
            model, checkpoint = learning.load(path, 3, 4)
            final, _ = learning.load(path, 5, 4)
            with np.load(path / "minibatches.npz") as file:
                order = [file[str(i)] for i in range(3, 5)]
            replica = learning.resume(model, checkpoint, x, y, order, torch.ones(len(x)), config["lr"])
            torch.testing.assert_close(final(x), replica(x), rtol=0, atol=0)

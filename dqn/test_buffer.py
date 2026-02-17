import pathlib
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.append(str(pathlib.Path(__file__).resolve().parent))
from buffer import ReplayBuffer


class TestReplayBufferTrajectorySampling(unittest.TestCase):
    def _build_buffer(self, buffer_size=32):
        return ReplayBuffer(buffer_size=buffer_size, state_shape=(1,), device="cpu")

    def test_n_step_reward_and_discount_without_terminal(self):
        rb = self._build_buffer()
        rb.add_trajectory(
            states=[[0.0], [1.0], [2.0], [3.0], [4.0]],
            actions=[0, 1, 0, 1],
            rewards=[1.0, 2.0, 3.0, 4.0],
            dones=[False, False, False, True],
        )

        with patch("buffer.torch.randint", side_effect=[torch.tensor([0]), torch.tensor([0])]):
            batch = rb.sample(batch_size=1, n_step=2, gamma=0.9)

        self.assertAlmostEqual(batch["reward"][0].item(), 2.8, places=6)
        self.assertFalse(batch["done"][0].item())
        self.assertAlmostEqual(batch["discount"][0].item(), 0.81, places=6)
        self.assertAlmostEqual(batch["next_state"][0, 0].item(), 2.0, places=6)

    def test_n_step_terminal_cuts_bootstrap(self):
        rb = self._build_buffer()
        rb.add_trajectory(
            states=[[0.0], [1.0], [2.0], [3.0], [4.0]],
            actions=[0, 1, 0, 1],
            rewards=[1.0, 2.0, 3.0, 4.0],
            dones=[False, False, False, True],
        )

        with patch("buffer.torch.randint", side_effect=[torch.tensor([0]), torch.tensor([2])]):
            batch = rb.sample(batch_size=1, n_step=3, gamma=0.9)

        self.assertAlmostEqual(batch["reward"][0].item(), 6.6, places=6)
        self.assertTrue(batch["done"][0].item())
        self.assertAlmostEqual(batch["discount"][0].item(), 0.0, places=6)
        self.assertAlmostEqual(batch["next_state"][0, 0].item(), 4.0, places=6)

    def test_buffer_eviction_by_transition_budget(self):
        rb = self._build_buffer(buffer_size=5)
        rb.add_trajectory(
            states=[[10.0], [11.0], [12.0], [13.0]],
            actions=[0, 0, 0],
            rewards=[1.0, 1.0, 1.0],
            dones=[False, False, True],
        )
        rb.add_trajectory(
            states=[[20.0], [21.0], [22.0], [23.0]],
            actions=[1, 1, 1],
            rewards=[2.0, 2.0, 2.0],
            dones=[False, False, True],
        )

        self.assertEqual(len(rb), 3)

        with patch("buffer.torch.randint", side_effect=[torch.tensor([0]), torch.tensor([0])]):
            batch = rb.sample(batch_size=1, n_step=1, gamma=0.9)

        self.assertAlmostEqual(batch["state"][0, 0].item(), 20.0, places=6)

    def test_invalid_n_step_raises(self):
        rb = self._build_buffer()
        rb.add_trajectory(
            states=[[0.0], [1.0]],
            actions=[0],
            rewards=[1.0],
            dones=[True],
        )

        with self.assertRaises(ValueError):
            rb.sample(batch_size=1, n_step=0, gamma=0.9)


if __name__ == "__main__":
    unittest.main()

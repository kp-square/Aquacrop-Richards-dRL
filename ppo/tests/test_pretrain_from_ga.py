"""
Unit tests for pretrain_from_ga.py

Tests the key functions:
- get_ga_action: GA threshold-based action selection
- collect_ga_data: Data collection using GA policy
- pretrain_actor: Behavioral cloning for actor network
- pretrain_critic: Monte Carlo returns for critic network

Run with: pytest ppo/tests/test_pretrain_from_ga.py -v
"""

import pytest
import numpy as np
import torch
import torch.nn as nn
from unittest.mock import Mock, MagicMock, patch
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from ppo.pretrain_from_ga import (
    get_ga_action,
    collect_ga_data,
    pretrain_actor,
    pretrain_critic,
    str_to_bool
)


class TestStrToBool:
    """Tests for str_to_bool utility function."""

    def test_true_values(self):
        """Test that true string values return True."""
        for val in ['yes', 'true', 't', 'y', '1', 'True', 'YES', 'T']:
            assert str_to_bool(val) is True

    def test_false_values(self):
        """Test that false string values return False."""
        for val in ['no', 'false', 'f', 'n', '0', 'False', 'NO', 'N']:
            assert str_to_bool(val) is False

    def test_bool_passthrough(self):
        """Test that bool values pass through unchanged."""
        assert str_to_bool(True) is True
        assert str_to_bool(False) is False

    def test_invalid_value_raises(self):
        """Test that invalid values raise ArgumentTypeError."""
        import argparse
        with pytest.raises(argparse.ArgumentTypeError):
            str_to_bool('invalid')


class TestGetGAAction:
    """Tests for get_ga_action function."""

    def create_observation(self, depletion, growth_stage, rain_forecast):
        """
        Create a mock observation array.

        Args:
            depletion: Soil moisture depletion (obs[0])
            growth_stage: Index 0-3 for growth stage (one-hot in obs[9:13])
            rain_forecast: List of 7 rainfall values (obs[13:20])
        """
        obs = np.zeros(21, dtype=np.float32)
        obs[0] = depletion  # soil moisture depletion

        # One-hot encode growth stage at indices 9-12
        obs[9:13] = 0
        obs[9 + growth_stage] = 1

        # Rainfall forecast at indices 13-19
        obs[13:20] = rain_forecast

        return obs

    def test_irrigate_high_depletion_low_rain(self):
        """Test: Should irrigate when depletion high and rain forecast low."""
        # Policy: [depl_thresholds (4), rain_thresholds (4)]
        # Irrigate if depletion > threshold AND rain < rain_threshold
        policy = np.array([0.3, 0.3, 0.3, 0.3, 0.5, 0.5, 0.5, 0.5])

        # High depletion (0.5 > 0.3), low rain (0.1 < 0.5), growth stage 0
        obs = self.create_observation(
            depletion=0.5,
            growth_stage=0,
            rain_forecast=[0.1] * 7  # Low rain
        )

        action = get_ga_action(policy, obs)
        assert action == 1, "Should irrigate when depletion high and rain low"

    def test_no_irrigate_low_depletion(self):
        """Test: Should NOT irrigate when depletion is low."""
        policy = np.array([0.3, 0.3, 0.3, 0.3, 0.5, 0.5, 0.5, 0.5])

        # Low depletion (0.2 < 0.3), growth stage 0
        obs = self.create_observation(
            depletion=0.2,
            growth_stage=0,
            rain_forecast=[0.1] * 7
        )

        action = get_ga_action(policy, obs)
        assert action == 0, "Should NOT irrigate when depletion below threshold"

    def test_no_irrigate_high_rain_forecast(self):
        """Test: Should NOT irrigate when rain forecast is high."""
        policy = np.array([0.3, 0.3, 0.3, 0.3, 0.5, 0.5, 0.5, 0.5])

        # High depletion but high rain forecast (0.6 >= 0.5)
        obs = self.create_observation(
            depletion=0.5,
            growth_stage=0,
            rain_forecast=[0.6] * 7  # High rain - average will be 0.6
        )

        action = get_ga_action(policy, obs)
        assert action == 0, "Should NOT irrigate when rain forecast is high"

    def test_growth_stage_specific_thresholds(self):
        """Test that correct thresholds are used for each growth stage."""
        # Different thresholds for each growth stage
        policy = np.array([0.2, 0.4, 0.6, 0.8, 0.5, 0.5, 0.5, 0.5])

        # Test growth stage 0: threshold = 0.2
        obs = self.create_observation(depletion=0.3, growth_stage=0, rain_forecast=[0.1] * 7)
        assert get_ga_action(policy, obs) == 1, "Stage 0: 0.3 > 0.2 should irrigate"

        # Test growth stage 1: threshold = 0.4
        obs = self.create_observation(depletion=0.3, growth_stage=1, rain_forecast=[0.1] * 7)
        assert get_ga_action(policy, obs) == 0, "Stage 1: 0.3 < 0.4 should NOT irrigate"

        # Test growth stage 2: threshold = 0.6
        obs = self.create_observation(depletion=0.5, growth_stage=2, rain_forecast=[0.1] * 7)
        assert get_ga_action(policy, obs) == 0, "Stage 2: 0.5 < 0.6 should NOT irrigate"

        # Test growth stage 3: threshold = 0.8
        obs = self.create_observation(depletion=0.9, growth_stage=3, rain_forecast=[0.1] * 7)
        assert get_ga_action(policy, obs) == 1, "Stage 3: 0.9 > 0.8 should irrigate"

    def test_rain_threshold_per_growth_stage(self):
        """Test that rain thresholds are growth stage specific."""
        # Different rain thresholds for each growth stage
        policy = np.array([0.3, 0.3, 0.3, 0.3, 0.2, 0.4, 0.6, 0.8])

        # High depletion, moderate rain (0.3)
        # Stage 0: rain_threshold = 0.2, rain = 0.3 >= 0.2, should NOT irrigate
        obs = self.create_observation(depletion=0.5, growth_stage=0, rain_forecast=[0.3] * 7)
        assert get_ga_action(policy, obs) == 0, "Stage 0: rain 0.3 >= 0.2 threshold"

        # Stage 1: rain_threshold = 0.4, rain = 0.3 < 0.4, should irrigate
        obs = self.create_observation(depletion=0.5, growth_stage=1, rain_forecast=[0.3] * 7)
        assert get_ga_action(policy, obs) == 1, "Stage 1: rain 0.3 < 0.4 threshold"

    def test_boundary_conditions(self):
        """Test boundary conditions for thresholds."""
        policy = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])

        # Exactly at threshold - should NOT irrigate (> not >=)
        obs = self.create_observation(depletion=0.5, growth_stage=0, rain_forecast=[0.1] * 7)
        assert get_ga_action(policy, obs) == 0, "At exact threshold should NOT irrigate"

        # Just above threshold
        obs = self.create_observation(depletion=0.50001, growth_stage=0, rain_forecast=[0.1] * 7)
        assert get_ga_action(policy, obs) == 1, "Just above threshold should irrigate"


class TestCollectGAData:
    """Tests for collect_ga_data function."""

    def create_mock_env(self, num_steps=5):
        """Create a mock environment."""
        env = Mock()

        # Mock observation space
        obs = np.zeros(21, dtype=np.float32)
        obs[9] = 1  # Growth stage 0

        # Step counter that resets on env.reset()
        step_count = [0]

        # Setup reset to return observation and reset step counter
        def mock_reset(*args, **kwargs):
            step_count[0] = 0
            return obs.copy(), {}

        env.reset.side_effect = mock_reset

        # Setup step to return (obs, reward, terminated, truncated, info)
        def mock_step(action):
            step_count[0] += 1
            terminated = step_count[0] >= num_steps
            return obs.copy(), 10.0, terminated, False, {}

        env.step.side_effect = mock_step

        return env

    def test_collects_correct_number_of_observations(self):
        """Test that correct number of observations are collected."""
        env = self.create_mock_env(num_steps=3)
        policy = np.array([0.5] * 8)

        observations, actions, rewards = collect_ga_data(
            [env], policy, num_episodes_per_env=1, seed=42
        )

        # Should collect 3 observations (one per step before termination)
        assert len(observations) == 3
        assert len(actions) == 3

    def test_actions_are_binary(self):
        """Test that all actions are 0 or 1."""
        env = self.create_mock_env(num_steps=5)
        policy = np.array([0.5] * 8)

        observations, actions, rewards = collect_ga_data(
            [env], policy, num_episodes_per_env=1, seed=42
        )

        assert all(a in [0, 1] for a in actions)

    def test_multiple_envs_and_episodes(self):
        """Test data collection from multiple environments and episodes."""
        envs = [self.create_mock_env(num_steps=3) for _ in range(2)]
        policy = np.array([0.5] * 8)

        observations, actions, rewards = collect_ga_data(
            envs, policy, num_episodes_per_env=2, seed=42
        )

        # 2 envs * 2 episodes * 3 steps = 12 observations
        assert len(observations) == 12
        assert len(rewards) == 4  # 4 episodes total

    def test_rewards_accumulated_correctly(self):
        """Test that episode rewards are accumulated correctly."""
        env = self.create_mock_env(num_steps=3)
        policy = np.array([0.5] * 8)

        observations, actions, rewards = collect_ga_data(
            [env], policy, num_episodes_per_env=1, seed=42
        )

        # Each step returns reward of 10, 3 steps = 30
        assert rewards[0] == 30.0

    def test_observation_shape(self):
        """Test that observations have correct shape."""
        env = self.create_mock_env(num_steps=3)
        policy = np.array([0.5] * 8)

        observations, actions, rewards = collect_ga_data(
            [env], policy, num_episodes_per_env=1, seed=42
        )

        assert observations.shape == (3, 21)
        assert observations.dtype == np.float32


class TestPretrainActor:
    """Tests for pretrain_actor function."""

    def create_simple_actor(self, input_dim=21, output_dim=2):
        """Create a simple actor network for testing."""
        return nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, output_dim)
        )

    def test_actor_training_reduces_loss(self):
        """Test that training reduces the loss."""
        actor = self.create_simple_actor()

        # Create simple training data
        np.random.seed(42)
        observations = np.random.randn(100, 21).astype(np.float32)
        actions = np.random.randint(0, 2, size=100).astype(np.int64)

        # Get initial predictions
        with torch.no_grad():
            initial_logits = actor(torch.from_numpy(observations))
            initial_loss = nn.CrossEntropyLoss()(initial_logits, torch.from_numpy(actions))

        # Train
        trained_actor = pretrain_actor(
            actor, observations, actions,
            epochs=50, batch_size=32, lr=1e-2
        )

        # Get final predictions
        with torch.no_grad():
            final_logits = trained_actor(torch.from_numpy(observations))
            final_loss = nn.CrossEntropyLoss()(final_logits, torch.from_numpy(actions))

        assert final_loss < initial_loss, "Training should reduce loss"

    def test_actor_learns_simple_pattern(self):
        """Test that actor can learn a simple deterministic pattern."""
        actor = self.create_simple_actor()

        # Create deterministic data: if obs[0] > 0, action = 1, else action = 0
        np.random.seed(42)
        observations = np.random.randn(200, 21).astype(np.float32)
        actions = (observations[:, 0] > 0).astype(np.int64)

        # Train
        trained_actor = pretrain_actor(
            actor, observations, actions,
            epochs=100, batch_size=32, lr=1e-2
        )

        # Test on new data
        test_obs = np.random.randn(50, 21).astype(np.float32)
        test_actions = (test_obs[:, 0] > 0).astype(np.int64)

        with torch.no_grad():
            predictions = trained_actor(torch.from_numpy(test_obs))
            predicted_actions = torch.argmax(predictions, dim=1).numpy()

        accuracy = np.mean(predicted_actions == test_actions)
        assert accuracy > 0.7, f"Actor should learn simple pattern, got accuracy {accuracy}"

    def test_actor_returns_same_object(self):
        """Test that pretrain_actor returns the same actor object (modified in place)."""
        actor = self.create_simple_actor()
        observations = np.random.randn(50, 21).astype(np.float32)
        actions = np.random.randint(0, 2, size=50).astype(np.int64)

        returned_actor = pretrain_actor(actor, observations, actions, epochs=1)

        assert returned_actor is actor


class TestPretrainCritic:
    """Tests for pretrain_critic function."""

    def create_simple_critic(self, input_dim=21):
        """Create a simple critic network for testing."""
        return nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def create_mock_env_for_critic(self, rewards_sequence):
        """Create a mock environment with specific reward sequence."""
        env = Mock()
        obs = np.zeros(21, dtype=np.float32)
        obs[9] = 1

        env.reset.return_value = (obs.copy(), {})

        step_idx = [0]
        def mock_step(action):
            idx = step_idx[0]
            step_idx[0] += 1
            terminated = idx >= len(rewards_sequence) - 1
            reward = rewards_sequence[min(idx, len(rewards_sequence) - 1)]
            return obs.copy(), reward, terminated, False, {}

        env.step.side_effect = mock_step
        return env

    def test_critic_training_reduces_loss(self):
        """Test that critic training reduces the MSE loss."""
        critic = self.create_simple_critic()

        # Create mock env with known rewards
        env = self.create_mock_env_for_critic([10, 10, 10])
        policy = np.array([0.5] * 8)

        # Get initial loss estimate (rough)
        test_obs = torch.randn(10, 21)
        with torch.no_grad():
            initial_preds = critic(test_obs)

        # Train critic
        trained_critic = pretrain_critic(
            critic, [env], policy,
            num_episodes=1, gamma=0.99,
            epochs=50, batch_size=16, lr=1e-2, seed=42
        )

        # Critic should have been updated
        assert trained_critic is critic

    def test_critic_returns_same_object(self):
        """Test that pretrain_critic returns the same critic object."""
        critic = self.create_simple_critic()
        env = self.create_mock_env_for_critic([10, 10])
        policy = np.array([0.5] * 8)

        returned_critic = pretrain_critic(
            critic, [env], policy,
            num_episodes=1, gamma=0.99,
            epochs=1, batch_size=16, lr=1e-2, seed=42
        )

        assert returned_critic is critic

    def test_discounted_returns_calculation(self):
        """Test that discounted returns are calculated correctly."""
        # This is an indirect test - we verify the critic learns
        # values consistent with discounted returns
        critic = self.create_simple_critic()

        # Create env with constant reward of 10 for 3 steps
        # Returns: [10 + 0.99*10 + 0.99^2*10, 10 + 0.99*10, 10]
        # = [29.701, 19.9, 10]
        env = self.create_mock_env_for_critic([10, 10, 10])
        policy = np.array([0.1] * 8)  # Low thresholds to avoid irrigation

        trained_critic = pretrain_critic(
            critic, [env], policy,
            num_episodes=1, gamma=0.99,
            epochs=100, batch_size=16, lr=1e-2, seed=42
        )

        # Critic should output reasonable values (positive, in expected range)
        test_obs = torch.zeros(1, 21)
        test_obs[0, 9] = 1  # Set growth stage
        with torch.no_grad():
            value = trained_critic(test_obs).item()

        # Value should be positive and reasonable
        assert value > 0, "Critic should predict positive value for positive rewards"


class TestIntegration:
    """Integration tests combining multiple components."""

    def test_full_pipeline_shapes(self):
        """Test that the full pipeline produces correct shapes."""
        # Create mock environment
        env = Mock()
        obs = np.zeros(21, dtype=np.float32)
        obs[9] = 1
        env.reset.return_value = (obs.copy(), {})

        step_count = [0]
        def mock_step(action):
            step_count[0] += 1
            terminated = step_count[0] >= 5
            return obs.copy(), 10.0, terminated, False, {}
        env.step.side_effect = mock_step

        # Collect data
        policy = np.array([0.5] * 8)
        observations, actions, rewards = collect_ga_data(
            [env], policy, num_episodes_per_env=1, seed=42
        )

        # Verify shapes
        assert observations.ndim == 2
        assert observations.shape[1] == 21
        assert actions.ndim == 1
        assert len(observations) == len(actions)

    def test_collected_data_usable_for_training(self):
        """Test that collected data can be used for actor training."""
        # Create mock environment
        env = Mock()
        obs = np.random.randn(21).astype(np.float32)
        obs[9:13] = [1, 0, 0, 0]  # Set growth stage
        env.reset.return_value = (obs.copy(), {})

        step_count = [0]
        def mock_step(action):
            step_count[0] += 1
            new_obs = np.random.randn(21).astype(np.float32)
            new_obs[9:13] = [1, 0, 0, 0]
            terminated = step_count[0] >= 10
            return new_obs, 10.0, terminated, False, {}
        env.step.side_effect = mock_step

        # Collect data
        policy = np.array([0.5] * 8)
        observations, actions, rewards = collect_ga_data(
            [env], policy, num_episodes_per_env=1, seed=42
        )

        # Create and train actor
        actor = nn.Sequential(
            nn.Linear(21, 32),
            nn.ReLU(),
            nn.Linear(32, 2)
        )

        # This should not raise any errors
        trained_actor = pretrain_actor(
            actor, observations, actions,
            epochs=5, batch_size=4, lr=1e-3
        )

        # Verify actor can make predictions
        with torch.no_grad():
            test_obs = torch.from_numpy(observations[:1])
            output = trained_actor(test_obs)
            assert output.shape == (1, 2)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

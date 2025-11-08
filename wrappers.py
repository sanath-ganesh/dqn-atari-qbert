import gymnasium as gym
import numpy as np
import cv2
from gymnasium.wrappers import AtariPreprocessing, FrameStack

class ChannelFirstWrapper(gym.ObservationWrapper):
    """Ensure observations are channel-first (C, H, W) as PyTorch expects."""
    def __init__(self, env):
        super().__init__(env)
        obs_shape = self.observation_space.shape  # H, W, C after AtariPreprocessing
        assert len(obs_shape) == 3
        h, w, c = obs_shape
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(c, h, w), dtype=np.uint8
        )

    def observation(self, obs):
        return np.transpose(obs, (2, 0, 1))

def make_atari_env(env_id: str, seed: int = 1, frameskip: int = 4, grayscale_obs: bool = True, scale_obs: bool = False):
    """Create an Atari env with preprocessing and frame stacking."""
    env = gym.make(env_id, frameskip=1, full_action_space=False, render_mode="human")
    # Apply canonical preprocessing similar to DQN (frame skipping handled inside AtariPreprocessing).
    env = AtariPreprocessing(
        env,
        noop_max=30,
        frame_skip=frameskip,
        screen_size=84,
        grayscale_obs=grayscale_obs,
        scale_obs=scale_obs,  # keep uint8 [0,255]
        terminal_on_life_loss=True,
    )
    env = FrameStack(env, num_stack=4)
    env.reset(seed=seed)
    return env

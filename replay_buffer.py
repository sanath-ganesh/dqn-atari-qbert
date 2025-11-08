import numpy as np

class ReplayBuffer:
    def __init__(self, obs_shape, capacity: int, batch_size: int = 32):
        self.capacity = capacity
        self.batch_size = batch_size
        self.obs_shape = obs_shape

        self.obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.next_obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.actions = np.zeros((capacity,), dtype=np.int64)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.bool_)
        self.idx = 0
        self.full = False

    def add(self, obs, action, reward, next_obs, done):
        self.obs[self.idx] = obs
        self.actions[self.idx] = action
        self.rewards[self.idx] = reward
        self.next_obs[self.idx] = next_obs
        self.dones[self.idx] = done
        self.idx = (self.idx + 1) % self.capacity
        if self.idx == 0:
            self.full = True

    def can_sample(self):
        return self.size() >= self.batch_size

    def size(self):
        return self.capacity if self.full else self.idx

    def sample(self):
        max_idx = self.capacity if self.full else self.idx
        inds = np.random.randint(0, max_idx, size=self.batch_size)
        return (
            self.obs[inds],
            self.actions[inds],
            self.rewards[inds],
            self.next_obs[inds],
            self.dones[inds],
        )

# Double DQN that chooses a Kelly multiplier
import copy
import numpy as np
import torch
from torch import nn

# Exploration schedule
# Defining function to compute random-action probability
def epsilon_schedule(epoch, epochs, end=0.05):
    return max(end, 1 - epoch / max(1, 0.8 * epochs))

# Replay Buffer
class ReplayBuffer:
    def __init__(self, capacity, observation_size, n_actions):
        self.obs = np.zeros((capacity, observation_size), dtype=np.float32)
        self.next_obs = np.zeros((capacity, observation_size), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.next_masks = np.zeros((capacity, n_actions), dtype=bool)
        self.capacity, self.size, self.pos = capacity, 0, 0

    def __len__(self):
        return self.size

    # Defining function to store one transition, overwriting the oldest when full
    def add(self, obs, action, reward, next_obs, done, next_mask):
        k = self.pos
        self.obs[k], self.actions[k], self.rewards[k] = obs, action, reward
        self.next_obs[k], self.dones[k], self.next_masks[k], = next_obs, float(done), next_mask
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    # Defining function to return a random batch of stored transitions as torch tensors
    def sample(self, rng, batch_size):
        idx = rng.choice(self.size, batch_size, replace=False)
        return (torch.as_tensor(self.obs[idx]), torch.as_tensor(self.actions[idx]),
                torch.as_tensor(self.rewards[idx]), torch.as_tensor(self.next_obs[idx]),
                torch.as_tensor(self.dones[idx]), torch.as_tensor(self.next_masks[idx]))


# Agent
class DoubleDQN:
    def __init__(self, observation_size, n_actions, seed=0, hidden=64, learning_rate=3e-4,
                 batch_size=64, buffer_size=50_000, warmup=256, target_interval=250,
                 gamma=1.0, grad_clip=10.0):
        # reproducibility: same seed -> same initial weights and same random choices
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)

        # networks: online (trained every step) and target (a lagged copy for stable targets)
        self.online = nn.Sequential(nn.Linear(observation_size, hidden), nn.ReLU(),
                                    nn.Linear(hidden, hidden), nn.ReLU(),
                                    nn.Linear(hidden, n_actions))
        self.target = copy.deepcopy(self.online)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=learning_rate)

        # Settings and counters
        self.buffer = ReplayBuffer(buffer_size, observation_size, n_actions)
        self.n_actions, self.batch_size = n_actions, batch_size
        self.warmup = max(warmup, batch_size)
        self.target_interval, self.gamma, self.grad_clip = target_interval, gamma, grad_clip
        self.updates, self.last_loss = 0, None

    # Acting
    # Defining function to return predicted value of each lambda for one observation
    def q_values(self, obs):
        with torch.no_grad():
            return self.online(torch.as_tensor(obs, dtype=torch.float32)).numpy()

    # Defining function to compute epsilon-greedy over allowed actions
    def act(self, obs, mask, epsilon=0.0):
        allowed = np.flatnonzero(mask)
        if epsilon > 0 and self.rng.random() < epsilon:
            return int(self.rng.choice(allowed))
        q = self.q_values(obs)
        return int(allowed[np.argmax(q[allowed])])

    # Learning
    # Defining function to store the transition, then do one gradient step on a random batch
    def learn(self, obs, action, reward, next_obs, done, next_mask):
        self.buffer.add(obs, action, reward, next_obs, done, next_mask)
        if len(self.buffer) < self.warmup:
            return
        s, a, r, s2, d, m2 = self.buffer.sample(self.rng, self.batch_size)

        # Double-DQN target: online net picks the next action, target net values it
        with torch.no_grad():
            next_online = self.online(s2).masked_fill(~m2, -torch.inf)
            best = next_online.argmax(1, keepdim=True)
            future = self.target(s2).gather(1, best).squeeze(1)
            target = r + self.gamma * (1 - d) * future

        # Regress Q(s, a) toward the target
        predicted = self.online(s).gather(1, a[:, None]).squeeze(1)
        loss = nn.functional.smooth_l1_loss(predicted, target)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite DQN loss")
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.grad_clip)
        self.optimizer.step()
        self.updates += 1
        self.last_loss = float(loss)

        # copy online -> target every target_interval updates
        if self.updates % self.target_interval == 0:
            self.target.load_state_dict(self.online.state_dict())

    # Saving and restoring
    # Defining function to return a copy of the online network's weights
    def get_weights(self):
        return copy.deepcopy(self.online.state_dict())

    # Defining function to load weights into both networks
    def set_weights(self, weights):
        self.online.load_state_dict(weights)
        self.target.load_state_dict(weights)

    def save(self, path):
        torch.save(self.online.state_dict(), path)

    def load(self, path):
        self.set_weights(torch.load(path, map_location="cpu", weights_only=True))


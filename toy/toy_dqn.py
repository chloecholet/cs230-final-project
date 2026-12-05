"""Double DQN on the toy Y-shaped vessel (milestone proof of concept).

Based on the PyTorch DQN tutorial. Run from toy/:
    python toy_dqn.py
"""

import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from toy_env import N_ACTIONS, N_FEATURES, ToyVesselEnv

# --------------------------------------------------------------------------
# Hyperparameters
# --------------------------------------------------------------------------
CONFIG = dict(
    n_episodes=300,
    gamma=0.99,
    lr=5e-4,
    batch_size=64,
    buffer_size=50_000,
    warmup_steps=2_000,        # random actions before training starts
    eps_start=1.0,
    eps_end=0.1,
    eps_decay_steps=30_000,    # linear epsilon decay
    tau=0.005,                 # soft target-network update at every step
    grad_clip=10.0,
    eval_every=25,             # greedy evaluation every N episodes
    eval_episodes=20,
    seed=0,
)


# --------------------------------------------------------------------------
# Network: 11 -> 128 -> 128 -> 9
# --------------------------------------------------------------------------
class QNetwork(nn.Module):
    def __init__(self, n_in=N_FEATURES, n_out=N_ACTIONS, hidden=128):
        super().__init__()
        self.fc1 = nn.Linear(n_in, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, n_out)
        for layer in (self.fc1, self.fc2):                 # He init
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)                                  # no output activation


# --------------------------------------------------------------------------
# Replay buffer (circular array)
# --------------------------------------------------------------------------
class ReplayBuffer:
    def __init__(self, capacity, n_features=N_FEATURES):
        self.s = np.zeros((capacity, n_features), dtype=np.float32)
        self.a = np.zeros(capacity, dtype=np.int64)
        self.r = np.zeros(capacity, dtype=np.float32)
        self.s2 = np.zeros((capacity, n_features), dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.capacity, self.idx, self.size = capacity, 0, 0

    def add(self, s, a, r, s2, done):
        i = self.idx
        self.s[i], self.a[i], self.r[i], self.s2[i], self.done[i] = s, a, r, s2, done
        self.idx = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        j = np.random.randint(0, self.size, size=batch_size)
        return (torch.from_numpy(self.s[j]), torch.from_numpy(self.a[j]),
                torch.from_numpy(self.r[j]), torch.from_numpy(self.s2[j]),
                torch.from_numpy(self.done[j]))


# --------------------------------------------------------------------------
# Policy
# --------------------------------------------------------------------------
def greedy_action(qnet, obs):
    with torch.no_grad():
        return int(qnet(torch.as_tensor(obs).unsqueeze(0)).argmax(dim=1).item())


def epsilon_at(step, cfg):
    frac = min(1.0, step / cfg["eps_decay_steps"])
    return cfg["eps_start"] + frac * (cfg["eps_end"] - cfg["eps_start"])


# --------------------------------------------------------------------------
# One update: Huber loss between Q(s,a) and the Double DQN target y
# --------------------------------------------------------------------------
def train_step(qnet, target_net, optimizer, buffer, cfg):
    s, a, r, s2, done = buffer.sample(cfg["batch_size"])
    q_sa = qnet(s).gather(1, a.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        # Double DQN: the online network picks a', the target network evaluates it
        # (reduces the overestimation of the plain max).
        # y = r if the episode terminated (done = 1), else r + gamma * Q_target(s', a')
        a2 = qnet(s2).argmax(dim=1, keepdim=True)
        y = r + cfg["gamma"] * (1 - done) * target_net(s2).gather(1, a2).squeeze(1)
    loss = F.smooth_l1_loss(q_sa, y)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(qnet.parameters(), cfg["grad_clip"])
    optimizer.step()
    return loss.item()


def soft_update(target_net, qnet, tau):
    """theta_target <- tau * theta + (1 - tau) * theta_target"""
    with torch.no_grad():
        for pt, p in zip(target_net.parameters(), qnet.parameters()):
            pt.mul_(1 - tau).add_(tau * p)


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def evaluate(env, policy, n_episodes=20, seed=10_000):
    """policy(obs) -> action. Returns success, time, path efficiency and contacts."""
    succ, steps, effic, contacts = [], [], [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        geo0 = env.geodesic(env.pos)
        path_len, done = 0.0, False
        while not done:
            prev = env.pos.copy()
            obs, _, terminated, truncated, info = env.step(policy(obs))
            path_len += float(np.linalg.norm(env.pos - prev))
            done = terminated or truncated
        succ.append(info["reached"])
        steps.append(env.t)
        contacts.append(info["n_contacts"] / env.t)
        if info["reached"]:
            effic.append(path_len / geo0)
    return dict(
        success=float(np.mean(succ)),
        steps=float(np.mean(steps)),
        efficiency=float(np.mean(effic)) if effic else float("nan"),
        contacts_per_step=float(np.mean(contacts)),
    )


def fmt(m):
    return (f"success={m['success']:.0%}  steps={m['steps']:.0f}  "
            f"length/geodesic={m['efficiency']:.2f}  "
            f"contacts/step={m['contacts_per_step']:.3f}")


# --------------------------------------------------------------------------
# Training loop: simulator -> s -> DQN -> a -> simulator -> (r, s')
# --------------------------------------------------------------------------
def train(env, cfg=CONFIG, save_path="toy_dqn.pt"):
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    qnet = QNetwork()
    target_net = QNetwork()
    target_net.load_state_dict(qnet.state_dict())
    target_net.eval()
    optimizer = torch.optim.Adam(qnet.parameters(), lr=cfg["lr"])
    buffer = ReplayBuffer(cfg["buffer_size"])

    step, t0 = 0, time.time()
    best_score, best_state = -float("inf"), None
    returns, losses = [], []
    for ep in range(cfg["n_episodes"]):
        obs, _ = env.reset(seed=cfg["seed"] + ep)
        ep_return, done = 0.0, False
        while not done:
            # epsilon-greedy (random actions during warm-up)
            eps = 1.0 if step < cfg["warmup_steps"] else epsilon_at(
                step - cfg["warmup_steps"], cfg)
            if random.random() < eps:
                action = random.randrange(N_ACTIONS)
            else:
                action = greedy_action(qnet, obs)

            obs2, r, terminated, truncated, _ = env.step(action)
            # Bootstrapping stops only when the episode really terminates
            # (target reached), not when it is truncated by the time limit.
            buffer.add(obs, action, r, obs2, float(terminated))
            obs, ep_return, step = obs2, ep_return + r, step + 1
            done = terminated or truncated

            if step >= cfg["warmup_steps"]:
                losses.append(train_step(qnet, target_net, optimizer, buffer, cfg))
                soft_update(target_net, qnet, cfg["tau"])

        returns.append(ep_return)
        if (ep + 1) % cfg["eval_every"] == 0:
            m = evaluate(env, lambda o: greedy_action(qnet, o), cfg["eval_episodes"])
            print(f"ep {ep + 1:4d} | total steps={step:6d} | eps={eps:.2f} | "
                  f"mean return(25)={np.mean(returns[-25:]):+6.2f} | "
                  f"loss={np.mean(losses[-1000:]) if losses else float('nan'):.3f} | "
                  f"eval: {fmt(m)} | {time.time() - t0:.0f}s")
            # Keep the best model (success first, then fewer steps).
            score = m["success"] - 1e-3 * m["steps"]
            if score > best_score:
                best_score = score
                best_state = {k: v.clone() for k, v in qnet.state_dict().items()}

    qnet.load_state_dict(best_state)
    torch.save(best_state, save_path)
    print(f"\nBest model saved to {save_path}")
    return qnet, returns


if __name__ == "__main__":
    env = ToyVesselEnv(target_branch=None)   # random target branch (left/right)

    print("Random baseline:",
          fmt(evaluate(env, lambda o: random.randrange(N_ACTIONS))))
    print()
    qnet, _ = train(env)
    print("\nFinal DQN      :",
          fmt(evaluate(env, lambda o: greedy_action(qnet, o), n_episodes=50)))

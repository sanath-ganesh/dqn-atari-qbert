import os, time, argparse, random
import numpy as np
import torch
import gymnasium as gym
from wrappers import make_atari_env
from replay_buffer import ReplayBuffer
from dqn_agent import DQNAgent, DQNConfig
from utils import CSVLogger

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env', default='ALE/Qbert-v5')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--total-steps', type=int, default=2_000_000)
    ap.add_argument('--replay-capacity', type=int, default=1_000_000)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=2.5e-4)
    ap.add_argument('--gamma', type=float, default=0.99)
    ap.add_argument('--epsilon-start', type=float, default=1.0)
    ap.add_argument('--epsilon-end', type=float, default=0.01)
    ap.add_argument('--epsilon-decay-steps', type=int, default=1_000_000)
    ap.add_argument('--target-update-freq', type=int, default=10_000)
    ap.add_argument('--train-freq', type=int, default=4)
    ap.add_argument('--learning-starts', type=int, default=50_000)
    ap.add_argument('--max-ep-steps', type=int, default=10_000)
    ap.add_argument('--save-every', type=int, default=200_000)
    ap.add_argument('--run-name', default='run_1')
    return ap.parse_args()

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def to_chw(obs):
    x = np.asarray(obs)
    if x.ndim == 2:
        x = x[None, ...]                 # (H,W) -> (1,H,W)
    elif x.ndim == 3:
        if x.shape[0] in (1, 4):
            pass                         # already (C,H,W)
        elif x.shape[-1] in (1, 4):
            x = np.moveaxis(x, -1, 0)    # (H,W,C) -> (C,H,W)
        elif x.shape[1] in (1, 4):
            x = np.moveaxis(x, 1, 0)     # (H,C,W) -> (C,H,W)
        else:
            raise RuntimeError(f"Unexpected obs shape {x.shape}")
    else:
        raise RuntimeError(f"Unexpected obs ndim {x.ndim} for shape {x.shape}")
    return x

def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    env = make_atari_env(args.env, seed=args.seed)
    obs, info = env.reset(seed=args.seed)
    obs_cf = to_chw(obs)                 # (C,H,W), e.g. (4,84,84)
    obs_shape_cf = obs_cf.shape
    # obs_shape = obs.shape  # (C,H,W) because of FrameStack + Channel order? FrameStack returns (H,W,C) internally
    # Convert to (C,H,W)
    # Gymnasium's FrameStack returns LazyFrames with shape (84,84,4) last-channel; our agent expects (C,H,W).
    # We'll permute when pushing to buffer and when acting.

    n_actions = env.action_space.n

    cfg = DQNConfig(
        lr=args.lr, gamma=args.gamma, batch_size=args.batch_size,
        target_update_freq=args.target_update_freq, train_freq=args.train_freq,
        learning_starts=args.learning_starts, epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end, epsilon_decay_steps=args.epsilon_decay_steps
    )

    # Derive channel-first shape
    # H, W, C = obs.shape
    # obs_shape_cf = obs_cf.shape

    agent = DQNAgent(obs_shape_cf, n_actions, device, cfg)
    buffer = ReplayBuffer(obs_shape_cf, capacity=args.replay_capacity, batch_size=args.batch_size)

    run_dir = os.path.join('runs', args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    logger = CSVLogger(os.path.join(run_dir, 'train_log.csv'))
    ckpt_dir = os.path.join(run_dir, 'checkpoints'); os.makedirs(ckpt_dir, exist_ok=True)

    episode = 0
    ep_reward, ep_len = 0.0, 0
    loss = None
    for step in range(1, args.total_steps + 1):
        # Convert obs (H,W,C)->(C,H,W)
        # obs_cf = np.transpose(np.array(obs), (2,0,1))
        obs_cf = to_chw(obs)
        action, eps = agent.act(obs_cf)
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        # Store transition
        # next_obs_cf = np.transpose(np.array(next_obs), (2,0,1))
        next_obs_cf = to_chw(next_obs)
        buffer.add(obs_cf, action, reward, next_obs_cf, done)

        ep_reward += reward
        ep_len += 1

        # Learn
        if step > args.learning_starts and buffer.can_sample() and step % cfg.train_freq == 0:
            batch = buffer.sample()
            loss = agent.update(batch, cfg.gamma)

        agent.maybe_update_target(step)

        if done or ep_len >= args.max_ep_steps:
            logger.write(step, episode, ep_reward, ep_len, eps, loss)
            obs, info = env.reset()
            episode += 1
            ep_reward, ep_len = 0.0, 0
        else:
            obs = next_obs

        # Periodic saving
        if step % args.save_every == 0:
            path = os.path.join(ckpt_dir, f'dqn_step_{step}.pt')
            torch.save({'model': agent.online.state_dict(), 'step': step}, path)
            print(f"Saved checkpoint: {path}")

    # Final save
    path = os.path.join(ckpt_dir, f'dqn_step_{args.total_steps}.pt')
    torch.save({'model': agent.online.state_dict(), 'step': args.total_steps}, path)
    print(f"Saved checkpoint: {path}")

    env.close()

if __name__ == '__main__':
    main()

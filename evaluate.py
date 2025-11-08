import argparse, torch, numpy as np
import gymnasium as gym
from dqn_agent import DQNAgent, DQNConfig
from wrappers import make_atari_env

def to_chw(obs):
    """Convert observation to (C, H, W), matching train_dqn.py."""
    x = np.asarray(obs)
    if x.ndim == 2:
        # (H, W) -> (1, H, W)
        x = x[None, ...]
    elif x.ndim == 3:
        # Try to locate the channel axis (size 1 or 4)
        if x.shape[0] in (1, 4):
            # already (C, H, W)
            pass
        elif x.shape[-1] in (1, 4):
            # (H, W, C) -> (C, H, W)
            x = np.moveaxis(x, -1, 0)
        elif x.shape[1] in (1, 4):
            # (H, C, W) -> (C, H, W)
            x = np.moveaxis(x, 1, 0)
        else:
            raise RuntimeError(f"Unexpected obs shape {x.shape}")
    else:
        raise RuntimeError(f"Unexpected obs ndim {x.ndim} for shape {x.shape}")
    return x

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env', default='ALE/Qbert-v5')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--episodes', type=int, default=20)
    ap.add_argument('--seed', type=int, default=123)
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Create env and get initial obs to infer correct input shape
    env = make_atari_env(args.env, seed=args.seed)
    obs, info = env.reset(seed=args.seed)

    # Match training: convert first obs to (C, H, W)
    obs_cf = to_chw(obs)
    # H,W,C = obs.shape
    obs_shape_cf = obs_cf.shape  # should be (4, 84, 84)

    n_actions = env.action_space.n

    # Config values don't matter for greedy eval, but DQNAgent expects one
    cfg = DQNConfig()

    # Build agent with the correct shape
    agent = DQNAgent(obs_shape_cf, n_actions, device, cfg)

    # Load checkpoint weights
    ckpt = torch.load(args.checkpoint, map_location=device)
    agent.online.load_state_dict(ckpt['model'])
    agent.target.load_state_dict(ckpt['model'])
    agent.online.eval()

    returns = []
    for ep in range(args.episodes):
        obs, info = env.reset()
        done = False
        ep_ret = 0.0
        steps = 0

        while not done:
            obs_cf = to_chw(obs)
            with torch.no_grad():
                t = torch.from_numpy(obs_cf).unsqueeze(0).to(device, dtype=torch.float32)
                q = agent.online(t)
                action = int(torch.argmax(q, dim=1).item())
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            ep_ret += reward
            steps += 1
            obs = next_obs
            
        print(f"Episode {ep+1}: return={ep_ret:.2f}, steps={steps}")
        returns.append(ep_ret)

    returns = np.array(returns, dtype=np.float32)
    print(f"Avg return over {args.episodes} eps: {np.mean(returns):.2f} ± {np.std(returns):.2f}")
    
    env.close()

if __name__ == '__main__':
    main()

import os, csv, math
import matplotlib.pyplot as plt

class CSVLogger:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not os.path.exists(path):
            with open(path, 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['step','episode','reward','length','epsilon','loss'])

    def write(self, step, episode, reward, length, epsilon, loss):
        with open(self.path, 'a', newline='') as f:
            w = csv.writer(f)
            w.writerow([step, episode, reward, length, epsilon, loss if loss is not None else ""])

def plot_csv(csv_path, out_png):
    import pandas as pd
    df = pd.read_csv(csv_path)
    fig = plt.figure()
    df['reward_ma'] = df['reward'].rolling(window=50, min_periods=1).mean()
    plt.plot(df['step'], df['reward_ma'])
    plt.xlabel('Env steps')
    plt.ylabel('Reward (50-ep MA)')
    plt.title('Training Curve')
    plt.savefig(out_png, bbox_inches='tight')
    print(f"Saved plot to {out_png}")

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--out', default='training_curve.png')
    args = ap.parse_args()
    plot_csv(args.csv, args.out)

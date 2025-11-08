# DQN for Atari Q*bert (PyTorch)

Turn-key implementation for **Deep Q-Learning** on Gymnasium Atari `Q*bert` with:
- ALE preprocessing + 84x84 grayscale + frame stacking
- Experience Replay, Target Network, ε-decay exploration
- Logging to CSV + Matplotlib plotting
- Evaluation script
- Report template answering every rubric item

## Quickstart

```bash
# (Optional) Create a venv first
pip install -r requirements.txt

# Train
python train_dqn.py --env ALE/Qbert-v5 --total-steps 2000000 --seed 1

# Evaluate a saved checkpoint
python evaluate.py --env ALE/Qbert-v5 --checkpoint runs/run_1/checkpoints/dqn_step_2000000.pt
```

> Note: Atari ROM license acceptance is required; Gymnasium handles this via `accept-rom-license` extra.

## Project Layout
```
dqn_atari_qbert/
├── train_dqn.py
├── evaluate.py
├── dqn_agent.py
├── models.py
├── replay_buffer.py
├── wrappers.py
├── utils.py
├── requirements.txt
├── LICENSE
├── README.md
├── REPORT.md
└── runs/
```

## Attribution

- All code in this repo is original for this assignment, referenced from standard DQN architecture described in Mnih et al. (2015) and Gymnasium docs. 
- Parts inspired by common open-source patterns (frame stacking wrappers) were **rewritten** from scratch.

## License
MIT - see `LICENSE`.

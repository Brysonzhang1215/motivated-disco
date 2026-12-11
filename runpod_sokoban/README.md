# Released Disco103 on two-box Sokoban

This historical Runpod baseline uses the released MLP512×512 agent, action-LSTM128, optimizer and frozen Disco103 rule. It pins [DeepMind DiscoRL](https://github.com/google-deepmind/disco_rl) to `9059a29f7121d60948f25ef165e08e050e9399c8`.

The local adapter uses Jumanji 1.1.1 push dynamics and [256 training and 128 validation puzzles](data/two_box/manifest.json) with disjoint wall layouts. Each puzzle has two boxes, two targets and a verified solution. Oracle actions are used for dataset tests.

The [configuration](configs/two_box_gpu.json) uses seed 0, 120-step episodes, four stacked symbolic frames, two actor streams, 28-transition rollouts, replay batch 64, capacity 1,024 and a learning rate of 0.0003. Replay packs binary observations losslessly. The preflight compares three GPU updates against raw replay and verifies the upstream code and weights.

## Run on a Runpod GPU

On the CUDA 12.8 and cuDNN 9.10 runtime, run this command from the repository root.

```bash
bash runpod_sokoban/scripts/setup_gpu.sh
```

The script creates the environment, runs the tests and the GPU preflight, then starts training. It writes the report, policy and checkpoint under `runpod_sokoban/results/two_box_gpu/`.

## Completed result

The RTX 4090 run completed 5,000,023 physical steps and 90,003 updates in 20.8 training minutes. The sampled policy solved **1/128** held-out puzzles, compared with **6/128** untrained and **7/128** random. The run ended with finite learner values and the original rule hash. [Full report](results/two_box_gpu/REPORT.md)

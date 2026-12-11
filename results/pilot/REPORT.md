# Earlier gridworld pilot

Small-agent, online-only integration check. These runs do not measure the full-architecture Disco baseline.

| Environment | Method | Lifetimes | Mean lifetime return |
|---|---|---:|---:|
| random_abc | random | 12 | -0.305 |
| random_abc | actor_critic | 12 | 0.001 |
| random_abc | disco | 12 | 0.104 |
| empty_rooms | random | 12 | 45.333 |
| empty_rooms | actor_critic | 12 | 75.417 |
| empty_rooms | disco | 12 | 33.500 |

Raw data, intervals and paired comparisons: `summary.json`. Full settings: `manifest.json`.

![Curves](learning_curves.png)

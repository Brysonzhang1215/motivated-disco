# Earlier gridworld pilot

Small-agent, online-only integration check. These runs do not measure the full-architecture Disco baseline.

| Environment | Method | Lifetimes | Mean lifetime return |
|---|---|---:|---:|
| random_abc | random | 24 | -2.163 |
| random_abc | actor_critic | 24 | -2.316 |
| random_abc | disco | 24 | -2.667 |
| empty_rooms | random | 24 | 56.250 |
| empty_rooms | actor_critic | 24 | 83.125 |
| empty_rooms | disco | 24 | 54.583 |

Raw data, intervals and paired comparisons: `summary.json`. Full settings: `manifest.json`.

![Curves](learning_curves.png)

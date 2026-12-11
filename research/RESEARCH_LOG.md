# DiscoRL research log

Copy the blank entry for each new note. Keep the newest dated entry first.

## YYYY-MM-DD — Short title

- **Question** — What do you want to find out?
- **Setup** — Record the method, configuration, seeds, and training budget.
- **Observations** — What happened? Link the run report or data.
- **Interpretation** — What do the observations suggest?
- **Next step** — What would you check next?

## 2026-11-17 — Two-box Sokoban transfer

After training on one puzzle, how often do agents solve a held-out layout?

The two discovery runs each used 10 agent updates per meta-update, 1,024 meta-updates, and 455,041 physical moves. Each frozen rule then trained three fresh agents for one million moves apiece on the same puzzle. Each column below pools 3,072 evaluation episodes per method. The held-out set contained 128 layouts.

| Method | Solves on the training puzzle | Solves on held-out layouts |
| --- | ---: | ---: |
| Released Disco103 | 3,045 (99.12%) | 21 (0.68%) |
| Disco103 with further discovery from external rewards | 593 (19.30%) | 98 (3.19%) |
| DiscoRL with learned intrinsic rewards | 3,071 (99.97%) | 38 (1.24%) |
| Untrained agent (control) | 168 (5.47%) | 87 (2.83%) |

The intrinsic-reward agents solved all but one episode on the training puzzle. On held-out layouts, only the external-reward discovery run exceeded the untrained control, by 11 solves. [Run report and per-seed results](../results/intrinsic_two_box_continued_1m/REPORT.md)

**Open question** — Each discovery method produced one frozen rule. Does the held-out result recur across independent discovery seeds?

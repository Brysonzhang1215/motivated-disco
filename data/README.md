# Sokoban data

- [Two-box split](../runpod_sokoban/data/two_box/manifest.json) contains 256 training and 128 held-out layouts derived from [Boxoban](https://github.com/google-deepmind/boxoban-levels).
- [One-box split](one_box/manifest.json) retains one box and its matched goal from each two-box layout, preserving walls and player starts.
- The older four-box harness uses the original Boxoban `unfiltered/{train,valid,test}/000.txt` files. Save them in `data/boxoban/` as `train_000.txt`, `valid_000.txt` and `test_000.txt` when reproducing that run. See the [test reservation](boxoban/test_reservation.json).

Oracle solutions are used to check solvability. Training agents learn from observations and rewards.

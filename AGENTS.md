# Compute

Run model discovery, training, benchmarks, and evaluation on Runpod. The Mac is for editing source, transferring files, and reviewing results. Stop project workers after their results have been verified and downloaded.

For one-box Sokoban intrinsic discovery, use the published Disco103 architecture and freeze its weights. Only the intrinsic reward network and lifetime-value network train in the outer loop. The agent learns within each lifetime.

For two-box Sokoban, use 10 agent updates per meta-update for discovery. The active comparison is released Disco103, Disco103 with further discovery from external rewards, and DiscoRL with learned intrinsic rewards. The 2-update variant is retired.

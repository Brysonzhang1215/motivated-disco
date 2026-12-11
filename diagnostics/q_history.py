"""Plot existing, already executed uniform-replay learning history."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def run(out='results/q_audit'):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    root=Path('/workspace/disco-replay-staleness/results/replay_staleness/extended')
    fig,axes=plt.subplots(1,3,figsize=(12,3.7),constrained_layout=True)
    rows=[]
    for seed in range(3):
        path=root/f'fixed_two__fresh0__seed{seed}'/'updates.json'
        updates=json.loads(path.read_text());steps=np.asarray([x['steps'] for x in updates])
        for ax,field in zip(axes,('agent_q_mean','pi_hat_entropy','policy_kl')):
            ax.plot(steps,[x[field] for x in updates],label=f'Seed {seed}',linewidth=1)
            ax.set_xlabel('Existing physical training steps');ax.grid(alpha=.2)
        last=updates[-1]
        rows.append(dict(seed=seed,source=str(path),updates=len(updates),
            maximum_logged_q=max(x['agent_q_mean'] for x in updates),
            final_metrics={k:last[k] for k in ('steps','agent_q_mean','global_gradient_norm',
                'global_update_norm','policy_kl','entropy','pi_hat_entropy','q_loss','q_target')}))
    axes[0].axhline(10,color='black',linestyle='--',linewidth=1,label='True return upper bound')
    axes[0].set_title('Official unmasked decoded Q log');axes[0].set_ylabel('Raw return units')
    axes[1].axhline(np.log(4),color='black',linestyle='--',linewidth=1,label='Uniform 4-action entropy')
    axes[1].set_title('Generated target-policy entropy');axes[1].set_ylabel('Nats')
    axes[2].set_title('Actual before/after update policy KL');axes[2].set_yscale('log')
    axes[2].set_ylabel('KL nats');axes[0].legend(fontsize=8)
    fig.suptitle('Historical uniform-replay runs; no new training in this audit')
    fig.savefig(out/'historical_q_and_policy.png',dpi=170);plt.close(fig)
    (out/'historical_metrics.json').write_text(json.dumps(dict(records=rows,
        note='Previously executed training, read only. agent_q_mean includes all action heads and LAST/bootstrap states; no new training steps.'),indent=2)+'\n')


if __name__=='__main__':run()

"""Visual audit of reconstructed observation layouts (hidden goal omitted)."""
import disco_experiments
import jax
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from disco_experiments.envs import Gridworld
from disco_experiments import ROOT

fig,axes=plt.subplots(1,2,figsize=(8,4),layout='constrained')
for ax,name in zip(axes,['empty_rooms','random_abc']):
    env=Gridworld(name)
    s,_=env.reset(jax.random.PRNGKey(42))
    ax.imshow(np.asarray(env.walls),cmap='Greys',vmin=0,vmax=1)
    ax.scatter(int(s.pos[1]),int(s.pos[0]),s=150,marker='s',c='#4165e7')
    if name=='random_abc':
        for label,(y,x),color in zip('ABC',np.asarray(s.objects),['#e8446e','#e9b833','#00a78c']):
            ax.scatter(x,y,s=420,marker='s',c=color)
            ax.text(x,y,label,ha='center',va='center',color='white',weight='bold')
    ax.set_xticks(np.arange(-.5,env.size,1),minor=True)
    ax.set_yticks(np.arange(-.5,env.size,1),minor=True)
    ax.grid(which='minor',color='#aab1be',linewidth=.5)
    ax.tick_params(which='both',bottom=False,left=False,labelbottom=False,labelleft=False)
    ax.set_title('Empty Rooms · hidden goal omitted' if name=='empty_rooms' else 'Random ABC · example episode layout',fontsize=10)
fig.savefig(ROOT/'results/environment_layouts.png',dpi=180)

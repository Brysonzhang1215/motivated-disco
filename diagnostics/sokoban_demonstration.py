"""Record a real deterministic evaluation episode and render its board trace."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
from PIL import Image, ImageDraw, ImageFont

MOVES = ('Up', 'Right', 'Down', 'Left')


def record(checkpoint, task):
    import jax
    import jax.numpy as jnp
    from diagnostics.env import DiagnosticEnv, boards_for
    from disco_experiments.sokoban_train import build_agent
    boards, _, boxes = boards_for(task)
    env = DiagnosticEnv(boards, 1, num_boxes=boxes, eval_mode=True)
    agent = build_agent(env, {'learning_rate': 3e-4})
    with checkpoint.open('rb') as handle:
        params = jax.device_put(pickle.load(handle).params)
    config = json.loads((checkpoint.parent/'result.json').read_text())['config']
    seed_key = jax.random.split(jax.random.PRNGKey(config['seed']),4)[1]
    initial = jax.jit(agent.initial_learner_state)(seed_key).params

    @jax.jit
    def probabilities(parameters, obs):
        logits = agent._network.one_step(parameters, {}, obs, jnp.zeros(1, bool))[0]['logits']
        return jax.nn.softmax(logits)[0]

    step = jax.jit(env.step)
    state, ts = env.reset(jax.random.PRNGKey(369))
    trace = [np.asarray(state.board.variable_grid[0]).tolist()]
    actions, rewards = [], []
    trained_prob, initial_prob = [], []
    while not bool(state.last[0]):
        distribution = probabilities(params, ts.observation)
        chosen = int(jnp.argmax(distribution))
        action = jnp.asarray([chosen],jnp.int32)
        trained_prob.append(float(distribution[chosen]))
        initial_prob.append(float(probabilities(initial, ts.observation)[chosen]))
        state, ts = step(state, action)
        trace.append(np.asarray(state.board.variable_grid[0]).tolist())
        actions.append(MOVES[int(action[0])])
        rewards.append(float(ts.reward[0]))
    with checkpoint.open('rb') as handle:
        sha = hashlib.file_digest(handle, 'sha256').hexdigest()
    return dict(task=task, policy=str(checkpoint), sha256=sha, selection='greedy',
                actions=actions, rewards=rewards, solved=bool(state.solves[0]),
                trained_action_probabilities=trained_prob, initial_action_probabilities=initial_prob,
                fixed=np.asarray(boards[0][0]).tolist(), boards=trace)


def draw(trace, out):
    fixed = np.array(trace['fixed'])
    room = np.argwhere(fixed != 1)
    lo = np.maximum(0, room.min(axis=0)-1)
    hi = np.minimum(fixed.shape, room.max(axis=0)+2)
    cell = 36
    width = max(320, (hi[1]-lo[1])*cell+32)
    height = (hi[0]-lo[0])*cell+80
    font = ImageFont.load_default(size=17)
    frames = []
    for i, variable in enumerate(trace['boards']):
        var = np.array(variable)
        img = Image.new('RGB', (width, height), '#f4f1e9')
        d = ImageDraw.Draw(img)
        d.text((16, 10), 'Disco103  /  Sokoban', font=font, fill='#24302c')
        for row in range(lo[0], hi[0]):
            for col in range(lo[1], hi[1]):
                x = (width-(hi[1]-lo[1])*cell)//2+(col-lo[1])*cell
                y = 39+(row-lo[0])*cell
                d.rectangle((x,y,x+cell-1,y+cell-1), fill='#435754' if fixed[row,col]==1 else '#faf7ee', outline='#d8d8cc')
                if fixed[row,col] == 2:
                    d.ellipse((x+10,y+10,x+26,y+26), outline='#397e64', width=3)
                if var[row,col] == 4:
                    color = '#599b77' if fixed[row,col]==2 else '#c08a47'
                    d.rounded_rectangle((x+4,y+4,x+cell-5,y+cell-5), radius=4, fill=color, outline='#554b36',width=2)
                    d.line((x+9,y+9,x+cell-10,y+cell-10), fill='#f8ecd6', width=2)
                elif var[row,col] == 3:
                    d.ellipse((x+5,y+5,x+cell-6,y+cell-6),fill='#396cb2',outline='#1d406e',width=2)
        b = int(np.sum((var==4)&(fixed==2)))
        n = int(np.sum(fixed==2))
        move = trace['actions'][i-1] if i else 'Start'
        d.text((16,height-30), f'{i}. {move}     {b}/{n} boxes on goals',font=font,fill='#24302c')
        frames.append(img)
    delays = [550]*len(frames)
    delays[0], delays[-1] = 1100, 2200
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=delays, loop=0)


if __name__ == '__main__':
    from diagnostics.common import save
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('task',choices=['fixed_one','fixed_two'])
    parser.add_argument('output_prefix',type=Path)
    parser.add_argument('--trace-only', action='store_true')
    args = parser.parse_args()
    trace = record(args.checkpoint,args.task)
    save(args.output_prefix.with_suffix('.json'),trace)
    if not args.trace_only:
        draw(trace,args.output_prefix.with_suffix('.gif'))
    print(f"{args.task}: solved={trace['solved']}, steps={len(trace['actions'])}, return={sum(trace['rewards'])}")

"""Run all available trained policies on identical grid navigation tasks."""
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
import sys
import ast
import types
from torch import nn
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "test"))
from benchmark_grid import Grid, MOVES

SCENES = [ROOT / "test" / f'scene_new_{i}.xml' for i in range(1,4)]
SEED = 42
N_PAIRS = 10
# Set paths to your trained checkpoints. Missing models are reported, not trained.
MODELS = {
    'Q-table': ROOT / 'rl_obstacle/q_table.npz',
    'QNN/DQN': ROOT / 'qnn/q_model.pth',
    'Actor-Critic': ROOT / 'ac/ac_model_checkpoint.pth',
    'REINFORCE': ROOT / 'policy/reinforce_model.pth',
}

# Load the original class definitions without running training scripts or
# clearing their logs. No neural network architecture is defined here.
NETWORKS = {
    'QNN/DQN': (ROOT / 'qnn/train_dqn.py', 'qNN'),
    'Actor-Critic': (ROOT / 'ac/train_ac.py', 'ActorCriticNN'),
    'REINFORCE': (ROOT / 'policy/train_pi.py', 'PolicyNetwork'),
}


def load_network(name):
    source, class_name = NETWORKS[name]
    tree = ast.parse(source.read_text(encoding='utf-8-sig'), filename=str(source))
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef)]
    if class_name is None:
        candidates = [node.name for node in classes if any(
            ast.unparse(base) in ('nn.Module', 'torch.nn.Module', 'Module')
            for base in node.bases)]
        if len(candidates) != 1:
            raise ValueError(f'Set REINFORCE class name in NETWORKS; candidates: {candidates}')
        class_name = candidates[0]
    if class_name not in [node.name for node in classes]:
        raise ValueError(f'{class_name} not found in {source}')
    # Execute only original class definitions and standard ML imports.
    imports = [node for node in tree.body if (
        isinstance(node, ast.Import) and all(alias.name.split('.')[0] in ('torch', 'numpy', 'math') for alias in node.names)
        or isinstance(node, ast.ImportFrom) and (node.module or '').split('.')[0] in ('torch', 'numpy', 'math')
    )]
    module = types.ModuleType('_benchmark_' + source.stem)
    module.__file__ = str(source)
    module.__dict__.update(torch=torch, nn=nn, np=np, Categorical=Categorical)
    exec(compile(ast.Module(body=imports + classes, type_ignores=[]), str(source), 'exec'), module.__dict__)
    return getattr(module, class_name)()


def load_policy(name,path):
    if not path.is_file():
        raise FileNotFoundError(path)
    if name == 'Q-table':
        with np.load(path) as f:
            q = f['Q'].copy()
        def policy(grid,s,g):
            if q.shape != (grid.NX,grid.NY,grid.NX,grid.NY,4):
                raise ValueError(f'Q-table shape {q.shape} does not match grid')
            return int(np.argmax(q[s + g]))
        return policy
    model = load_network(name)
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    model.eval()
    @torch.no_grad()
    def policy(grid,s,g):
        scores = model(torch.tensor(grid.features(s,g),dtype=torch.float32))
        if name == 'Actor-Critic':
            scores = scores[0]
        if scores.shape != (4,) or not torch.isfinite(scores).all():
            raise ValueError('Expected four finite action scores')
        return int(scores.argmax().item())
    return policy


def evaluate(grid,policy,start,goal):
    pos = start
    path = [start]
    reward = 0
    status = 'timeout'
    t = perf_counter()
    for moves in range(1,grid.NX*grid.NY+1):
        action = policy(grid,pos,goal)
        dx,dy = MOVES[action]
        nxt = (pos[0]+dx,pos[1]+dy)
        if grid.is_blocked(*nxt):
            reward -= 10
            status = 'crash'
            break
        pos = nxt
        path.append(pos)
        if pos == goal:
            reward += 100
            status = 'success'
            break
        reward -= 1
    return status,moves,reward,(perf_counter()-t)*1000,path


def summary(log,records):
    for name in MODELS:
        rows = records.get(name,[])
        if not rows:
            log(f'{name}: no completed evaluations')
            continue
        wins = [r for r in rows if r[0]=='success']
        crashes = sum(r[0]=='crash' for r in rows)
        timeouts = sum(r[0]=='timeout' for r in rows)
        efficiency = np.mean([r[4]/r[1] for r in wins])*100 if wins else None
        log(f'{name}: success={len(wins)}/{len(rows)} ({100*len(wins)/len(rows):.1f}%), crashes={crashes}, timeouts={timeouts}, mean moves={np.mean([r[1] for r in rows]):.2f}, mean reward={np.mean([r[2] for r in rows]):.2f}, mean time={np.mean([r[3] for r in rows]):.3f} ms, successful path efficiency={f"{efficiency:.1f}%" if efficiency is not None else "N/A"}')


def main():
    policies = {}
    overall = {}
    with (ROOT/'test'/'comparison_results.txt').open('w',encoding='utf-8') as f:
        def log(msg):
            print(msg)
            f.write(msg+'\n')
            f.flush()
        log(f'Grid-only benchmark | seed={SEED} | pairs per scene={N_PAIRS}')
        for name,path in MODELS.items():
            try:
                policies[name] = load_policy(name,path)
                log(f'Loaded {name}: {path.name}')
            except Exception as e:
                log(f'SKIPPED {name}: {e}')
        for i,scene in enumerate(SCENES):
            grid = Grid(scene)
            pairs = grid.pairs(N_PAIRS,SEED+i)
            records = {}
            log(f'\n=== {scene.name} | {grid.NX}x{grid.NY} | blocked={len(grid.blocked)} ===')
            for j,(start,goal,shortest) in enumerate(pairs,1):
                log(f'\nPair {j}: {start} -> {goal} | shortest={shortest}')
                for name,policy in policies.items():
                    try:
                        status,moves,reward,ms,path = evaluate(grid,policy,start,goal)
                    except Exception as e:
                        log(f'{name}: ERROR {e}')
                        continue
                    row = (status,moves,reward,ms,shortest)
                    records.setdefault(name,[]).append(row)
                    overall.setdefault(name,[]).append(row)
                    log(f'{name}: {status}, moves={moves}, reward={reward}, time={ms:.3f} ms | path={path}')
            log('\nScene summary:')
            summary(log,records)
        log('\n=== OVERALL SUMMARY ===')
        summary(log,overall)
        log('Expected 30 evaluations per available algorithm; fewer indicates errors or missing models.')

if __name__ == '__main__':
    main()

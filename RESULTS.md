# Results and Interpretation

This report separates the algorithms' **training-time checks** from the saved
**grid-only benchmark**. These measurements use different task sets and should
not be treated as one directly comparable score.

## 1. Summary

- The saved benchmark compares **QNN/DQN, Actor-Critic, and REINFORCE** on the
  same 30 grid-navigation tasks.
- QNN/DQN and REINFORCE each succeeded on **25/30 tasks (83.3%)**. Actor-Critic
  succeeded on **24/30 (80.0%)**.
- Actor-Critic's successful paths were closest to shortest paths on average
  (**98.2% path efficiency**) and it had the lowest mean move count, but it had
  the most crashes (**3**).
- The **Q-table was not evaluated in the three-scene benchmark**: its saved
  array is for a 7×13 grid, while the benchmark maps are 9×13. A separate
  post-hoc check on the Q-table's own training map succeeded on 200/200 seeded
  random start/goal pairs. That result is not comparable to the three-policy
  benchmark.

## 2. Saved benchmark: neural policies

The saved comparison tests 10 tasks per scene, for 30 tasks per policy. The
three maps are 9×13 and contain 25, 32, and 42 blocked cells respectively.
Start/goal pairs are selected from reachable pairs using fixed seeds (42, 43,
and 44). The benchmark is grid-only: it does not run MuJoCo physics or move the
robot arm.

### Overall results

| Policy | Successes | Crashes | Timeouts | Mean moves¹ | Mean reward¹ | Mean inference time | Successful-path efficiency² |
|---|---:|---:|---:|---:|---:|---:|---:|
| QNN/DQN | 25/30 (83.3%) | 1 | 4 | 20.87 | 63.00 | 1.779 ms | 96.5% |
| Actor-Critic | 24/30 (80.0%) | 3 | 3 | 17.03 | 62.87 | 1.067 ms | 98.2% |
| REINFORCE | 25/30 (83.3%) | 1 | 4 | 21.33 | 62.53 | 1.174 ms | 94.6% |

¹ Mean moves and reward are averaged over all recorded runs, including crashes
and timeouts. They are not success-only values.  
² Efficiency is the mean of `shortest-path length / policy-path length` over
successful runs only. 100% indicates a shortest path; it says nothing about
failed runs.

### Results by scene

| Scene | Blocked cells | QNN/DQN | Actor-Critic | REINFORCE |
|---|---:|---:|---:|---:|
| `scene_new_1.xml` | 25 | 10/10 success; 7.90 mean moves; 91.3% efficiency | 10/10; 6.90 moves; 98.6% | 10/10; 8.30 moves; 89.6% |
| `scene_new_2.xml` | 32 | 5/10 success; 1 crash; 4 timeouts | 5/10; 3 crashes; 2 timeouts | 5/10; 1 crash; 4 timeouts |
| `scene_new_3.xml` | 42 | 10/10 success; 5.70 mean moves; 100.0% efficiency | 9/10; 1 timeout; 16.70 moves; 96.8% | 10/10; 6.10 moves; 96.9% |

The middle layout is the main weakness for all three policies: each succeeds on
only half of its tasks. The aggregate success-rate lead is therefore small and
should not be interpreted as strong evidence that one method generalizes
better. On the first and third layouts, all or nearly all tasks succeed.

The saved output gives some useful trade-offs:

- **QNN/DQN** ties REINFORCE for total successes and has higher successful-path
  efficiency, but its measured mean inference time is the highest in this run.
- **Actor-Critic** has the fewest mean moves and highest successful-path
  efficiency, but also has the most crashes and one fewer success overall.
- **REINFORCE** ties QNN/DQN in success count and is the fastest of the three in
  this saved run, while its successful routes are less efficient on average.

Inference timing is measured in-process in milliseconds and can vary with CPU,
Python/PyTorch versions, and system load. It is not a hardware-independent
performance guarantee.

## 3. Q-table training artifact and separate check

The benchmark runner loads `rl_obstacle/q_table.npz`, but cannot evaluate it on
the benchmark layouts. The saved table has shape
`(7, 13, 7, 13, 4)`—position, goal, and four actions for a 7×13 training grid.
The benchmark scenes are 9×13. The runner reports a shape mismatch rather than
reshaping the table or silently scoring an incompatible policy. Consequently,
the Q-table has **no result in the 30-task comparison**.

The table was trained by `rl_obstacle/train_rl.py` for 50,000 episodes on its
fixed obstacle scene. The checked-in training setup uses:

- learning rate `ALPHA = 0.5`;
- discount factor `GAMMA = 0.95`;
- exploration decreasing from `EPS_START = 0.5` to `EPS_END = 0.05`;
- goal-biased exploratory actions (`GOAL_BIAS = 3.0`);
- reward +100 on reaching the goal and -1 per non-goal move; and
- a maximum of `6 × (NX + NY)` moves per episode.

The saved table contains 16,579 nonzero entries, with Q-values from -50 to 100.
The script prints a 200-test goal-reaching check every 5,000 episodes, but the
current project files do **not** contain a saved text log of those tabular
training checks. Thus an exact historical training curve or final logged
training win rate cannot be recovered from the saved files alone.

As a separate check of the saved artifact, a deterministic run sampled 200
random free-cell start/goal pairs on the table's own 7×13 training map (26
blocked cells; seed 42), selected actions greedily, and allowed up to 120 moves
per task. It reached the goal on **200/200 tasks**, with no invalid moves and a
mean of **7.63 moves** to the goal. This is a newly run, same-map post-hoc
measurement—not a value recorded during the original training run, not an
independent test set, and not comparable to the three 9×13 benchmark layouts.
The older obstacle-free table in `rl_mujoco/q_table.npz` is a separate artifact.

## 4. Training-log checkpoints

The neural training logs each include periodic evaluation on 200 random
episodes from that method's training environment. The last logged checkpoint
is:

| Method | Episodes logged | Win rate at final log point | Crashes in its 200 checks | Elapsed time in log |
|---|---:|---:|---:|---:|
| QNN/DQN | 50,000 | 94% | 8 | 35,954.13 s |
| Actor-Critic | 50,000 | 65% | 3 | 4,346.74 s |
| REINFORCE | 50,000 | 85.0% | 1 | 876.32 s |

Sources: `qnn/qnn_train_info.txt`, `ac/actor_critic_train_info.txt`, and
`policy/reinforce_train_info.txt`. These win rates come from each algorithm's
own training-time checks, not the common 30-task benchmark. Training
environments, random samples, and run conditions are not controlled well enough
to infer a fair cross-algorithm ranking from these values. In particular,
training duration is specific to the machine and run.

## 5. How to reproduce the saved neural benchmark

Activate the project environment and run the benchmark from the repository root:

```powershell
conda activate drl
python test.py
```

The runner writes detailed per-pair results to
`test/comparison_results.txt`; the result snapshot is also available in
`Results.txt`. The run records a fixed seed and 10 tasks per scene. Its summary
should report 30 evaluations for each neural policy.

The tabular policy is expected to report no completed evaluations on these
scenes because of the 7×13 versus 9×13 shape mismatch. To compare all four
methods fairly, the Q-table would need to be retrained for a compatible 9×13
environment (and ideally evaluated on the same held-out pairs as the neural
policies).

## 6. Interpretation and limitations

1. The benchmark is small: 30 tasks per neural policy and only three fixed maps.
   The results describe this saved run, not general performance across arbitrary
   obstacle fields.
2. The benchmark chooses reachable pairs, so it does not test behavior on
   impossible or disconnected start/goal pairs.
3. Crashes are abstract grid actions into blocked/out-of-bounds cells. They are
   not MuJoCo contact events or physical arm collisions.
4. A timeout indicates the policy did not reach the goal within the benchmark's
   move limit. Neural policies can revisit cells or loop.
5. Shortest-path efficiency is conditioned on success. A policy can have
   excellent efficiency on its wins and still have a low success rate.
6. The saved Q-table check uses its own training scene and a new random sample.
   It is a useful artifact sanity check, but it does not establish generalization
   to the benchmark maps.
7. None of these grid-only scores demonstrates successful end-effector motion,
   tool orientation, obstacle clearance by the full arm, grasping, or real-robot
   execution.

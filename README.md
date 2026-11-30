# xArm6 MuJoCo Grid-Navigation and Reinforcement-Learning Project

This repository contains a MuJoCo model of a UFactory xArm6, scripts for checking
its reach and moving a mathematically defined tool tip over a board, and several
grid-navigation reinforcement-learning experiments. It is a simulation and
algorithm-comparison project; it is **not yet a complete pick-and-place system**.

The robot movement scripts use inverse kinematics and MuJoCo physics. The current
RL training and algorithm benchmark instead operate on a discrete grid: they do
not simulate robot dynamics, grasping, a suction tool, or physical arm collisions.

See [RESULTS.md](RESULTS.md) for the recorded training summaries, the three-policy
benchmark, and the separate Q-table result.

## Contents

- [Project status and scope](#project-status-and-scope)
- [Repository layout](#repository-layout)
- [Requirements and environment](#requirements-and-environment)
- [Run the MuJoCo arm](#run-the-mujoco-arm)
- [Grid environment and algorithms](#grid-environment-and-algorithms)
- [Train the algorithms](#train-the-algorithms)
- [Evaluate and compare policies](#evaluate-and-compare-policies)
- [Saved models and logs](#saved-models-and-logs)
- [Important caveats](#important-caveats)
- [Troubleshooting](#troubleshooting)

## Project status and scope

### Implemented

- An xArm6 robot description and MuJoCo MJCF model, with six position actuators.
- A MuJoCo scene containing a board, floor, lighting, and goal marker.
- A numerical inverse-kinematics solver in `path_move.py` that targets a tool tip
  and keeps its assumed tool axis pointing down.
- A scripted cell-to-cell arm path and reach/collision investigation utilities.
- Grid-only implementations of tabular Q-learning, neural Q-learning (QNN/DQN),
  REINFORCE, and one-step Actor-Critic.
- Three fixed obstacle layouts and a seeded grid-only benchmark for comparing the
  three neural policies.

### Not implemented

- A physical suction cup or gripper model, grasp/release behavior, or payload.
- A camera pipeline, object detection, or calibrated image-to-board mapping.
- A physical-arm connection or real-robot validation.
- A benchmark of the Q-table on the three 9×13 benchmark layouts. Its saved table
  is for a different 7×13 grid; details are in [RESULTS.md](RESULTS.md).
- A benchmark that runs the robot arm through the learned paths. The current
  algorithm comparison evaluates grid moves only.

## Repository layout

```text
.
├── scene.xml                 # Main xArm6 MuJoCo scene
├── xarm6.xml                 # MuJoCo robot model included by the scenes
├── xarm6.urdf                # Robot description
├── xarm_description/         # xArm description package, URDF/xacro and meshes
├── run_xarm6.py              # Open the main scene and apply joint targets
├── path_move.py              # IK-based movement over a fixed 8x8 cell region
├── check_reach.py            # Check tool-tip IK reachability over a grid
├── max_reach.py              # Reach investigation utility
├── collision_test.py         # Collision/contact investigation utility
├── test.py                   # Main saved-policy grid benchmark runner
├── test_algos.py             # Alternate benchmark runner; see caveats below
├── Results.txt               # Existing text result snapshot
├── rl_mujoco/                # Initial obstacle-free tabular Q-learning
├── rl_obstacle/              # Obstacle-aware tabular Q-learning and arm playback
├── qnn/                      # Neural Q-learning (DQN-style)
├── ac/                       # Actor-Critic
├── policy/                   # REINFORCE policy gradient
└── test/
    ├── benchmark_grid.py     # Grid parsing, obstacle rasterization and task pairs
    ├── scene_new_1.xml       # Benchmark layout 1
    ├── scene_new_2.xml       # Benchmark layout 2
    ├── scene_new_3.xml       # Benchmark layout 3
    └── comparison_results.txt
```

Each algorithm folder contains its own `train_*.py`, grid helpers, scene, and
playback script. The `qnn` folder also contains experimental model/log snapshots
in subfolders; they are not the three-model benchmark result set.

The robot files `xarm6.xml` and `xarm6.urdf` are checked-in model artifacts. A
model-generation script is not present in this repository snapshot. The
`xarm_description/` assets provide the robot-description source and meshes.

## Requirements and environment

The project is developed against Python with:

- MuJoCo Python bindings (`mujoco`)
- NumPy (`numpy`)
- PyTorch (`torch`) for QNN/DQN, REINFORCE, Actor-Critic, and the saved-model
  benchmark

There is no checked-in environment lock file, so package versions are not pinned.
On the author's machine, the environment is named `drl`. Activate it before
running the commands below:

```powershell
conda activate drl
python -c "import mujoco, numpy, torch; print('MuJoCo, NumPy, and PyTorch are available')"
```

If these packages are missing from your environment, install them there:

```powershell
python -m pip install mujoco numpy torch
```

Run commands from the repository root unless a step explicitly changes into an
algorithm folder. Some training and playback scripts use relative scene/model
paths and therefore expect the algorithm folder to be the working directory.

## Run the MuJoCo arm

From the repository root, open the main scene with a viewer:

```powershell
python run_xarm6.py
```

Move the arm along the example path:

```powershell
python path_move.py
```

`path_move.py` defines an 8×8 route region with 5 cm cells. Its start and end
cells, tool assumptions, and target height are set near the top of the file:

- `START_CELL`, `END_CELL`: route endpoints as `(column, row)`.
- `X_MIN`, `Y_MIN`, `CELL`, `N`: grid placement and resolution.
- `CARRY_Z`: target tool-tip height in world coordinates.
- `TOOL_AXIS`, `TOOL_OFFSET`: assumed tool direction and tip offset in `link6`'s
  local frame.

The script uses damped least-squares IK, interpolates the end-effector target
through waypoints, and sends joint targets to the position actuators. The tool is
defined mathematically; there is no modeled suction geometry or grasp.

Other useful investigation scripts include `check_reach.py`,
`collision_test.py`, and `max_reach.py`. `collision_test.py` can be computationally
intensive and may open a viewer depending on its settings.

## Grid environment and algorithms

### Common task

The RL task is a two-dimensional, four-connected grid-navigation problem:

- **Actions:** move one cell in `+x`, `-x`, `+y`, or `-y`.
- **State inputs for the neural policies:** goal displacement `(goal_x - x,
  goal_y - y)` plus four indicators for whether each neighboring cell is blocked
  or off the board.
- **Typical rewards:** +100 for reaching the goal, -1 per move, and -10 for an
  invalid move in the neural training implementations.
- **Obstacles:** the obstacle grid helpers rasterize named box geoms beginning
  with `obstacle`, using 5 cm nominal cells and a 1 cm clearance margin.

The learning environment is grid-only. In particular, a grid crash is not a
MuJoCo arm collision, and a successful grid route does not establish that the
robot can physically reach every cell.

### Algorithms

| Folder | Method | Saved policy |
|---|---|---|
| `rl_mujoco/`, `rl_obstacle/` | Tabular Q-learning | `q_table.npz` |
| `qnn/` | Neural Q-learning / DQN-style Q network | `q_model.pth` |
| `policy/` | REINFORCE policy gradient | `reinforce_model.pth` |
| `ac/` | One-step Actor-Critic | `actor_model.pth` |

The tabular state explicitly indexes position, goal, and action. The neural
policies share the six-feature state representation and each output four action
scores/probabilities. Training scripts currently use 50,000 episodes. They use
different update rules and their logged training win rates are measurements in
their training environment, not directly comparable test-set scores.

The two tabular experiments are distinct:

- `rl_mujoco/` is the earlier obstacle-free experiment.
- `rl_obstacle/` reads a fixed obstacle scene and saves the table used by the
  current benchmark runner.

## Train the algorithms

Train from each method's directory so its relative XML and output paths resolve:

```powershell
cd rl_obstacle
python train_rl.py
```

```powershell
cd ..\qnn
python train_dqn.py
```

```powershell
cd ..\policy
python train_pi.py
```

```powershell
cd ..\ac
python train_ac.py
```

Training writes or replaces the model and log files in the corresponding
algorithm folder. Q-table training prints periodic checks to the console and
saves `q_table.npz`; it does not persist a comparable episode-by-episode text
log in the current repository snapshot. Read [RESULTS.md](RESULTS.md) before
comparing logged training numbers with the separate benchmark.

To try a trained policy in the arm viewer, use the matching playback script from
its algorithm folder (for example `qnn/play_arm_dqn.py` or
`policy/play_arm_pi.py`). Playback scripts and checkpoints are still evolving;
see [Important caveats](#important-caveats) for known path/name drift.

## Evaluate and compare policies

The recorded benchmark is grid-only. The main runner is `test.py`, invoked at the
repository root:

```powershell
python test.py
```

It loads the saved QNN/DQN, Actor-Critic, and REINFORCE policies and attempts the
Q-table. The Q-table's different grid dimensions cause its evaluations to be
rejected, as described below. The three neural policies are tested on 10 seeded
start/goal pairs per scene in `test/`. The runner writes per-pair paths and
aggregate summaries to `test/comparison_results.txt`. `Results.txt` is an
additional text snapshot; the interpreted results and their limitations are
documented in [RESULTS.md](RESULTS.md).

The benchmark reports:

- success, crash, and timeout counts;
- mean moves and reward over completed evaluations;
- mean policy inference time in milliseconds; and
- successful-path efficiency, computed as shortest-path length divided by
  policy-path length (100% means a shortest path).

The three benchmark scenes are 9×13 grids with 25, 32, and 42 blocked cells.
Their task pairs are generated with fixed seeds, making the saved comparison
repeatable. Inference times are machine- and runtime-dependent.

## Saved models and logs

| Algorithm | Main model artifact | Training log |
|---|---|---|
| Tabular Q-learning | `rl_obstacle/q_table.npz` | Periodic checks printed to console; no persistent training log |
| QNN/DQN | `qnn/q_model.pth` | `qnn/qnn_train_info.txt` |
| REINFORCE | `policy/reinforce_model.pth` | `policy/reinforce_train_info.txt` |
| Actor-Critic | `ac/actor_model.pth` (actor) and `ac/critic_model.pth` (critic) | `ac/actor_critic_train_info.txt` |

Checkpoint files are also present for some neural runs. Use the architecture
defined by the corresponding training script when loading them; files named
“checkpoint” and “model” may represent different save points.

## Important caveats

1. **The Q-table was not evaluated in the three-scene comparison.** Its saved
   shape is `(7, 13, 7, 13, 4)`, matching the smaller 7×13 training grid, while
   the benchmark scenes are 9×13. The benchmark runner detects the mismatch and
   reports no completed Q-table evaluations. Its training artifact and a
   separate same-grid check are reported in [RESULTS.md](RESULTS.md); do not
   rank that score against the neural benchmark scores.
2. **There are two similar benchmark scripts.** `test.py` uses the checkpoint
   names currently present in the repository. `test_algos.py` references
   different Actor-Critic checkpoint/class names and does not match the current
   `ac/` files. Use `test.py` to reproduce the saved comparison.
3. **Training metrics and benchmark metrics use different task sets.** The
   training logs report periodic 200-episode checks in each method's training
   environment. The benchmark uses three fixed unseen layouts and ten common
   pairs per layout. Do not compare these numbers as if they were one test.
4. **No uncertainty estimates are reported.** Thirty benchmark tasks per
   neural method are useful for a project snapshot, but are too few to establish
   broad generalization or statistical significance.
5. **The RL result is not a physical-robot result.** The abstract grid planner
   does not model arm geometry, IK failures, dynamics, tool contact, or grasping.
6. **The physical grid and simulated board differ by script.** `path_move.py`
   uses a hard-coded 8×8 region, whereas the RL folders derive their grid from
   their own XML scenes. Confirm scene dimensions, cell size, and tool reach
   before transferring a learned route to arm playback.

## Troubleshooting

| Symptom | Likely explanation |
|---|---|
| `ModuleNotFoundError: mujoco` or `torch` | Activate the intended environment with `conda activate drl` and check its installed packages. |
| XML or mesh cannot be loaded | Run from the expected working directory and check that the referenced `xarm6.xml` and `xarm_description/` assets are present. |
| `q_table.npz` shape does not match the grid | The table and scene use different dimensions. Retrain for the target grid or use a compatible scene; do not silently reshape the table. |
| IK reports a large error or tilt | The target may be unreachable under the tool-orientation and joint-limit constraints. Check board placement, target height, and `TOOL_AXIS`/`TOOL_OFFSET`. |
| A learned policy repeats cells or times out | The policy can enter a loop in a layout unlike its training scene. Inspect the reported path and evaluate with more task pairs. |
| Arm motion differs from grid paths | Grid evaluation abstracts away IK, trajectory tracking, contact, and arm collisions. Validate each route in MuJoCo before any real-world use. |

The robot description originates from the
[xArm-Developer/xarm_ros2](https://github.com/xArm-Developer/xarm_ros2) project.
The simulator is [MuJoCo](https://mujoco.org/).

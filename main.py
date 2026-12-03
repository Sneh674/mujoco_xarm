"""Visual comparison of three trained neural policies on identical grid tasks."""
from pathlib import Path
import time
import numpy as np
import mujoco
import mujoco.viewer
from test import Grid, MODELS, load_policy, evaluate

ROOT = Path(__file__).resolve().parent
SCENES = [ROOT / "test" / f"scene_new_{i}.xml" for i in range(3, 4)]
ALGOS = ("QNN/DQN", "REINFORCE", "Actor-Critic")
RANDOM_POINTS = False
SEED = 42  # same pairs as test_algos.py; None for fresh random pairs
N_PAIRS = 1
FIXED_PAIRS = [((4, 3), (7, 11))]  # edit; validated separately for each scene
PAUSE_BETWEEN_RUNS = 1.5
EE_SITE = "attachment_site"
EE_BODY = "link6"
TOOL_AXIS = np.array([0., 0., 1.])
DOWN = np.array([0., 0., -1.])
TOOL_HEIGHT = 0.01
SUBSTEPS = 10
ENABLE_ARM_COLLISION = False


def run_scene(scene, grid, pairs, policies, log):
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    board_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "board")
    bx, by, bz = model.geom_pos[board_id]
    hx, hy, hz = model.geom_size[board_id]

    def cell_to_world(ix, iy, height):
        return np.array([bx-hx+(ix+.5)*2*hx/grid.NX,
                         by-hy+(iy+.5)*2*hy/grid.NY, bz+hz+height])

    # ---------- arm joints ----------
    HINGE = int(mujoco.mjtJoint.mjJNT_HINGE)
    SLIDE = int(mujoco.mjtJoint.mjJNT_SLIDE)
    joint_ids = []
    for j in range(model.njnt):
        if int(model.jnt_type[j]) in (HINGE, SLIDE):
            joint_ids.append(j)
    joint_ids = joint_ids[:6]
    if len(joint_ids) < 6:
        raise SystemExit(f"Found only {len(joint_ids)} arm joints, expected 6. Check xarm6.xml.")

    qadr = []
    dofadr = []
    low = []
    high = []
    for j in joint_ids:
        qadr.append(model.jnt_qposadr[j])
        dofadr.append(model.jnt_dofadr[j])
        if model.jnt_limited[j]:
            low.append(model.jnt_range[j][0])
            high.append(model.jnt_range[j][1])
        else:
            low.append(-np.pi)
            high.append(np.pi)
    low = np.array(low)
    high = np.array(high)
    HOME_Q = np.clip(model.qpos0[qadr], low, high)

    # ---------- the tool (site if it exists, otherwise a body) ----------
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, EE_SITE)
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, EE_BODY)
    if site_id >= 0:
        print(f"Tool = site '{EE_SITE}'")
    elif body_id >= 0:
        print(f"Site '{EE_SITE}' not found, using body '{EE_BODY}' as the tool")
    else:
        print("Neither the site nor the body was found. Sites and bodies in your model:")
        for i in range(model.nsite):
            print("  site:", mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, i))
        for i in range(model.nbody):
            print("  body:", mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i))
        raise SystemExit("Set EE_SITE or EE_BODY at the top to one of these names.")


    def tool_position():
        """World position of the tool."""
        if site_id >= 0:
            return data.site_xpos[site_id].copy()
        return data.xpos[body_id].copy()


    def tool_rotation():
        """3x3 rotation matrix of the tool."""
        if site_id >= 0:
            return data.site_xmat[site_id].reshape(3, 3).copy()
        return data.xmat[body_id].reshape(3, 3).copy()


    def solve_ik(target, q_start):
        """Find joint angles so the tool is at 'target' with the tool pointing down."""
        q = q_start.copy()
        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        for i in range(300):
            data.qpos[qadr] = q
            mujoco.mj_kinematics(model, data)      # only kinematics (faster than mj_forward)
            mujoco.mj_comPos(model, data)
            pos = tool_position()
            axis = tool_rotation() @ TOOL_AXIS
            err = np.concatenate([target - pos, np.cross(axis, DOWN)])   # position error + tilt error
            if np.linalg.norm(err[:3]) < 0.002 and np.linalg.norm(err[3:]) < 0.05:
                return q, True
            if site_id >= 0:
                mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
            else:
                mujoco.mj_jacBody(model, data, jacp, jacr, body_id)
            J = np.vstack([jacp[:, dofadr], jacr[:, dofadr]])
            dq = J.T @ np.linalg.solve(J @ J.T + 0.05 ** 2 * np.eye(6), err)
            q = np.clip(q + np.clip(dq, -0.3, 0.3), low, high)
        return q, False


    def go_to(target, q_start):
        """IK from the current pose; if that fails, try a few random starting poses."""
        q, ok = solve_ik(target, q_start)
        if ok:
            return q, True
        for k in range(20):
            q, ok = solve_ik(target, np.random.uniform(low, high))
            if ok:
                return q, True
        return q_start, False


    # ---------- collision display (arm parts that touch something turn red) ----------
    RED = np.array([1.0, 0.0, 0.0, 1.0])

    # the root body of the arm (the child of the world that holds the joints)
    arm_root = model.jnt_bodyid[joint_ids[0]]
    while model.body_parentid[arm_root] != 0:
        arm_root = model.body_parentid[arm_root]


    def is_arm_body(b):
        """True if body b belongs to the arm."""
        while b != 0:
            if b == arm_root:
                return True
            b = model.body_parentid[b]
        return False


    # arm geoms with collision switched OFF can never touch anything
    off_geoms = []
    arm_geom_count = 0
    for g in range(model.ngeom):
        if is_arm_body(model.geom_bodyid[g]):
            arm_geom_count = arm_geom_count + 1
            if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
                off_geoms.append(g)
    print(f"Arm geoms: {arm_geom_count} total, {len(off_geoms)} with collision OFF")
    if ENABLE_ARM_COLLISION:
        for g in off_geoms:
            model.geom_contype[g] = 1
            model.geom_conaffinity[g] = 1
        print(f"  ENABLE_ARM_COLLISION = True: collision switched ON for {len(off_geoms)} arm geoms")

    original_rgba = model.geom_rgba.copy()

    # contacts that already exist at the home pose (e.g. the base touching its mount) are ignored
    data.qpos[qadr] = HOME_Q
    mujoco.mj_forward(model, data)
    baseline_pairs = set()
    for i in range(data.ncon):
        c = data.contact[i]
        baseline_pairs.add((min(c.geom1, c.geom2), max(c.geom1, c.geom2)))


    def get_contacts():
        """All contact pairs (geom ids) that are not in the home-pose baseline."""
        found = []
        for i in range(data.ncon):
            c = data.contact[i]
            pair = (min(c.geom1, c.geom2), max(c.geom1, c.geom2))
            if pair not in baseline_pairs:
                found.append(pair)
        return found


    def update_colors():
        """Turn arm geoms red while they touch something, normal colour otherwise.
        Call this right after mj_forward (which finds the contacts)."""
        model.geom_rgba[:] = original_rgba
        for pair in get_contacts():
            for g in pair:
                if is_arm_body(model.geom_bodyid[g]):
                    model.geom_rgba[g] = RED


    # ---------- markers ----------
    start_mocap = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "start")]
    goal_mocap = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "goal")]


    def show_markers(start, goal):
        data.mocap_pos[start_mocap] = cell_to_world(start[0], start[1], 0.015)
        data.mocap_pos[goal_mocap] = cell_to_world(goal[0], goal[1], 0.015)



    def follow_path(viewer, path):
        mujoco.mj_resetData(model, data)
        data.qpos[qadr] = HOME_Q
        show_markers(start, goal)
        mujoco.mj_forward(model, data)
        update_colors()
        viewer.sync()
        time.sleep(1.5)
        p_now = cell_to_world(*path[0], TOOL_HEIGHT)
        q, ok = go_to(p_now, HOME_Q)
        if not ok:
            return "start IK failed", 0
        data.qpos[qadr] = q
        mujoco.mj_forward(model, data)
        update_colors()
        viewer.sync()
        for i, cell in enumerate(path[1:], 1):
            p_next = cell_to_world(*cell, TOOL_HEIGHT)
            for k in range(1, SUBSTEPS + 1):
                if not viewer.is_running():
                    return "viewer closed", i-1
                p = p_now + (p_next-p_now)*k/SUBSTEPS
                old_q = q.copy()
                q, ok = solve_ik(p, q)
                if not ok:
                    data.qpos[qadr] = old_q
                    mujoco.mj_forward(model, data)
                    viewer.sync()
                    return "IK failed", i-1
                data.qpos[qadr] = q
                mujoco.mj_forward(model, data)
                update_colors()
                viewer.sync()
                time.sleep(0.03)
            p_now = p_next
        return "path displayed", len(path)-1

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = 1
        for i, (start, goal, shortest) in enumerate(pairs, 1):
            log(f"\nPair {i}: {start} -> {goal} | shortest={shortest}")
            for name, policy in policies.items():
                if not viewer.is_running():
                    return False
                log(f"Running {name}")
                status, moves, reward, ms, path = evaluate(grid, policy, start, goal)
                log(f"  Grid: {status}, moves={moves}, reward={reward}")
                result, completed = follow_path(viewer, path)
                log(f"  Arm: {result}, completed moves={completed}, goal reached={result == 'path displayed' and status == 'success'}")
                time.sleep(PAUSE_BETWEEN_RUNS)
    return True


def main():
    policies = {name: load_policy(name, MODELS[name]) for name in ALGOS}
    tasks = []
    for i, scene in enumerate(SCENES):
        grid = Grid(scene)
        if RANDOM_POINTS:
            pairs = grid.pairs(N_PAIRS, None if SEED is None else SEED+i)
        else:
            pairs = []
            for start, goal in FIXED_PAIRS:
                if grid.is_blocked(*start) or grid.is_blocked(*goal) or start == goal:
                    raise ValueError(f"{scene.name}: invalid pair {start} -> {goal}")
                shortest = grid.distances(start).get(goal)
                if shortest is None:
                    raise ValueError(f"{scene.name}: disconnected pair {start} -> {goal}")
                pairs.append((start, goal, shortest))
        tasks.append((scene, grid, pairs))
    with (ROOT / "test" / "simulation_results.txt").open("w", encoding="utf-8") as f:
        def log(msg):
            print(msg, flush=True)
            f.write(msg + "\n")
            f.flush()
        for scene, grid, pairs in tasks:
            log(f"\n=== {scene.name} ===")
            if not run_scene(scene, grid, pairs, policies, log):
                break


if __name__ == "__main__":
    main()

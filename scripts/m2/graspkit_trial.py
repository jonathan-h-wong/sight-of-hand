"""GraspKit MANO tabletop grasps on prepared generated objects, with per-link contact forces from the simulator.

Inputs: --prep DIR from graspkit_prep.py (<name>/collision.glb resting on z=0, meta.json with mass_kg).
Pipeline (GraspKit's `mano_right_dex1b_v0_4_mini_tabletop` experiment settings):
  Warp grasp optimiser (force closure + contact + penetration vs object and table + hand-up prior)
  -> filters and motion plan (approach -> grasp -> lift)
  -> ManiSkill (SAPIEN/PhysX) rollout with lift test and sideways pushes, once per object mass setting.
During each rollout the net contact force between every hand link and the object (and object vs table) is read from
PhysX each control step and stored next to the rolled-out hand qpos and object pose.

Outputs in --out: squeeze_<s>/mass_<m>/<name>.npz and summary.json.
"""

import argparse
import dataclasses
import glob
import json
import os
import time

import numpy as np
import torch
from robokit.assets.robots.end_effectors import mano_hand

from graspkit.configs.env_config import MsEnvConfig
from graspkit.configs.experiment import build_experiment_config
from graspkit.configs.experiment_config import EnvConfig
from graspkit.datasets.graspkit_data import GraspKitData
from graspkit.envs import build_env
from graspkit.stages.grasp_optim import BoxDescription, MeshDescription, SceneDescription, WarpGraspOptimizer
from graspkit.stages.grasp_traj_build import build_planning_traj_builder

EXPERIMENT = "mano_right_dex1b_v0_4_mini_tabletop"
TABLE = (0.6, 0.6, 0.1)


def scenes_from_prep(prep):
    descs, metas = [], []
    for mj in sorted(glob.glob(os.path.join(prep, "*", "meta.json"))):
        meta = json.load(open(mj))
        name = meta["name"]
        obj = MeshDescription(actor_id=name, collision_mesh_path=os.path.join(os.path.dirname(mj), "collision.glb"),
                              scales=(1.0, 1.0, 1.0))
        obj.position = (0.0, 0.0, -obj.get_bounds()[2][0] + 1e-4)
        table = BoxDescription(actor_id="table", size=TABLE, position=(0.0, 0.0, -TABLE[2] / 2))
        descs.append(SceneDescription(scene_id=name, target_actor_id=name, boxes={"table": table}, meshes={name: obj}))
        metas.append(meta)
    return descs, metas


class ForceRecorder:
    """Wraps the ManiSkill env's step/reset to read PhysX pairwise contact forces each control step."""

    def __init__(self, ms_env):
        self.ms, self.uw = ms_env, ms_env.unwrapped
        self.cur, self.batches, self.on = [], [], True
        self._step, self._reset = ms_env.step, ms_env.reset
        ms_env.step, ms_env.reset = self.step, self.reset

    @property
    def link_names(self):
        return [link.name for link in self.uw.agent.robot.links]

    def step(self, action):
        out = self._step(action)
        if self.on:
            sc, obj = self.uw.scene, self.uw.target_actor
            f = [sc.get_pairwise_contact_forces(link, obj) for link in self.uw.agent.robot.links]
            f.append(sc.get_pairwise_contact_forces(obj, self.uw.table_scene.table))
            self.cur.append(torch.stack(f, 1).float().cpu())  # (num_envs, links + 1, 3), newtons, world frame
        return out

    def reset(self, *a, **k):
        self.flush()
        return self._reset(*a, **k)

    def flush(self):
        if self.cur:
            self.batches.append(torch.stack(self.cur, 1))  # (num_envs, T, links + 1, 3)
            self.cur = []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--iters", type=int, default=None, help="optimiser iterations (GraspKit default 6000)")
    ap.add_argument("--masses", default="0.01,real", help="comma list: a mass in kg, or 'real' (meta.json mass_kg)")
    ap.add_argument("--accel", type=float, default=50.0,
                    help="push strength as acceleration (m/s^2): GraspKit's MANO setting is 0.5 N on 0.01 kg")
    ap.add_argument("--rendering", type=int, default=1)
    ap.add_argument("--squeeze", default="2.0,0.5",
                    help="post-grasp finger closing step(s) (GraspKit's MANO setting 2.0); sets how hard fingers press")
    ap.add_argument("--lift-steps", type=int, default=50)
    ap.add_argument("--lift-m", type=float, default=0.15)
    a = ap.parse_args()
    dev = torch.device("cuda")
    os.makedirs(a.out, exist_ok=True)

    cfg = build_experiment_config(EXPERIMENT)
    go = cfg.grasp_optim if a.iters is None else dataclasses.replace(cfg.grasp_optim, num_iters=a.iters)
    # GraspKit's mano_right config has no contact-points file, which its contact-avoid filter asserts on;
    # use robokit's curated MANO contact points (for the optimiser's contact candidates too).
    robot = dataclasses.replace(cfg.robot_config, contact_points_path=str(mano_hand.CONTACT_POINTS_PATH_RIGHT))
    descs, metas = scenes_from_prep(a.prep)
    names = [d.scene_id for d in descs]
    print(f"{len(descs)} objects: {names}", flush=True)

    t0 = time.time()
    opt = WarpGraspOptimizer(go, robot, dev, fixed_base_robot_config=cfg.traj_builder.fixed_base_robot_config)
    batch = GraspKitData(scene_ids=names, scene_descriptions=descs)
    batch.grasp_qpos = opt.optimize(descs, a.samples)
    costs = {k: v.float().cpu().numpy() for k, v in opt.compute_costs(descs, batch.grasp_qpos).items()}
    t_opt = time.time() - t0
    grasp_qpos = batch.grasp_qpos
    summary = dict(experiment=EXPERIMENT, samples=a.samples, t_opt_s=t_opt, objects=names, runs={})
    for sq in [float(x) for x in a.squeeze.split(",")]:
        # GraspKit's MANO planner has no post-grasp steps, so the hand never lifts: add a lift (lift_m up).
        mpc = dataclasses.replace(cfg.traj_builder.motion_planner, num_steps_post_grasp=a.lift_steps,
                                  lifting_dist=a.lift_m, post_grasp_hand_grad_move=sq)
        tb = build_planning_traj_builder(cfg, dev, motion_planner=mpc, robot_config=robot)
        batch = GraspKitData(scene_ids=names, scene_descriptions=descs, grasp_qpos=grasp_qpos)
        batch, filt = tb.build(batch)
        masks = {k: v.cpu().numpy() for k, v in tb.last_masks.items()}
        mp = (batch.pre_traj_penetration <= 0.005)
        print(f"squeeze {sq}: filter {filt.float().mean():.1%}; motion plan {mp.float().mean():.1%}; "
              f"plan steps {batch.full_traj_qpos.shape[2]}", flush=True)
        for ms in a.masses.split(","):
            per_obj = ms == "real"
            mass_list = [m["mass_kg"] for m in metas] if per_obj else [float(ms)] * len(metas)
            # ManiSkill takes one object mass per env build: group objects by mass.
            groups = {}
            for i, m in enumerate(mass_list):
                groups.setdefault(m, []).append(i)
            run = f"squeeze_{sq}/mass_{ms}"
            d_out = os.path.join(a.out, run)
            os.makedirs(d_out, exist_ok=True)
            res = {}
            for m, idx in sorted(groups.items()):
                t1 = time.time()
                sub = GraspKitData(scene_ids=[names[i] for i in idx], scene_descriptions=[descs[i] for i in idx])
                for f in ("grasp_qpos", "pre_grasp_qpos", "post_grasp_qpos", "full_traj_qpos", "pre_traj_penetration"):
                    setattr(sub, f, getattr(batch, f)[idx])
                ecfg = EnvConfig(ms_env_config=MsEnvConfig(robot_uid="mano_right_floating_base"), load_scenes=True,
                                 control_freq=50, object_mass=m, target_lift_dist=0.08,
                                 perturbation_magnitude=a.accel * m, num_envs=len(idx) * a.samples)
                env = build_env(ecfg, robot, dev, enable_rendering=bool(a.rendering))
                rec = ForceRecorder(env._ms_env)
                info = env.evaluate(sub, record=True)
                rec.flush()
                forces = torch.cat(rec.batches, 0) if rec.batches else None  # (len(idx)*K, T, L+1, 3)
                rolls = env.last_rollouts
                links = rec.link_names
                env.close()
                for j, i in enumerate(idx):
                    rs = sorted([r for r in rolls if r.scene_id == names[i]], key=lambda r: r.grasp_index)
                    out = dict(
                        grasp_qpos=batch.grasp_qpos[i].cpu().numpy(),
                        pre_grasp_qpos=batch.pre_grasp_qpos[i].cpu().numpy(),
                        post_grasp_qpos=batch.post_grasp_qpos[i].cpu().numpy(),
                        plan_qpos=batch.full_traj_qpos[i].cpu().numpy().astype(np.float32),
                        sim_qpos=np.stack([r.qpos for r in rs]).astype(np.float32),
                        sim_obj_pose=np.stack([r.obj_pose for r in rs]).astype(np.float32),
                        filter_ok=filt[i].cpu().numpy(), mp_ok=mp[i].cpu().numpy(),
                        pre_traj_penetration=batch.pre_traj_penetration[i].cpu().numpy(),
                        link_names=np.array(links + ["object_vs_table"]), mass_kg=m, squeeze=sq,
                        **{f"sim_{k}": v[j].cpu().numpy() for k, v in info.items()},
                        **{f"filter_{k}": v[i] for k, v in masks.items()},
                        **{f"cost_{k}": v[i] for k, v in costs.items()},
                    )
                    if forces is not None:
                        out["contact_force"] = forces[j * a.samples:(j + 1) * a.samples].numpy().astype(np.float32)
                    np.savez_compressed(os.path.join(d_out, f"{names[i]}.npz"), **out)
                    ok = out["filter_ok"] & out["mp_ok"] & out["sim_success"]
                    res[names[i]] = dict(mass=m, sim=float(out["sim_success"].mean()), final=float(ok.mean()),
                                         lifted=float(out.get("sim_is_lifted", np.zeros(1)).mean()),
                                         grasped=float(out.get("sim_is_strict_grasped", np.zeros(1)).mean()))
                print(f"{run} ({m} kg, {len(idx)} objects): {time.time() - t1:.0f}s "
                      f"{ {names[i]: round(res[names[i]]['final'], 2) for i in idx} }", flush=True)
            summary["runs"][run] = res
            json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps({k: {n: r["final"] for n, r in v.items()} for k, v in summary["runs"].items()}, indent=1))


if __name__ == "__main__":
    main()

"""Do the camera images belong to the same control step as the joint readings? (No camera lag, no blending of frames.)

    OMNI_KIT_ACCEPT_EULA=YES python check_alignment.py --headless [--out $A2W_DATA/checks/alignment]

Scene: ur5e_env's base scene (table, arm, wrist camera) plus an exterior camera and a red cube; the renderer settings are
the same as in the data collection (same app, same camera config). Recording convention under test: after env.step(a_t)
returns, the image and the joint readings both show the state at the end of that control step.

Tests
  1. arm teleport: hold at pose A, write pose B straight into the sim, step once. The image of that step should already be
     B. lag = |I_k - I_B| / |I_A - I_B| per camera: 0 = B (no lag), 1 = still A (one frame late), between = blended.
  2. cube teleport (as at an episode reset): same measure for the exterior camera, arm still.
  3. commanded motion: the arm starts and stops a smooth joint motion; the step at which the image starts/stops changing
     must be the step at which the measured joints start/stop changing. Also writes frames with the measured TCP
     projected into the exterior image (green dot), to check by eye.
Writes lag numbers to result.json and the pictures next to it.

Result (2026-11-19, RTX 4080 SUPER): with Isaac Lab's default antialiasing (DLSS) the frame of the teleport step still
shows most of the old state (cube: 93 of 110 changed pixels stale), i.e. frames are blended over time. With FXAA or Off
the frame is the new state (16-18 stale pixels, the rest converge within a step or two) at the same speed, so ur5e_env
sets FXAA. The wrist image starts and stops changing in the same steps as the measured joints.
"""
import argparse
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import paths  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, default=paths.DATA / "checks" / "alignment")
ap.add_argument("--aa", default="", help="antialiasing mode to test (Off, FXAA, DLSS, TAA, DLAA); default: ur5e_env's (FXAA)")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import time  # noqa: E402

import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.spatial.transform import Rotation as R  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import RigidObjectCfg  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402

import robot_defs as n  # noqa: E402
import ur5e_env as E  # noqa: E402

EYE, LOOK = (1.6, -1.2, 1.65), (0.4, 0.0, 0.85)
CUBE_A, CUBE_B = (0.45, 0.22, E.TABLE_Z + 0.03), (0.45, -0.22, E.TABLE_Z + 0.03)


@configclass
class SceneCfg(E.SceneCfg):
    cam_ext = E._camera("cam_ext", EYE, 14.0, rot=E.look_at_quat(EYE, LOOK))
    cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/cube",
        spawn=sim_utils.CuboidCfg(size=(0.06, 0.06, 0.06), rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                                  mass_props=sim_utils.MassPropertiesCfg(mass=0.1), collision_props=sim_utils.CollisionPropertiesCfg(),
                                  visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.1, 0.1))),
        init_state=RigidObjectCfg.InitialStateCfg(pos=CUBE_A),
    )


@configclass
class EnvCfg(E.Ur5eEnvCfg):
    scene: SceneCfg = SceneCfg(num_envs=1, env_spacing=4.0)


cfg = EnvCfg()
E.use_simple_gripper(cfg)
if args.aa:
    cfg.sim.render.antialiasing_mode = args.aa
env = ManagerBasedRLEnv(cfg)
env.reset()
dev = env.device
robot, cube = env.scene["robot"], env.scene["cube"]
ARM = robot.find_joints(list(n.ARM_JOINTS), preserve_order=True)[0]
CAMS = ("cam_ext", "cam_wrist")
QA = np.array(E.READY_Q)
QB = QA + np.array([0.7, 0.25, -0.3, 0.2, 0.0, 0.5])
args.out.mkdir(parents=True, exist_ok=True)


def step(q):
    env.step(torch.tensor([[*q, 0.0]], dtype=torch.float32, device=dev))
    return {c: env.scene[c].data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.float32) for c in CAMS}


def hold(q, k):
    for _ in range(k):
        im = step(q)
    return im


def teleport_arm(q):
    robot.write_joint_state_to_sim(torch.tensor([q], dtype=torch.float32, device=dev), torch.zeros(1, 6, device=dev), joint_ids=ARM)
    env.action_manager.get_term("arm").reset()


def lag(i_k, i_old, i_new):
    return float(np.abs(i_k - i_new).mean() / max(np.abs(i_old - i_new).mean(), 1e-6))


def u8(im):
    return np.clip(im, 0, 255).astype(np.uint8)


res = {}

# ---- 1. arm teleport A -> B --------------------------------------------------------------------------------------
I_A = hold(QA, 40)
noise = {c: float(np.abs(hold(QA, 1)[c] - I_A[c]).mean()) for c in CAMS}  # frame-to-frame change with nothing moving
teleport_arm(QB)
I_k = step(QB)
I_k1 = step(QB)
I_B = hold(QB, 40)
res["static_noise"] = noise
res["arm_teleport"] = {c: dict(lag_step_k=round(lag(I_k[c], I_A[c], I_B[c]), 3), lag_step_k1=round(lag(I_k1[c], I_A[c], I_B[c]), 3),
                               change_A_to_B=round(float(np.abs(I_A[c] - I_B[c]).mean()), 2)) for c in CAMS}
imageio.imwrite(args.out / "arm_teleport.png", np.concatenate([np.concatenate([u8(x[c]) for x in (I_A, I_k, I_k1, I_B)], 1) for c in CAMS], 0))

# ---- 2. cube teleport (arm still at B) ---------------------------------------------------------------------------
C_A = hold(QB, 5)
cube.write_root_pose_to_sim(torch.tensor([[*CUBE_B, 1.0, 0.0, 0.0, 0.0]], device=dev))
cube.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))
C_k = step(QB)
C_k1 = step(QB)
C_B = hold(QB, 40)
res["cube_teleport"] = dict(lag_step_k=round(lag(C_k["cam_ext"], C_A["cam_ext"], C_B["cam_ext"]), 3),
                            lag_step_k1=round(lag(C_k1["cam_ext"], C_A["cam_ext"], C_B["cam_ext"]), 3),
                            change_A_to_B=round(float(np.abs(C_A["cam_ext"] - C_B["cam_ext"]).mean()), 2))
imageio.imwrite(args.out / "cube_teleport.png", np.concatenate([u8(x["cam_ext"]) for x in (C_A, C_k, C_k1, C_B)], 1))

# ---- 3. commanded motion B -> A: when do the image and the joints start / stop changing? ------------------------
names = robot.body_names
pads = [names.index(b) for b in ("left_pad_phys", "right_pad_phys")]
ext = env.scene["cam_ext"]


def tcp_pixel():
    """Measured TCP (midpoint of the two pad bodies) projected into the exterior camera (pixel u, v)."""
    p = robot.data.body_pos_w[0, pads].mean(0).cpu().numpy()
    K = ext.data.intrinsic_matrices[0].cpu().numpy()
    w, x, y, z = ext.data.quat_w_ros[0].cpu().numpy()
    pc = R.from_quat([x, y, z, w]).inv().apply(p - ext.data.pos_w[0].cpu().numpy())  # ROS camera frame: z forward
    u = K @ (pc / pc[2])
    return u[0], u[1]


frames, q_meas, pix = [], [], []
prev = hold(QB, 10)
q_meas.append(robot.data.joint_pos[0, ARM].cpu().numpy())
seq = [QB] * 5 + [QB + (QA - QB) * (0.5 - 0.5 * np.cos(np.pi * k / 20)) for k in range(1, 21)] + [QA] * 15
for q in seq:
    im = step(q)
    frames.append(im)
    q_meas.append(robot.data.joint_pos[0, ARM].cpu().numpy())
    pix.append(tcp_pixel())
q_meas = np.array(q_meas)
dq = np.abs(np.diff(q_meas, axis=0)).max(1)  # joint change during step t [rad]
out = {}
for c in CAMS:
    di = np.array([np.abs(frames[t][c] - (frames[t - 1][c] if t else prev[c])).mean() for t in range(len(frames))])
    thr_i = 5 * max(noise[c], 0.05)
    moving_q, moving_i = dq > 1e-3, di > thr_i
    out[c] = dict(joints_start=int(np.argmax(moving_q)), image_start=int(np.argmax(moving_i)),
                  joints_stop=int(len(moving_q) - np.argmax(moving_q[::-1])), image_stop=int(len(moving_i) - np.argmax(moving_i[::-1])),
                  image_change=[round(float(x), 2) for x in di], joint_change_mrad=[round(float(x) * 1000, 1) for x in dq])
res["commanded_motion"] = out
strip = []
for t in range(0, len(frames), 3):
    im = u8(frames[t]["cam_ext"]).copy()
    u, v = map(int, map(round, pix[t]))
    if 2 <= u < im.shape[1] - 2 and 2 <= v < im.shape[0] - 2:
        im[v - 2:v + 3, u - 2:u + 3] = (0, 255, 0)
    strip.append(im)
imageio.imwrite(args.out / "motion_tcp.png", np.concatenate([np.concatenate(strip[i:i + 7], 1) for i in range(0, 14, 7)], 0))

t = time.time()
hold(QA, 50)
res["ms_per_step"] = round((time.time() - t) / 50 * 1000, 1)
import carb  # noqa: E402

res["rtx_settings"] = {k: carb.settings.get_settings().get(k) for k in ("/rtx/post/aa/op", "/rtx/post/dlss/execMode", "/rtx/rendermode")}
(args.out / "result.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "commanded_motion"}, indent=1))
for c, r in out.items():
    print(c, {k: v for k, v in r.items() if not isinstance(v, list)})
print("wrote", args.out, flush=True)
env.close()
sys.stdout.flush()
import os  # noqa: E402

os._exit(0)

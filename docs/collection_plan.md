# Configurable data collection: design and plan

Status (2026-11-26): design agreed, Stage 0 almost done (one step left: choose the camera). Branch `configurable-collection`.

Goal: collect datasets in Isaac Sim with configurable tasks: where the object comes from, where it goes, and which
objects are in the scene. Collect several episodes in parallel. The same recordings are used for two kinds of training:

- the A2World world model (`finetune/`);
- an imitation-learning (IL) policy.

## Agreed design

### Tasks
- **Sources:** drawer 0 / 1 / 2, a shelf level (lower / upper), or the scanner pad.
- **Destinations:** the grey tray on the counter ("the counter" means this tray), or the scanner pad.
- **Routes can chain stops:** e.g. drawer → scanner pad → tray. A task is a sequence of skills: open the drawer if
  needed, pick, place, (pick, place, ...).
- **The task names the object.** If anything fails, the episode fails. Today's "try another object from the same place"
  is removed.

### Objects
- The existing 10 YCB objects are enough. The groups are `SHORT` (for the crates) and `TALL` (for the shelf) in
  `pick_place.py`.
- **Object pool:** spawn each object once (`obj_<key>`) and park the unused ones out of every camera's view. They can't
  go under the floor, because the ground plane pushes them back up. The chosen objects are teleported into their slots
  at each reset:
  - 3 crates;
  - 2 per shelf level;
  - the scanner pad.
- cuRobo loads all 10 meshes once and switches the unused ones off.

### Configuration
There are two layers:

1. **A collection file** (`ur5e_sim/configs/<name>.yaml`) describes what episodes should look like.
2. **A sampler** turns it into one concrete plan per episode:
   - the objects in each slot;
   - the source slot, and therefore the target object;
   - the route;
   - a seed for that episode.

   The plan is saved with the episode, so it can be reproduced. The sampler keeps the scene consistent with the task:
   - the source slot is always filled;
   - the scanner pad is empty if the route passes through it;
   - a crate is opened only when it is the source.

```yaml
seed: 1
episodes: 1000
record_failures: true
failure_tail_s: 2.0
scene:
  drawers: [short, short, short]        # per crate: a group, a YCB key, or empty
  shelf: {lower: [tall, tall], upper: [tall, tall]}
  scanner: empty                         # empty | short | tall | any | a key
tasks:
  - {name: drawer_to_tray,           weight: 2, source: {drawer: [0, 1, 2]},      route: [tray]}
  - {name: shelf_to_scanner_to_tray, weight: 1, source: {shelf: [lower, upper]}, route: [scanner, tray]}
  - {name: scanner_to_tray,          weight: 1, source: scanner,                  route: [tray]}
```

### Recording
One raw recording serves both trainings; a separate converter builds each training set from it.

- **Cameras:** only what A2World needs: one outside camera (A2World's "agentview") and the wrist camera, both
  256×256, at 10 Hz (= the control rate). No camera randomisation; sim-to-real is not a goal.
- **One folder per episode:**
  ```
  out/ep_s<seed>_<idx:05d>/
    cam_ext.mp4  cam_wrist.mp4   # H.264, crf ~18, exactly N frames (decoded again after writing to check the count)
    lowdim.npz   # N rows of observations, recorded BEFORE the action of that step, and N-1 actions:
                 #   action[t] = [6 arm joint targets, finger command], exactly as sent to env.step (= the IL action)
                 #   also: measured joint positions/velocities, TCP pose, finger positions, crate slides,
                 #   poses of the objects in use, phase id
    meta.json    # episode plan, executed skills with their start/end steps, outcome, failure reason,
                 # frame count, timings
  ```
- **World-model actions** are computed afterwards from the measured TCP changes, as `finetune/convert_to_train.py` does
  now.
- **No language instructions for now.** `meta.json` records what was done, so captions can be generated later.
- **Failures:**
  - Saving failed episodes is a config switch: the world model wants them, IL does not.
  - A failed episode stops recording 2 s (20 steps) after the failure.
  - An episode that fails before any motion is only logged.
  - **In-hand check:** while the robot holds an object, every step checks the object is still in the gripper, so a
    drop is caught when it happens.
- **Reading the videos:** decode them by frame index, from the start, never by timestamp (some readers seek by
  timestamp and can land a frame off).

## Stage 0 results (done, committed)

| Topic | Finding | What changed |
|---|---|---|
| Frame alignment | Isaac Lab's default anti-aliasing (DLSS) blends earlier frames into each image. After a teleport, most of the old state was still in that step's frame (cube: 93 of 110 changed pixels stale). With FXAA: 16-18 stale pixels, the rest settle in a step or two. Same speed. The wrist image starts and stops changing in the same steps as the measured joints. | `ur5e_env.py` sets `antialiasing_mode = "FXAA"`. Check: `ur5e_sim/tools/check_alignment.py` (`--aa` to compare modes). |
| Speed | Rendering is not the bottleneck. GPU PhysX waits ~4.5 ms per physics substep (12 per control step): 88 ms per step with cameras, 76 ms without. CPU PhysX: 27 ms per step with cameras. With CPU physics, 10/10 episodes put the object in the tray. | `pick_place.py` defaults to `--device cpu` (physics only; cuRobo and rendering stay on the GPU). `--profile` profiles `env.step`. |
| GPU memory | About 12 GB per process: cuRobo/torch 7.2 GiB, Isaac about 4.5 GB. Only one process fits on a 16 GB card. | None yet. Reduce cuRobo's memory in Stage 6 (fewer cached obstacles, smaller IK batch) to fit 2 per GPU. |
| Episode time (CPU physics) | Start-up 35 s (Isaac + scene + cuRobo warm-up). Episodes take 13-23 s, of which planning is 5-12 s. Planning failures cost much more (one episode: 76 s). | None. |
| Outside camera | Neither existing camera (`cam_a`, `cam_b`) sees into an open crate: from `cam_a` the tray hides it. Six steeper views from above the counter all see the crate, tray, scanner, shelf and arm. Best: **c3** (eye 0.8, -0.75, 2.5; look-at 0, -0.05, 0.9; focal 17 mm) and **c1** (eye 0.45, -0.85, 2.7; look-at 0, 0, 0.9; focal 17 mm). | **Next step:** see below. |

Stage 0 was measured on an RTX 4080 SUPER (16 GB) with 24 CPU threads. On another machine, re-run the timing and
check the GPU memory budget.

## Next step: choose the outside camera

Render the two candidates with all crates open. Then check, at 256 px:

- the crates' contents are visible;
- the lower shelf level is visible;
- the scanner pad is visible.

Then make the chosen view the episode camera `cam_ext` and drop `cam_a` / `cam_b`. From `ur5e_sim/scene/`:

```bash
OMNI_KIT_ACCEPT_EULA=YES python pick_place.py --headless --stills --stills-size 512x512 --stills-open 0,1,2 \
  --out $A2W_DATA/episodes/stills --stills-cams c1,c3 \
  --stills-extra "c1=0.45,-0.85,2.7,0.0,0.0,0.9,17;c3=0.8,-0.75,2.5,0.0,-0.05,0.9,17"
```

## Remaining stages
Each stage ends with something to run and check before the next one starts. Commit as you go.

1. **Restructure without changing behaviour.** Split `scene/pick_place.py` (700 lines, state shared across the module)
   into:

   | File | Contents |
   |---|---|
   | `scene/scene.py` | `SceneCfg`, `EnvCfg`, cameras |
   | `scene/skills.py` | A `Worker` class with all per-episode state (robot state, rng, recording) and the skills `open_drawer`, `pick`, `place`, `go_home` |
   | `scene/stills.py` | The `--stills` mode |
   | `scene/pick_place.py` | A small entry script |

   Check: one episode with the same seed gives the same motions as before.
2. **Object pool**, as described above. Check: several episodes in a row with different object sets, no restart.
3. **Scanner pad as a real surface.** Today it is only drawn, by `looks.py`. It needs:
   - a static collider in Isaac at `layout.SCANNER_*`;
   - a matching box in cuRobo's world (`layout.scanner_boxes()`, added to `world_config`);
   - **as a source:** the object starts in a random resting pose; grasp from above; get out by lifting straight up (a
     new `scanner` case in `tasks.plan_extraction`);
   - **as a destination:** drop poses on the glass, plus a success check (the object is resting, on the glass, at the
     pad's height);
   - **as a stop in a route:** place, back off, find a new grasp from where the object actually ended up, pick again.

   Check: drawer → scanner, scanner → tray, shelf → scanner → tray.
4. **Config and sampler.** `collect/config.py` reads and checks the YAML. `collect/sampler.py` is plain Python, no
   Isaac, with `pytest` tests. Remove the "try another object" fallback.
5. **Recording**, as described above, plus the in-hand check and the failure tail. Update `finetune/convert_to_train.py`:
   - read the new folder layout;
   - use `cam_ext` as the agent view;
   - drop `--also-ext2`;
   - add `--only-success`.

   Check: collect ~20 episodes, convert them, and confirm every video's frame count equals its number of `lowdim.npz`
   rows.
6. **Parallel collection.** `collect/launch.py --config X.yaml --workers K [--gpus 0,1]`:
   - splits episode indices across processes;
   - shows a combined progress count;
   - restarts a crashed worker where it stopped.

   Reduce cuRobo's GPU memory first. Isaac's `num_envs` copies of the scene are not planned: with CPU physics, separate
   processes are simpler.

Not in this plan:
- **The IL converter:** waits until an IL framework is chosen (LeRobot, robomimic, ...).
- **Language instructions.**

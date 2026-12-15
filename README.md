# Unitree G1 Motion Preview

Upload a G1 23-DoF motion reference and render an MP4 in MuJoCo. Use the preview to inspect pose, timing, posture, and foot placement before handing the same motion to training or evaluation. The renderer displays the poses stored in the uploaded file through forward kinematics. It does not simulate a policy or correct foot placement during playback.

## Run locally

1. Install Docker and Docker Compose.
2. From the repository directory, run `bash start.sh`. If Docker requires sudo on your host, run `DOCKER_SUDO=1 bash start.sh`.
3. Open [http://localhost:8003](http://localhost:8003).

The image uses Ubuntu 22.04, Python 3.11, and MuJoCo 3.3.7. It renders on CPU with software EGL by default. If EGL fails, try `MUJOCO_GL=osmesa bash start.sh`. To change the port, use `PREVIEW_PORT=8004 bash start.sh`.

## Use the web interface

1. Enter a **Preview name**, or leave it blank to use the name of your motion file.
2. Under **Reference motion (.npz or .csv)**, select the exact file you plan to train or evaluate with. If MotionStudio gave you a ZIP, extract and choose `motion_g1_23dof.npz`. For processed MJLab output, choose the NPZ used for training.
3. For an NPZ, the app reads the FPS from the file. For a CSV, choose the matching **Export preset** or select **Custom** and enter the FPS and root quaternion order provided by the exporter.
4. Click **Create preview** and wait for the progress bar to finish. Open **Render log** if the input is rejected or the render fails.
5. Play the preview to check timing, turns, and foot placement, then use **Download MP4** to save it. If a foot appears to float or penetrate the floor, check the source motion and its root conventions before using the file for training.
6. Use **Preview history** to reopen, rename, or delete past jobs. Wait for queued or running jobs to finish before deleting them. Stop the service with Ctrl+C or `docker compose down`.

## Supported motion formats

| Format | Expected data |
| --- | --- |
| MotionStudio or named G1 NPZ | `joint_names`, `joint_pos`, `root_pos`, `root_quat`, and `fps`. XYZ in metres, joint angles in radians, and quaternions in wxyz order. |
| Processed team MJLab G1 NPZ | Joint and body pose/velocity arrays in the bundled 23-DoF layout. The pelvis pose is read from `body_pos_w` and `body_quat_w`, and sampled body positions are checked against the scene. |
| Team CSV | 30 columns in the order root XYZ, root quaternion, and 23 joint angles. Use the MotionStudio preset for 30 FPS and wxyz, the default team training preset for 50 FPS and xyzw, or custom values from the exporter. |
| Named CSV | Root columns `root_x`, `root_y`, `root_z`, `root_qw`, `root_qx`, `root_qy`, `root_qz`, plus all 23 joint names. Columns are matched by name. |

Uploads are limited to 16 MiB and 120 seconds. NPZ loading disables pickle. The bundled G1 scene is a development model. Use the [asset notice and license](assets/g1/NOTICE.md) for its provenance. For a reference reconstructed from an incomplete source, the video shows the root trajectory actually stored in the uploaded NPZ.

## Project structure

| Path | Purpose |
| --- | --- |
| `web/app.py` | Upload API, job queue, history, log, and MP4 delivery |
| `web/preview.py` | Validate reference frames, map joints, and render offscreen playback |
| `web/index.html` | Upload form, progress, video player, and history |
| `web/requirements.txt` | Pinned Python dependencies |
| `assets/g1/` | Bundled G1 development scene, meshes, layout metadata, and license notices |
| `Dockerfile`, `compose.yaml`, `start.sh` | Build and start the local web service |

## Git and local files

Git tracks the application and its bundled development scene. Inputs, rendered MP4s, job metadata, and logs live under `data/<job ID>/` on the machine. Docker mounts `data/` so those jobs persist across restarts. Git excludes that directory, local environments, and uploaded motion or model files.

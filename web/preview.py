"""Render G1 reference poses directly, without policy inference or physics steps."""
import csv
import json
from pathlib import Path
import subprocess
import sys
from zipfile import BadZipFile, ZipFile

import numpy as np

SCENE = Path(__file__).resolve().parents[1] / "assets/g1/scene.xml"
FIELDS = {"joint_names", "joint_pos", "root_pos", "root_quat", "fps"}
MAX_BYTES = 16 * 1024 * 1024
MAX_SECONDS = 120
WIDTH, HEIGHT = 640, 480


def read_motion(path: Path, names: list[str], model, csv_fps: float = 50,
                csv_quaternion: str = "xyzw") -> tuple[np.ndarray, float, str]:
    """Read a supported G1 23-DoF reference in the supplied scene joint order."""
    if path.suffix.lower() == ".csv":
        return read_csv_motion(path, names, csv_fps, csv_quaternion)

    try:
        with ZipFile(path) as archive:
            members = archive.infolist()
            if len(members) > 32 or sum(member.file_size for member in members) > MAX_BYTES:
                raise ValueError("Expanded NPZ exceeds the preview limit")
            if len({member.filename for member in members}) != len(members):
                raise ValueError("NPZ contains duplicate member names")
        with np.load(path, allow_pickle=False) as motion:
            layout = json.loads(SCENE.with_name("mjlab23-layout.json").read_text())
            body_positions = None
            if FIELDS <= set(motion.files):
                joints = motion["joint_names"]
                if joints.shape != (23,) or joints.dtype.kind not in "US":
                    raise ValueError("Joint names must be a text array with 23 entries")
                joints = joints.astype(str).tolist()
                position, quaternion = motion["root_pos"], motion["root_quat"]
                format_name = "MotionStudio G1 23-DoF"
                if "street_reference_schema" in motion.files:
                    schema = motion["street_reference_schema"]
                    if schema.shape == () and schema.item() == "r1_nominal_reference_v1":
                        format_name = "Street NPZ · base-up and foot-derived height"
                    elif schema.shape == () and schema.item() == "r1_grounded_reference_v1":
                        format_name = "Street NPZ · contact-adjusted base"
            elif set(layout["motion_npz_keys"]) <= set(motion.files):
                joints = layout["joint_names"]
                body_positions, body_quats = motion["body_pos_w"], motion["body_quat_w"]
                count = len(layout["motion_body_names"])
                if (body_positions.ndim != 3 or body_positions.shape[1:] != (count, 3)
                        or body_quats.shape != (len(body_positions), count, 4)):
                    raise ValueError(f"Expected the team MJLab export with {count} body positions and quaternions")
                pelvis = layout["motion_body_names"].index("pelvis")
                position, quaternion = body_positions[:, pelvis], body_quats[:, pelvis]
                format_name = "Team MJLab G1 23-DoF"
            else:
                missing = FIELDS - set(motion.files)
                available = ", ".join(sorted(motion.files))
                raise ValueError(f"Unsupported NPZ. Missing MotionStudio fields: {', '.join(sorted(missing))}. "
                                 f"Available fields: {available}. Upload a MotionStudio or team MJLab G1 export.")
            if len(names) != 23 or len(set(joints)) != 23 or set(names) != set(joints):
                raise ValueError("Joint names differ from the 23-DoF G1 preview scene")
            frame_rate = motion["fps"]
            if frame_rate.shape not in ((), (1,)) or frame_rate.dtype.kind not in "iuf":
                raise ValueError("FPS must be a scalar or a one-element array")
            fps = float(frame_rate.item())
            if not 1 <= fps <= 240:
                raise ValueError("FPS must be between 1 and 240")
            angles = motion["joint_pos"]
    except BadZipFile as exc:
        raise ValueError("The upload is not a readable NPZ archive") from exc
    poses = motion_poses(angles, position, quaternion, joints, names, fps)
    if body_positions is not None:
        check_mjlab_layout(model, poses, body_positions, layout["motion_body_names"])
    return poses, fps, format_name


def read_csv_motion(path: Path, names: list[str], fps: float, quaternion_order: str) -> tuple[np.ndarray, float, str]:
    """Read team headerless CSV, or exact root and joint channels from a header."""
    if not 1 <= fps <= 240:
        raise ValueError("CSV FPS must be between 1 and 240")
    if quaternion_order not in {"xyzw", "wxyz"}:
        raise ValueError("CSV quaternion order must be xyzw or wxyz")
    layout = json.loads(SCENE.with_name("mjlab23-layout.json").read_text())
    joints = layout["joint_names"]
    root = ["root_x", "root_y", "root_z"] + [f"root_q{axis}" for axis in quaternion_order]
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            first = next(reader, [])
            if set(root + joints) == set(first) and len(first) == 30:
                rows = np.loadtxt(stream, delimiter=",", ndmin=2, max_rows=int(MAX_SECONDS * fps) + 1)
                if rows.shape[1] == 30:
                    rows = rows[:, [first.index(key) for key in root + joints]]
                format_name = "Named G1 23-DoF CSV"
            else:
                try:
                    first_row = [float(value) for value in first]
                except ValueError as exc:
                    raise ValueError("Unknown CSV header. Use root_x, root_y, root_z, root_qw/root_qx/root_qy/root_qz and 23 joint names.") from exc
                if len(first_row) != 30:
                    raise ValueError("Team CSV needs 30 columns: root XYZ, root quaternion, 23 joints")
                tail = np.loadtxt(stream, delimiter=",", ndmin=2, max_rows=int(MAX_SECONDS * fps))
                if not tail.size:
                    raise ValueError("CSV requires at least two frames")
                rows = np.vstack((first_row, tail))
                format_name = "Team G1 23-DoF CSV"
    except (UnicodeError, csv.Error) as exc:
        raise ValueError("Upload a UTF-8 comma-separated motion file") from exc
    if rows.shape[1] != 30:
        raise ValueError("Each CSV frame must have exactly 30 columns")
    quaternion = rows[:, [6, 3, 4, 5]] if quaternion_order == "xyzw" else rows[:, 3:7]
    return motion_poses(rows[:, 7:], rows[:, :3], quaternion, joints, names, fps), fps, format_name


def motion_poses(angles, position, quaternion, joints, names, fps) -> np.ndarray:
    """Validate pose channels and map joints to scene coordinates."""
    if angles.ndim != 2 or angles.shape[1] != 23:
        raise ValueError("joint_pos must have shape N × 23")
    frames = len(angles)
    if not 2 <= frames <= MAX_SECONDS * fps:
        raise ValueError(f"Motion must have at least two frames and last at most {MAX_SECONDS} seconds")
    if position.shape != (frames, 3) or quaternion.shape != (frames, 4):
        raise ValueError("Expected root_pos as N × 3 and root_quat as N × 4")
    for array in (angles, position, quaternion):
        if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
            raise ValueError("Motion arrays must contain finite real numbers")
    norms = np.linalg.norm(quaternion, axis=1)
    if not np.allclose(norms, 1, atol=0.01):
        raise ValueError("Root quaternions must be unit quaternions")
    return np.column_stack((position, quaternion / norms[:, None],
                            angles[:, [joints.index(name) for name in names]]))


def check_mjlab_layout(model, poses: np.ndarray, positions: np.ndarray, names: list[str]) -> None:
    """Check unnamed team exports against the bundled skeleton before rendering."""
    import mujoco

    if positions.dtype.kind not in "iuf" or not np.isfinite(positions).all():
        raise ValueError("MJLab body positions must contain finite real numbers")
    pairs = [(index, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name))
             for index, name in enumerate(names)]
    source, target = zip(*[(index, body) for index, body in pairs if body >= 0])
    data = mujoco.MjData(model)
    for frame in np.linspace(0, len(poses) - 1, min(12, len(poses)), dtype=int):
        data.qpos[:] = poses[frame]
        mujoco.mj_kinematics(model, data)
        error = np.linalg.norm(data.xpos[list(target)] - positions[frame, list(source)], axis=1)
        if np.any(error > 0.02):
            raise ValueError("MJLab motion does not match the team G1 joint and body ordering (FK check)")


def render(source: Path, output: Path, csv_fps: float = 50, csv_quaternion: str = "xyzw") -> None:
    import imageio_ffmpeg
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(SCENE))
    if model.njnt != 24 or model.nq != 30 or model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
        raise RuntimeError("Bundled scene has an incompatible G1 layout")
    ids = sorted(range(1, model.njnt), key=lambda i: int(model.jnt_qposadr[i]))
    if [int(model.jnt_qposadr[i]) for i in ids] != list(range(7, 30)):
        raise RuntimeError("Bundled scene has unexpected joint coordinates")
    poses, fps, format_name = read_motion(source, [model.joint(i).name for i in ids], model, csv_fps, csv_quaternion)
    print(f"Validated {format_name}: {len(poses)} frames at {fps:g} FPS.", file=sys.stderr, flush=True)
    # Keep shadows for judging foot contact without allocating an 8192² shadow map.
    model.vis.quality.shadowsize = 1024
    model.vis.quality.offsamples = 0
    model.vis.global_.offwidth = WIDTH
    model.vis.global_.offheight = HEIGHT
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 2.8, 135, -14
    stride = max(1, int(np.ceil(fps / 24)))
    sampled = poses[::stride]
    progress = output.with_name("progress.json")
    pending = progress.with_suffix(".tmp")
    writer = imageio_ffmpeg.write_frames(str(output), (WIDTH, HEIGHT), fps=fps / stride,
                                        codec="libx264", macro_block_size=1,
                                        output_params=["-preset", "veryfast", "-movflags", "+faststart"])
    with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        try:
            writer.send(None)
            for index, pose in enumerate(sampled, 1):
                data.qpos[:] = pose
                mujoco.mj_forward(model, data)
                camera.lookat[:] = (*pose[:2], max(0.5, pose[2]))
                renderer.update_scene(data, camera=camera)
                writer.send(renderer.render())
                if index == 1 or index % 5 == 0 or index == len(sampled):
                    pending.write_text(json.dumps({"frames_done": index, "frames_total": len(sampled)}))
                    pending.replace(progress)
        finally:
            writer.close()
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-xerror", "-i", str(output),
                    "-map", "0:v:0", "-frames:v", "1", "-f", "null", "-"], check=True)
    print(json.dumps({"source_frames": len(poses), "source_fps": fps, "seconds": len(poses) / fps,
                      "format": format_name}))


if __name__ == "__main__":
    try:
        csv_options = (float(sys.argv[3]), sys.argv[4]) if len(sys.argv) == 5 else ()
        render(Path(sys.argv[1]), Path(sys.argv[2]), *csv_options)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(2)

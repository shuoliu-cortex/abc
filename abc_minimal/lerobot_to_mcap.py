"""Convert a LeRobot v2.1 or v3.0 dataset into ABC-style MCAP episodes.

Each LeRobot episode becomes `<out_dir>/<task_dir>/episode_<uuid>/episode.mcap`
using the ABC release topics and protobuf schemas, so
`scripts/export_mcap.py <out_dir> ...` reads it like an ABC-130k split.

    /{left,right}-arm-state, -arm-action   RobotState    position[6] (+ torque[6] if the dataset has it)
    /{left,right}-ee-state, -ee-action     GripperState  position[1] (+ torque[1])
    /{top,left-wrist,right-wrist}-camera   foxglove.CompressedVideo, one H.265 access unit per message
    /<camera>-info                         foxglove.CameraCalibration (abc_process sidecar only)
    /instruction                           Instructions, the episode's task text
    /subtask-annotation                    Annotation, the label at each segment start ("" at a segment's
                                           end when a gap follows, so gap frames stay unlabeled)
    metadata "episode-metadata"            session_id, task_name, duration, camera sizes, source provenance
    metadata "subtask-segments"            the dataset's raw {start, end, label} segments, as JSON
    metadata "qc"                          the episode's QC record

State/action vectors must be 14-D in ABC order [L q6, L grip, R q6, R grip].
Row i is written at t0 + frame_index * tick; LeRobot keeps no wall clock, so t0
comes from meta/abc_episodes.jsonl (abc_process exports) or `--base-time-ns`.

Optional per-dataset sidecars, all keyed by the dataset's own episode_index:
    meta/abc_episodes.jsonl          abc_process: source episode id, operator, t0, calibration
    meta/subtask_segments.json       {"episodes": {"<i>": {"subtasks": [{start, end, label}]}}}, seconds
    _qc_metadata.json                {"qc": {"episodes": {"<i>": {status, note, reviewer, ...}}}}
    _episode_index_mapping.json      {"old_to_new": {...}, "source_repo", "source_revision", "partition"}
These files are also copied verbatim to `<out_dir>/_lerobot_source/`.
CLI entrypoint: scripts/lerobot_to_mcap.py.
"""

import io
import json
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Annotated

import numpy as np
import tyro

SIDES = ("left", "right")
# (topic, schema, slice into the 14-D vector, slice into that side's 7-D torque) per stream.
LOWDIM = {
    kind: [(f"/{s}-arm-{kind}", "RobotState", slice(7 * i, 7 * i + 6), slice(0, 6)) for i, s in enumerate(SIDES)]
    + [(f"/{s}-ee-{kind}", "GripperState", slice(7 * i + 6, 7 * i + 7), slice(6, 7)) for i, s in enumerate(SIDES)]
    for kind in ("state", "action")
}
# Last component of a LeRobot video key -> MCAP camera topic.
CAMERA_TOPICS = {
    "top": "/top-camera",
    "left_wrist": "/left-wrist-camera", "left": "/left-wrist-camera",
    "right_wrist": "/right-wrist-camera", "right": "/right-wrist-camera",
}
# Release camera naming: topic -> (metadata prefix, frame_id).
CAMERA_NAMES = {
    "/top-camera": ("top", "top_camera-images-rgb"),
    "/top-left-camera": ("top", "top_camera-images-left_rgb"),
    "/top-right-camera": ("top", "top_camera-images-right_rgb"),
    "/left-wrist-camera": ("left", "left_camera-images-rgb"),
    "/right-wrist-camera": ("right", "right_camera-images-rgb"),
}
ABC_EPISODES_FILE = "meta/abc_episodes.jsonl"
SUBTASKS_FILE = "meta/subtask_segments.json"
QC_FILE = "_qc_metadata.json"
MAPPING_FILE = "_episode_index_mapping.json"
SOURCE_COPY_DIR = "_lerobot_source"
# Release episodes are H.265 with a keyframe every 61 frames and no B-frames,
# so decode order == presentation order and each message is one frame.
X265_PARAMS = "keyint=61:min-keyint=61:scenecut=0:bframes=0:open-gop=0:repeat-headers=1:log-level=error"


@dataclass
class LeRobotToMcapConfig:
    """Convert a LeRobot v2.1 or v3.0 dataset into ABC-style MCAP episodes."""

    root: Annotated[Path, tyro.conf.Positional]
    out_dir: Annotated[Path, tyro.conf.Positional]
    workers: Annotated[int, tyro.conf.Positional] = 4
    state_key: str = "observation.state"
    action_key: str = "action"
    torque_keys: tuple[str, str] = ("observation.left_torques", "observation.right_torques")
    """Per-arm 7-D [q6, grip] measured torques, written to the state messages when present."""
    cameras: dict[str, str] | None = None
    """LeRobot video key -> MCAP camera topic (default: by the key's last name, e.g. `top`, `left_wrist`)."""
    episodes: list[int] | None = None
    """Only these episode indices (default: all)."""
    qc_status: list[str] | None = None
    """Only episodes whose QC status is one of these (default: all; episodes without QC fail any filter)."""
    crf: int = 23
    base_time_ns: int = 1_700_000_000_000_000_000
    """t0 for episodes without a recorded one."""
    overwrite: bool = False


def proto_classes():
    """Release protobuf schemas, rebuilt with the same file and message names."""
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory, timestamp_pb2

    F = descriptor_pb2.FieldDescriptorProto
    pool = descriptor_pool.DescriptorPool()
    ts_file = descriptor_pb2.FileDescriptorProto()
    timestamp_pb2.DESCRIPTOR.CopyToProto(ts_file)
    pool.Add(ts_file)

    def add_file(name, package, messages):
        fdp = descriptor_pb2.FileDescriptorProto(
            name=name, package=package, syntax="proto3", dependency=["google/protobuf/timestamp.proto"])
        for msg_name, fields in messages:
            mt = fdp.message_type.add(name=msg_name)
            mt.field.add(name="timestamp", number=1, type=F.TYPE_MESSAGE, label=F.LABEL_OPTIONAL,
                         type_name=".google.protobuf.Timestamp")
            for fname, number, ftype, label in fields:
                mt.field.add(name=fname, number=number, type=ftype, label=label)
        pool.Add(fdp)

    # (name, field number, type, label), in the release descriptors' declaration order.
    rep, opt = F.LABEL_REPEATED, F.LABEL_OPTIONAL
    joints = [(n, i, F.TYPE_DOUBLE, rep) for i, n in enumerate(("position", "velocity", "acceleration", "torque"), 2)]
    add_file("robot.proto", "", [("RobotState", joints + [("pose", 6, F.TYPE_DOUBLE, rep)]),
                                 ("GripperState", joints)])
    add_file("task.proto", "", [("Annotation", [("data", 2, F.TYPE_STRING, opt)]),
                                ("Instructions", [("data", 2, F.TYPE_STRING, opt)])])
    add_file("foxglove/CompressedVideo.proto", "foxglove", [("CompressedVideo", [
        ("frame_id", 2, F.TYPE_STRING, opt), ("data", 3, F.TYPE_BYTES, opt), ("format", 4, F.TYPE_STRING, opt)])])
    add_file("foxglove/CameraCalibration.proto", "foxglove", [("CameraCalibration", [
        ("frame_id", 9, F.TYPE_STRING, opt), ("width", 2, F.TYPE_FIXED32, opt), ("height", 3, F.TYPE_FIXED32, opt),
        ("distortion_model", 4, F.TYPE_STRING, opt), ("D", 5, F.TYPE_DOUBLE, rep), ("K", 6, F.TYPE_DOUBLE, rep),
        ("R", 7, F.TYPE_DOUBLE, rep), ("P", 8, F.TYPE_DOUBLE, rep)])])
    names = ("RobotState", "GripperState", "Annotation", "Instructions",
             "foxglove.CompressedVideo", "foxglove.CameraCalibration")
    return {n.split(".")[-1]: message_factory.GetMessageClass(pool.FindMessageTypeByName(n)) for n in names}


@dataclass
class Dataset:
    root: Path
    info: dict
    episodes: dict  # episode_index -> episodes-meta row
    abc: dict       # episode_index -> abc_process sidecar record
    subtasks: dict  # episode_index -> [{start, end, label}]
    qc: dict        # episode_index -> QC record
    mapping: dict   # _episode_index_mapping.json minus old_to_new
    new_to_old: dict

    @property
    def v3(self):
        return self.info["codebase_version"] == "v3.0"

    @property
    def name(self):
        return self.mapping.get("source_repo") or self.root.resolve().name

    def data_path(self, i):
        if self.v3:
            ep = self.episodes[i]
            return self.root / self.info["data_path"].format(
                chunk_index=ep["data/chunk_index"], file_index=ep["data/file_index"])
        return self.root / self.info["data_path"].format(
            episode_chunk=i // self.info["chunks_size"], episode_index=i)

    def video_segment(self, i, key):
        """(mp4 path, start time of episode i within it)."""
        ep = self.episodes[i]
        if self.v3:
            path = self.info["video_path"].format(
                video_key=key, chunk_index=ep[f"videos/{key}/chunk_index"], file_index=ep[f"videos/{key}/file_index"])
        else:
            path = self.info["video_path"].format(
                episode_chunk=i // self.info["chunks_size"], video_key=key, episode_index=i)
        return self.root / path, ep.get(f"videos/{key}/from_timestamp", 0.0)


def _read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def load_dataset(root):
    import pyarrow.parquet as pq

    info = json.loads((root / "meta/info.json").read_text())
    version = info.get("codebase_version")
    if version == "v3.0":
        episodes = {}
        for p in sorted((root / "meta/episodes").glob("chunk-*/file-*.parquet")):
            for row in pq.read_table(p).to_pylist():
                episodes[row["episode_index"]] = {k: v for k, v in row.items() if not k.startswith("stats/")}
    elif version == "v2.1":
        rows = (json.loads(line) for line in (root / "meta/episodes.jsonl").read_text().splitlines() if line.strip())
        episodes = {r["episode_index"]: r for r in rows}
    else:
        raise ValueError(f"{root}: unsupported LeRobot codebase_version {version!r} (want v2.1 or v3.0)")
    abc = {}
    if (root / ABC_EPISODES_FILE).exists():
        records = (json.loads(line) for line in (root / ABC_EPISODES_FILE).read_text().splitlines() if line.strip())
        abc = {r["episode_index"]: r for r in records if "episode_index" in r}
    subtasks = {int(k): v["subtasks"] for k, v in _read_json(root / SUBTASKS_FILE).get("episodes", {}).items()}
    qc = {int(k): v for k, v in _read_json(root / QC_FILE).get("qc", {}).get("episodes", {}).items()}
    mapping = _read_json(root / MAPPING_FILE)
    new_to_old = {int(new): int(old) for old, new in mapping.pop("old_to_new", {}).items()}
    return Dataset(root, info, episodes, abc, subtasks, qc, mapping, new_to_old)


def camera_map(ds, cameras):
    video_keys = [k for k, f in ds.info["features"].items() if f["dtype"] == "video"]
    if cameras is not None:
        missing = [k for k in cameras if k not in video_keys]
        if missing:
            raise ValueError(f"{missing} are not video features of {ds.root} (have {video_keys})")
        return cameras
    unknown = [k for k in video_keys if k.split(".")[-1] not in CAMERA_TOPICS]
    if unknown:
        raise ValueError(f"can't place video keys {unknown} on a camera topic; pass --cameras KEY TOPIC ...")
    return {k: CAMERA_TOPICS[k.split(".")[-1]] for k in video_keys}


def read_rows(ds, i, keys):
    import pyarrow.parquet as pq

    table = pq.read_table(ds.data_path(i), columns=["frame_index", *keys], filters=[("episode_index", "=", i)])
    order = np.argsort(table.column("frame_index").to_numpy())
    rows = {"frame_index": table.column("frame_index").to_numpy()[order]}
    for k in keys:
        rows[k] = np.asarray(table.column(k).to_pylist(), dtype=np.float64)[order]
    return rows


def encode_hevc(video_path, start_s, n_frames, fps, crf):
    """Re-encode n_frames starting at start_s to H.265; return one access unit per frame."""
    import av

    # Seek half a frame early: accurate seek keeps frames with pts >= ss, so this
    # includes the frame at start_s despite float rounding but not the one before.
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{max(0.0, start_s - 0.5 / fps):.6f}", "-i", str(video_path),
         "-frames:v", str(n_frames), "-an", "-c:v", "libx265", "-preset", "fast", "-crf", str(crf),
         "-pix_fmt", "yuv420p", "-x265-params", X265_PARAMS, "-f", "hevc", "pipe:1"],
        capture_output=True, check=True,
    ).stdout
    with av.open(io.BytesIO(out), format="hevc") as container:
        packets = [bytes(p) for p in container.demux(video=0) if p.size]
    if len(packets) != n_frames:
        raise RuntimeError(f"{video_path}: got {len(packets)} frames from {start_s:.3f}s, expected {n_frames}")
    return packets


def subtask_events(segments, fps, n_frames):
    """[(frame, label)] for segments given in seconds, with frames snapped to the 30 Hz grid.

    Each segment covers frames round(start*fps)..round(end*fps). Its label is
    emitted at its first frame; when the next segment starts later than the frame
    after its end (a gap), "" is emitted there so the gap reads as unlabeled.
    Overlapping segments hand over at the later one's start.
    """
    spans = sorted((round(s["start"] * fps), round(s["end"] * fps), s["label"]) for s in segments)
    events = []
    for k, (start, end, label) in enumerate(spans):
        events.append((start, label))
        next_start = spans[k + 1][0] if k + 1 < len(spans) else n_frames
        if end + 1 < next_start:
            events.append((end + 1, ""))
    return [(f, label) for f, label in events if 0 <= f < n_frames]


def export_episode(job):
    cfg, i = job
    from mcap_protobuf.writer import Writer

    ds = load_dataset(cfg.root)
    ep, side = ds.episodes[i], ds.abc.get(i, {})
    fps = ds.info["fps"]
    tick = round(1e9 / fps)
    task = ep["tasks"][0]
    original = ds.new_to_old.get(i, i)
    session_id = (side.get("episode_id", "").removeprefix("episode_")
                  or str(uuid.uuid5(uuid.NAMESPACE_URL, f"{ds.name}#{original}")))
    task_dir = side.get("task_name") or task.replace(" ", "_")
    out_path = cfg.out_dir / task_dir / f"episode_{session_id}" / "episode.mcap"
    if out_path.exists() and not cfg.overwrite:
        print(f"[SKIP] {out_path} exists"); return str(out_path)

    torque_keys = [k for k in cfg.torque_keys if k in ds.info["features"]]
    rows = read_rows(ds, i, [cfg.state_key, cfg.action_key, *torque_keys])
    n = len(rows["frame_index"])
    for key in (cfg.state_key, cfg.action_key):
        if rows[key].shape != (n, 14):
            raise ValueError(f"episode {i}: {key} has shape {rows[key].shape}, expected ({n}, 14)")
    torques = dict(zip(SIDES, (rows[k] for k in torque_keys))) if len(torque_keys) == 2 else {}
    t0 = int(side.get("t0_ns") or cfg.base_time_ns)
    times = t0 + rows["frame_index"].astype(np.int64) * tick

    P = proto_classes()
    msgs = []  # (log_time, topic, message)

    def stamped(cls, t, **kw):
        m = cls(**kw)
        m.timestamp.seconds, m.timestamp.nanos = divmod(int(t), 1_000_000_000)
        return m

    msgs.append((t0, "/instruction", stamped(P["Instructions"], t0, data=task)))
    for kind, key in (("state", cfg.state_key), ("action", cfg.action_key)):
        for topic, schema, sl, tsl in LOWDIM[kind]:
            tq = torques.get(topic.split("-")[0].lstrip("/")) if kind == "state" else None
            for r, t in enumerate(times):
                extra = {"torque": tq[r, tsl].tolist()} if tq is not None else {}
                msgs.append((int(t), topic, stamped(P[schema], t, position=rows[key][r, sl].tolist(), **extra)))

    segments = ds.subtasks.get(i, [])
    for f, label in subtask_events(segments, fps, n):
        t = t0 + f * tick
        msgs.append((t, "/subtask-annotation", stamped(P["Annotation"], t, data=label)))

    metadata = {"session_id": session_id, "task_name": task, "duration": str(n / fps),
                "source_dataset": ds.name, "source_format": f"lerobot-{ds.info['codebase_version']}",
                "lerobot_episode_index": str(i), "original_episode_index": str(original)}
    for k in ("source_revision", "partition"):
        if k in ds.mapping:
            metadata[k] = str(ds.mapping[k])
    if ds.info.get("robot_type"):
        metadata["robot_type"] = ds.info["robot_type"]
    operator_id = side.get("operator_id") or ds.info.get("operator_id")
    if operator_id:
        metadata["operator_id"] = str(operator_id)

    cameras = camera_map(ds, cfg.cameras)
    for key, topic in cameras.items():
        prefix, frame_id = CAMERA_NAMES[topic]
        height, width = ds.info["features"][key]["shape"][:2]
        metadata.update({f"{prefix}_camera_width": str(width), f"{prefix}_camera_height": str(height),
                         f"{prefix}_camera_polling_fps": str(fps)})
        video, start_s = ds.video_segment(i, key)
        packets = encode_hevc(video, start_s, n, fps, cfg.crf)
        for t, data in zip(times, packets):
            msgs.append((int(t), topic, stamped(P["CompressedVideo"], t, frame_id=frame_id, data=data, format="h265")))
        calib = side.get("camera_info", {}).get(key)
        if calib:
            K = calib["K"]
            msgs.append((t0, f"{topic}-info", stamped(
                P["CameraCalibration"], t0, frame_id=frame_id, width=calib["width"], height=calib["height"],
                distortion_model=calib["model"], D=calib["D"], K=K,
                P=[K[0], K[1], K[2], 0.0, K[3], K[4], K[5], 0.0, K[6], K[7], K[8], 0.0])))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".mcap.tmp")
    with open(tmp, "wb") as f:
        writer = Writer(f)
        writer._writer.add_metadata("episode-metadata", metadata)
        if segments:
            writer._writer.add_metadata("subtask-segments", {"segments": json.dumps(segments)})
        if i in ds.qc:
            writer._writer.add_metadata("qc", {k: v if isinstance(v, str) else json.dumps(v)
                                               for k, v in ds.qc[i].items()})
        for t, topic, m in sorted(msgs, key=lambda x: x[0]):
            writer.write_message(topic, m, log_time=t, publish_time=t)
        writer.finish()
    tmp.replace(out_path)
    notes = [f"{n} frames", f"cams={list(cameras.values())}"]
    if segments:
        notes.append(f"subtasks={len(segments)}")
    if i in ds.qc:
        notes.append(f"qc={ds.qc[i].get('status')}")
    print(f"[OK] episode {i} -> {out_path} ({', '.join(notes)})")
    return str(out_path)


def main(config: LeRobotToMcapConfig):
    ds = load_dataset(config.root)
    camera_map(ds, config.cameras)  # fail fast on unplaceable cameras
    indices = config.episodes if config.episodes is not None else sorted(ds.episodes)
    if config.qc_status is not None:
        indices = [i for i in indices if ds.qc.get(i, {}).get("status") in config.qc_status]
    print(f"{len(indices)} episodes ({ds.info['codebase_version']}, {ds.name})")
    copy_dir = config.out_dir / SOURCE_COPY_DIR
    for name in ("meta/info.json", "meta/tasks.jsonl", SUBTASKS_FILE, QC_FILE, MAPPING_FILE):
        if (config.root / name).exists():
            (copy_dir / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(config.root / name, copy_dir / name)
    with Pool(config.workers) as pool:
        done = pool.map(export_episode, [(config, i) for i in indices])
    print(f"exported {len(done)}/{len(indices)}")


if __name__ == "__main__":
    main(tyro.cli(LeRobotToMcapConfig))

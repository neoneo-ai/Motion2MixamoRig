"""GVHMR extractor: a video or still -> skeleton_motion.npz.

A still is repeated into a short hold clip first. GVHMR is a temporal model
and a one-frame "video" is too short to recover a stable pose. Torch and
``gvhmr`` are imported only when a check or an extract actually needs them.
"""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np

from .. import paths
from ..extract import foot_contact_from_raw, playback_fps
from .base import CheckResult, write_skeleton_npz
from .smpl_rotations import smpl24_global_rotations_from_world_params

# GVHMR is a temporal model: a one-frame "video" is too short and often
# unstable. Repeating the still for about a second gives it a static clip
# without inventing motion, and the preview / .glb then hold the pose.
HOLD_FRAMES = 32
HOLD_FPS = 30.0
# Phone photos are often 4000px+; YOLO / RTMPose do not need that, and a
# huge still makes the hold-video encode the slow part of an image run.
HOLD_MAX_SIDE = 1920
# Same floor as checks._PERSON_MIN_AREA: postage-stamp audience boxes are
# not useful motion subjects.
_MIN_PERSON_AREA = 0.015

SMPLX_HINT = (
    "register at https://smpl-x.is.tue.mpg.de/ , download SMPLX_NEUTRAL.npz, "
    "place it at assets/body_models/smplx/SMPLX_NEUTRAL.npz"
)


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _to_numpy(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def joints_world_from_smplx(params, device: str = "cpu") -> np.ndarray:
    """Convert GVHMR SMPL-X params to 24 SMPL joints without the gated SMPL .pkl.

    Official ``result.joints_world`` also loads SMPL faces from
    ``SMPL_NEUTRAL.pkl``. The joint math itself only needs SMPL-X plus the
    shipped ``smplx2smpl`` / ``J_regressor`` maps.
    """
    import torch
    from einops import einsum
    from gvhmr import PROJ_ROOT
    from gvhmr.utils.device import to_device
    from gvhmr.utils.smplx_utils import make_smplx

    if device == "mps":
        device = "cpu"
    torch_device = torch.device(device)
    smplx = make_smplx("supermotion").to(torch_device)
    smplx2smpl = torch.load(
        PROJ_ROOT / "gvhmr/utils/body_model/smplx2smpl_sparse.pt",
        weights_only=False,
    ).to(torch_device)
    j_regressor = torch.load(
        PROJ_ROOT / "gvhmr/utils/body_model/smpl_neutral_J_regressor.pt",
        weights_only=False,
    ).to(torch_device)
    with torch.no_grad():
        out = smplx(**to_device(dict(params), torch_device))
        verts = torch.stack([torch.matmul(smplx2smpl, v) for v in out.vertices])
        joints = einsum(j_regressor, verts, "j v, l v i -> l j i")
    return joints.cpu().numpy().astype(np.float32)


def _stabilize_pose_cache(pose_cache: Path) -> bool:
    """Stabilize GVHMR's 2D-pose cache in place. True if the file changed.

    Idempotent: a cache that was already stabilized comes back unchanged. The
    pre-stabilization data is kept next to it (*_raw) so estimator-vs-
    stabilizer questions stay answerable after the fact.
    """
    import shutil

    import torch

    from ..stabilize_kp2d import stabilize_coco17

    current = torch.load(pose_cache, weights_only=False)
    # Always stabilize the estimator's own output: a cache written by an older
    # rule must not be stabilized a second time on top of its earlier swaps.
    raw_backup = pose_cache.with_name(pose_cache.stem + "_raw" + pose_cache.suffix)
    source = torch.load(raw_backup, weights_only=False) if raw_backup.exists() else current
    fixed, swaps = stabilize_coco17(source)
    if np.allclose(fixed, _to_numpy(current).astype(np.float32)):
        return False
    if not raw_backup.exists():
        shutil.copy2(pose_cache, raw_backup)
    torch.save(torch.from_numpy(fixed), pose_cache)
    print(f"stabilized {pose_cache.name}: corrected {int(swaps.sum())}/{len(swaps)} left/right flips")
    return True


def _select_tracks(video_path: str, tracker, max_people: int, verbose: bool) -> list[dict]:
    import torch
    from gvhmr.utils.video_io_utils import get_video_lwh

    track_history = tracker.track(video_path)
    length, width, height = get_video_lwh(video_path)
    id_to_frame_ids, id_to_bbx_xyxys, id_sorted = type(tracker).sort_track_length(track_history, video_path)
    min_frames = max(15, min(60, int(length * 0.2)))
    out: list[dict] = []
    for track_id in id_sorted:
        frame_ids = id_to_frame_ids.get(track_id) or []
        bbx_xyxys = id_to_bbx_xyxys.get(track_id)
        if len(frame_ids) < min_frames or not bbx_xyxys is not None:
            continue
        boxes = np.asarray(bbx_xyxys, dtype=np.float64)
        if len(boxes) < 2:
            continue
        avg_area = float(
            np.mean((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) / (width * height))
        )
        if avg_area < _MIN_PERSON_AREA:
            continue
        out.append(
            {
                "track_id": int(track_id),
                "frames": int(len(frame_ids)),
                "avg_area": avg_area,
                "frame_ids": torch.tensor(frame_ids, dtype=torch.long),
                "bbx_xyxys": torch.tensor(bbx_xyxys, dtype=torch.float32),
            }
        )
        if max_people > 0 and len(out) >= max_people:
            break
    if verbose:
        print(f"tracked people  {len(out)}")
    return out


def _track_bbx_xyxy(track: dict, length: int):
    import torch
    from gvhmr.utils.net_utils import moving_average_smooth
    from gvhmr.utils.seq_utils import (
        frame_id_to_mask,
        get_frame_id_list_from_mask,
        linear_interpolate_frame_ids,
        rearrange_by_mask,
    )

    frame_ids = track["frame_ids"]
    bbx_xyxys = track["bbx_xyxys"]
    mask = frame_id_to_mask(frame_ids, length)
    bbx_xyxy = rearrange_by_mask(bbx_xyxys, mask)
    missing = get_frame_id_list_from_mask(~mask)
    bbx_xyxy = linear_interpolate_frame_ids(bbx_xyxy, missing)
    if not bool((bbx_xyxy.sum(1) != 0).all()):
        return None
    bbx_xyxy = moving_average_smooth(bbx_xyxy, window_size=5, dim=0)
    bbx_xyxy = moving_average_smooth(bbx_xyxy, window_size=5, dim=0)
    return bbx_xyxy


def _track_cache_matches(track_dir: Path, track_id: int) -> bool:
    meta = track_dir / "preprocess" / "track.json"
    if not meta.is_file():
        return False
    try:
        return int(json.loads(meta.read_text(encoding="utf-8")).get("track_id", -1)) == track_id
    except (OSError, ValueError, TypeError):
        return False


def _write_track_meta(track_dir: Path, track: dict) -> None:
    meta = track_dir / "preprocess" / "track.json"
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(
        json.dumps(
            {
                "track_id": int(track["track_id"]),
                "frames": int(track["frames"]),
                "avg_area": float(track["avg_area"]),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _clear_track_cache(track_dir: Path) -> None:
    for rel in (
        "preprocess/track.json",
        "preprocess/bbx.pt",
        "preprocess/vitpose.pt",
        "preprocess/vit_features.pt",
        "hmr4d_results.pt",
    ):
        (track_dir / rel).unlink(missing_ok=True)
    for raw in track_dir.glob("preprocess/vitpose_raw.pt"):
        raw.unlink(missing_ok=True)


def _extract_video_people(
    video: Path,
    output_dir: Path,
    *,
    work_dir: Path,
    max_people: int = 0,
    device: str = "cpu",
    verbose: bool = True,
    detect_hands: bool = False,
) -> list[dict]:
    paths.export_gvhmr_env()
    import gvhmr  # noqa: F401 — fail early with the same install hint as the normal path
    import hydra
    import torch
    from gvhmr.cli.demo import (
        _ctor_kwargs,
        build_demo_cfg,
        ensure_assets,
        ensure_deps,
        recover_motion,
        resolve_intrinsics,
    )
    from gvhmr.model.gvhmr.gvhmr_pl_demo import DemoPL
    from gvhmr.utils.device import predict_device
    from gvhmr.utils.geo.hmr_cam import get_bbx_xys_from_xyxy
    from gvhmr.utils.geo_transform import compute_cam_angvel
    from gvhmr.utils.preproc.base import make_backbone, make_detector, make_pose2d
    from gvhmr.utils.preproc.box_adapter import BoxAdapter
    from gvhmr.utils.video_io_utils import get_video_lwh

    video = Path(video).resolve()
    output_dir = Path(output_dir)
    work_dir = Path(work_dir)
    cfg = build_demo_cfg(
        video,
        output_root=str(work_dir),
        static_cam=True,
        use_dpvo=False,
        f_mm=None,
        verbose=verbose,
        render_scale=0.5,
        config_overrides=["pose2d=rtmpose"],
    )
    ensure_deps(cfg)
    ensure_assets(cfg.camera.name, want_render=False)

    staged_video = str(cfg.video_path)
    length, width, height = get_video_lwh(cfg.video_path)
    tracker = make_detector(cfg.detector.name, **_ctor_kwargs(cfg.detector))
    tracks = _select_tracks(staged_video, tracker, max_people, verbose)
    if not tracks:
        raise ValueError("no person was detected — use a clip with at least one clearly visible full-body person")
    del tracker

    vitpose_extractor = make_pose2d(cfg.pose2d.name, **_ctor_kwargs(cfg.pose2d))
    backbone_extractor = make_backbone(cfg.backbone.name, **_ctor_kwargs(cfg.backbone))
    model: DemoPL = hydra.utils.instantiate(cfg.model, _recursive_=False)
    model.load_pretrained_model(cfg.ckpt_path)
    model = model.eval().to(predict_device())

    r_w2c = torch.eye(3).repeat(length, 1, 1)
    k_fullimg = resolve_intrinsics(cfg, length, width, height)
    cam_angvel = compute_cam_angvel(r_w2c)
    staged = Path(cfg.video_path)
    people_dir = Path(cfg.output_dir)
    results: list[dict] = []
    track_boxes: list[np.ndarray] = []

    for idx, track in enumerate(tracks, start=1):
        track_dir = people_dir / f"p{idx}"
        track_dir.mkdir(parents=True, exist_ok=True)
        if not _track_cache_matches(track_dir, int(track["track_id"])):
            _clear_track_cache(track_dir)
        _write_track_meta(track_dir, track)
        staged_copy = track_dir / "0_input_video.mp4"
        if staged.is_file() and (
            not staged_copy.is_file() or staged_copy.stat().st_size != staged.stat().st_size
        ):
            shutil.copy2(staged, staged_copy)

        bbx_xyxy = _track_bbx_xyxy(track, length)
        if bbx_xyxy is None:
            raise ValueError(f"track {track['track_id']} has no usable bounding boxes")
        bbx_xys = get_bbx_xys_from_xyxy(bbx_xyxy.float(), base_enlarge=1.2).float()
        adapter = BoxAdapter.from_config(cfg.get("box_adapt", None))
        if not adapter.is_identity:
            bbx_xys = adapter.apply(bbx_xys).float()

        prep = track_dir / "preprocess"
        bbx_path = prep / "bbx.pt"
        if bbx_path.is_file():
            cached = torch.load(bbx_path, weights_only=False)
            bbx_xyxy = cached["bbx_xyxy"].float()
            bbx_xys = cached["bbx_xys"].float()
        else:
            torch.save({"bbx_xyxy": bbx_xyxy, "bbx_xys": bbx_xys}, bbx_path)
        track_boxes.append(np.asarray(bbx_xyxy, dtype=np.float64))

        pose_path = prep / "vitpose.pt"
        if not pose_path.is_file():
            torch.save(vitpose_extractor.extract(staged_video, bbx_xys), pose_path)
        _stabilize_pose_cache(pose_path)
        kp2d = torch.load(pose_path, weights_only=False)

        feat_path = prep / "vit_features.pt"
        if not feat_path.is_file():
            torch.save(backbone_extractor.extract_video_features(staged_video, bbx_xys), feat_path)
        f_imgseq = torch.load(feat_path, weights_only=False)

        hmr_path = track_dir / "hmr4d_results.pt"
        if hmr_path.is_file():
            pred = torch.load(hmr_path, weights_only=False)
        else:
            data = {
                "length": torch.tensor(length),
                "bbx_xys": bbx_xys.float(),
                "kp2d": kp2d,
                "K_fullimg": k_fullimg,
                "cam_angvel": cam_angvel,
                "f_imgseq": f_imgseq,
            }
            pred = recover_motion(
                model,
                data,
                static_cam=True,
                flip_test_data=None,
                world_from_incam=True,
                cam_name="static",
                slam_path=None,
            )
            torch.save(pred, hmr_path)

        world = pred["smpl_params_global"]
        joints_3d = joints_world_from_smplx(world, device=device)
        root_translation = _to_numpy(world["transl"]).astype(np.float32)
        root_orientation = _to_numpy(world["global_orient"]).astype(np.float32)
        joint_rotations = smpl24_global_rotations_from_world_params(world)
        fps = playback_fps(video, len(joints_3d), fallback=HOLD_FPS)
        timestamps = np.arange(len(joints_3d), dtype=np.float64) / float(fps)
        contact = foot_contact_from_raw(pred)
        if contact is not None and len(contact) != len(joints_3d):
            contact = None
        written = write_skeleton_npz(
            output_dir / f"skeleton_motion_p{idx}.npz",
            extractor=GvhmrExtractor.name,
            joints_3d=joints_3d,
            fps=fps,
            timestamps=timestamps,
            root_translation=root_translation,
            root_orientation=root_orientation,
            joint_rotations=joint_rotations,
            camera=np.array("static"),
            video=np.array(str(video)),
            foot_contact=contact,
        )
        hands = None
        if detect_hands:
            from .hamer import HAND_MODEL_NAME, detect_and_append

            if verbose:
                print(f"detecting hands  person {idx}")
            detect_and_append(
                track_dir,
                written,
                len(joints_3d),
                device=device,
                verbose=verbose,
                single_frame=False,
            )
            hands = HAND_MODEL_NAME
        results.append(
            {
                "index": idx,
                "track_id": int(track["track_id"]),
                "skeleton": written,
                "cache": track_dir,
                "frames": int(len(joints_3d)),
                "fps": float(fps),
                "avg_area": float(track["avg_area"]),
                "hands": hands,
            }
        )
        if verbose:
            print(f"saved skeleton   {written.name}  person {idx}")
    _append_multi_source_positions(track_boxes, results, width, height)
    return results


def _append_multi_source_positions(
    track_boxes: list[np.ndarray],
    results: list[dict],
    frame_width: int,
    frame_height: int,
    target_height_m: float = 1.65,
) -> None:
    """Store a source-layout position for each tracked person.

    The per-person reconstruction is centered inside its own crop, so
    `root_translation` starts at 0 and the group's screen spacing is lost.
    Use each YOLO box center/height to estimate a group-relative x/z position;
    the bake/runtime sidecar uses this to keep dancers spaced like the video.
    """
    if len(track_boxes) != len(results) or len(track_boxes) < 2:
        return
    frames = min(int(b.shape[0]) for b in track_boxes)
    if frames <= 0:
        return
    centers = np.stack([np.asarray(b[:frames, 0] + b[:frames, 2], dtype=np.float64) / 2.0 for b in track_boxes], axis=1)
    widths = np.clip(np.stack([np.asarray(b[:frames, 2] - b[:frames, 0], dtype=np.float64) for b in track_boxes], axis=1), 1.0, None)
    heights = np.clip(
        np.stack([np.asarray(b[:frames, 3] - b[:frames, 1], dtype=np.float64) for b in track_boxes], axis=1),
        1.0,
        None,
    )
    focal_px = float(frame_height) / (2.0 * math.tan(math.radians(43.0) / 2.0))
    distances = focal_px * target_height_m / heights
    pos = np.zeros((frames, len(track_boxes), 3), dtype=np.float64)
    pos[:, :, 0] = (centers - centers.mean(axis=1, keepdims=True)) * 0.55 / widths
    pos[:, :, 2] = distances.mean(axis=1, keepdims=True) - distances
    pos -= pos.mean(axis=1, keepdims=True)
    medians = pos.mean(axis=0)

    for res, median, track in zip(results, medians, pos):
        res["source_position"] = [float(v) for v in median]
        res["source_position_track"] = [
            {"x": round(float(p[0]), 4), "z": round(float(p[2]), 4)}
            for p in track
        ]
        path = Path(res["skeleton"])
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=True) as data:
            payload = {key: data[key] for key in data.files}
        payload["source_position"] = np.asarray(median, dtype=np.float32)
        payload["source_position_track"] = np.asarray(track, dtype=np.float32)
        np.savez_compressed(path, **payload)


def still_to_hold_video(
    image: Path,
    out_mp4: Path,
    *,
    n_frames: int = HOLD_FRAMES,
    fps: float = HOLD_FPS,
) -> Path:
    """Repeat a still as a short silent mp4 so GVHMR can treat it as a clip."""
    import shutil
    import subprocess

    import cv2

    image = Path(image)
    frame = cv2.imread(str(image), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"cannot decode image: {image}")

    h, w = frame.shape[:2]
    longest = max(h, w)
    if longest > HOLD_MAX_SIDE:
        scale = HOLD_MAX_SIDE / longest
        w = int(round(w * scale))
        h = int(round(h * scale))
        frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        h, w = frame.shape[:2]
    w -= w % 2
    h -= h % 2
    if w < 2 or h < 2:
        raise ValueError(f"image is too small: {image}")
    frame = frame[:h, :w]

    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None:
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{w}x{h}", "-r", f"{fps:g}",
            "-i", "-",
            "-frames:v", str(n_frames),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-preset", "veryfast", "-movflags", "+faststart",
            str(out_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        for _ in range(n_frames):
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed writing {out_mp4}")
        return out_mp4

    writer = cv2.VideoWriter(
        str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open VideoWriter for {out_mp4}")
    for _ in range(n_frames):
        writer.write(frame)
    writer.release()
    return out_mp4


@contextmanager
def temp_hold_video(image: Path) -> Iterator[Path]:
    """Write the hold clip under the system temp dir; delete it afterwards.

    GVHMR needs a real video file, but that file is not a run artifact and
    must not land in cache/.
    """
    import shutil
    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="m2mr-hold-"))
    try:
        yield still_to_hold_video(image, tmp / f"{Path(image).stem}.mp4")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _strip_cache_videos(root: Path) -> None:
    """Drop staged / overlay mp4s from a still-image extract.

    GVHMR always stages ``0_input_video.mp4`` (and may write overlay clips
    under preprocess/). Those are only useful for a video run.
    """
    if not root.is_dir():
        return
    for path in root.rglob("*"):
        if path.suffix.lower() in paths.VIDEO_SUFFIXES and (path.is_file() or path.is_symlink()):
            path.unlink(missing_ok=True)


def _smplx_checks() -> list[CheckResult]:
    """SMPL-X lines in the shape doctor and preflight already print."""
    from .. import checks

    label = f"SMPL-X body model  {paths.SMPLX_NEUTRAL.relative_to(paths.PROJECT_ROOT)}"
    if not paths.SMPLX_NEUTRAL.exists():
        return [
            CheckResult(label, False, SMPLX_HINT, section="asset", audience="doctor"),
            CheckResult(label, False, SMPLX_HINT, section="asset", audience="preflight"),
        ]
    problem = checks.check_smplx(paths.SMPLX_NEUTRAL)
    if problem is None:
        return [
            CheckResult(label, True, section="asset", audience="doctor"),
            CheckResult(label, True, section="asset", audience="preflight"),
            CheckResult(
                "SMPL-X loads       SMPLX_NEUTRAL.npz",
                True,
                section="asset",
                audience="preflight",
            ),
        ]
    hint = f"{paths.SMPLX_NEUTRAL.name} {problem}"
    return [
        CheckResult(label, False, hint, section="asset", audience="doctor", invalid=True),
        CheckResult(label, True, section="asset", audience="preflight"),
        CheckResult(
            "SMPL-X loads       SMPLX_NEUTRAL.npz",
            False,
            hint,
            section="asset",
            audience="preflight",
            invalid=True,
        ),
    ]


class GvhmrExtractor:
    """Recover a world-grounded skeleton with GVHMR."""

    name = "gvhmr"
    hand_model = "hamer"
    weights_note = "downloaded automatically into weights/ on the first `m2mr run` (~5 GB)"
    hand_weights_note = (
        "HaMeR hand weights (~2.7 GB) download into weights/hamer/ on the first "
        "`m2mr run --detect-hands`"
    )

    def check(self, detect_hands: bool = False) -> list[CheckResult]:
        from .hamer import hand_requirements

        results = _smplx_checks()
        for module in ("torch", "gvhmr"):
            results.append(
                CheckResult(
                    f"python module      {module}",
                    _module_available(module),
                    "pip install -e .",
                    section="module",
                    audience="doctor",
                )
            )
        if detect_hands:
            results.extend(hand_requirements())
        return results

    def extract(
        self,
        source: Path,
        output_npz: Path,
        *,
        work_dir: Path,
        device: str = "cpu",
        verbose: bool = True,
        detect_hands: bool = False,
    ) -> Path:
        source = Path(source)
        if paths.is_image(source):
            with temp_hold_video(source) as hold:
                return _extract_video(
                    hold,
                    output_npz,
                    work_dir=work_dir,
                    device=device,
                    verbose=verbose,
                    source_image=source,
                    detect_hands=detect_hands,
                )
        return _extract_video(
            source,
            output_npz,
            work_dir=work_dir,
            device=device,
            verbose=verbose,
            detect_hands=detect_hands,
        )

    def extract_people(
        self,
        source: Path,
        output_dir: Path,
        *,
        work_dir: Path,
        max_people: int = 0,
        device: str = "cpu",
        verbose: bool = True,
        detect_hands: bool = False,
    ) -> list[dict]:
        source = Path(source)
        if paths.is_image(source):
            raise ValueError("multi-person extraction needs a video")
        return _extract_video_people(
            source,
            output_dir,
            work_dir=work_dir,
            max_people=max_people,
            device=device,
            verbose=verbose,
            detect_hands=detect_hands,
        )


def _extract_video(
    video: Path,
    output_npz: Path,
    *,
    work_dir: Path,
    device: str = "cpu",
    static_camera: bool = True,
    verbose: bool = True,
    source_image: Path | None = None,
    detect_hands: bool = False,
) -> Path:
    """Run GVHMR on `video` and save skeleton_motion.npz to `output_npz`.

    `work_dir` holds GVHMR's per-video intermediates (2D pose cache, 3D lift).
    Re-running with the same work_dir reuses the expensive passes.
    `source_image` is recorded when the clip was built from a still.
    """
    paths.export_gvhmr_env()
    import gvhmr

    video = Path(video).resolve()
    if not video.exists():
        raise FileNotFoundError(video)

    output_dir = Path(work_dir) / video.stem

    def recover():
        return gvhmr.recover(
            str(video),
            static_camera=static_camera,
            device=device,
            pose2d="rtmpose",
            output_dir=str(output_dir),
            output_root=str(work_dir),
            progress=verbose,
        )

    result = recover()

    # RTMPose labels left/right per frame and mislabels isolated frames, which
    # spins the recovered 3D heading for those frames. Stabilize the 2D cache
    # (segment majority, see stabilize_kp2d.py) and redo the 3D lift once if
    # anything was corrected.
    pose_cache = output_dir / "preprocess" / "vitpose.pt"
    if pose_cache.exists() and _stabilize_pose_cache(pose_cache):
        motion_cache = output_dir / "hmr4d_results.pt"
        motion_cache.unlink(missing_ok=True)
        result = recover()

    world = result.smpl_params_world
    joints_3d = joints_world_from_smplx(world, device=device)
    root_translation = _to_numpy(world["transl"]).astype(np.float32)
    root_orientation = _to_numpy(world["global_orient"]).astype(np.float32)
    joint_rotations = smpl24_global_rotations_from_world_params(world)
    reported = float(getattr(result, "fps", 0) or 0)
    fps = playback_fps(video, len(joints_3d), fallback=reported or HOLD_FPS)
    if verbose and reported > 0 and abs(fps - reported) > 1.5:
        print(
            f"source is {fps:.3g} fps ({len(joints_3d)} frames); "
            f"GVHMR reported {reported:g} fps — using the source rate so playback matches the video"
        )
    timestamps = np.arange(len(joints_3d), dtype=np.float64) / float(fps)
    image = None if source_image is None else np.array(str(source_image))
    contact = foot_contact_from_raw(getattr(result, "raw", None))
    if contact is not None and len(contact) != len(joints_3d):
        contact = None
    written = write_skeleton_npz(
        output_npz,
        extractor=GvhmrExtractor.name,
        joints_3d=joints_3d,
        fps=fps,
        timestamps=timestamps,
        root_translation=root_translation,
        root_orientation=root_orientation,
        joint_rotations=joint_rotations,
        camera=np.array(result.camera),
        video=np.array(str(video)),
        image=image,
        foot_contact=contact,
    )
    if verbose:
        print(f"saved {written}")
    if detect_hands:
        from .hamer import detect_and_append

        if verbose:
            print("detecting hands")
        detect_and_append(
            output_dir,
            written,
            len(joints_3d),
            device=device,
            verbose=verbose,
            single_frame=source_image is not None,
        )
    if source_image is not None:
        _strip_cache_videos(output_dir)
    return written

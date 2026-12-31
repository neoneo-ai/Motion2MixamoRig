"""HaMeR finger pass for a body extractor that already chose the person and the frames.

The body cache supplies COCO-17 wrists (GVHMR's ``vitpose.pt``) and the staged
video those coordinates were measured on (``0_input_video.mp4``). This module
crops each wrist and appends MANO finger rotations to ``skeleton_motion.npz``.
It does not run its own person detector.
"""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import numpy as np

from .. import paths
from .base import CheckResult

# MANO's 15 articulated joints, parent-relative, in MANO kintree order.
HAND_JOINT_NAMES = (
    "index1", "index2", "index3",
    "middle1", "middle2", "middle3",
    "pinky1", "pinky2", "pinky3",
    "ring1", "ring2", "ring3",
    "thumb1", "thumb2", "thumb3",
)
HAND_POSE_CONVENTION = (
    "MANO parent-relative rotation matrices relative to the flat MANO template "
    "(no hand_mean added); index 0 = left hand (mirrored back from HaMeR's "
    "right-hand prediction), index 1 = right hand. "
    "[local patch 2026-12-30] hand_pose holds the 15 FINGER joints only; the "
    "wrist's global orientation lives in hand_orient (F, 2, 3, 3, camera "
    "frame, MANO template axes, left mirrored the same way). hand_cam_to_world "
    "(3, 3) maps camera axes into the extractor's human world frame. "
    "[local patch 2026-12-31] for videos hand_orient is time-stabilized "
    "(robust local-medoid outlier rejection + smoothing + forearm flex clamp); "
    "the raw per-frame HaMeR values are kept in hand_orient_raw."
)
HAND_MODEL_NAME = "hamer"

# Released hamer.ckpt configuration.
IMAGE_SIZE = 256
BBOX_SHAPE = (192, 256)
IMAGE_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGE_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
FOCAL_LENGTH = 5000.0
RESCALE_FACTOR = 2.0
BATCH = 8

# COCO-17. GVHMR's vitpose cache is (frames, 17, 3) in the staged video's pixels.
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_ELBOW, LEFT_WRIST = 7, 9
RIGHT_ELBOW, RIGHT_WRIST = 8, 10
WRIST_CONF = 0.3
SHOULDER_CONF = 0.5
STAGED_VIDEO_NAME = "0_input_video.mp4"

# [local patch 2026-12-31] hand crop scale. The crop side used to follow the
# 2-D elbow->wrist length, which collapses when the forearm points at the
# camera (foreshortening, e.g. palms held out toward the viewer) and makes a
# crop smaller than the hand itself; HaMeR then predicts garbage wrist orient.
# Hand size is a body proportion: derive it from shoulder width (or body
# height when the shoulders are not visible) and keep it within sane bounds.
HAND_SIDE_SHOULDER = 0.60
HAND_SIDE_BODY_FALLBACK = 0.10
HAND_SIDE_BODY_FLOOR = 0.07
HAND_SIDE_BODY_CAP = 0.35
HAND_SIDE_MIN_PX = 24.0
WRIST_BBOX_MARGIN_X = 0.20
WRIST_BBOX_MARGIN_Y = 0.10

# [local patch 2026-12-31] temporal wrist-orientation stabiliser. HaMeR is a
# single-image model: its global_orient flips 60-180 deg frame to frame on
# small/motion-blurred hands even with a good crop. The raw orientation is
# therefore only a noisy vote; snap it to the local orientation cluster
# (robust medoid), interpolate the outliers, low-pass, and keep the wrist
# flexion relative to the forearm anatomically bounded.
ORIENT_WINDOW_S = 0.17
ORIENT_CLIP_DEG = 90.0
ORIENT_OUTLIER_DEG = 45.0
ORIENT_SMOOTH_S = 0.10
ORIENT_RECLAMP_SMOOTH_S = 0.06
ORIENT_PRE_REJECT_FLEX_DEG = 88.0
ORIENT_MAX_FLEX_DEG = 80.0
ORIENT_MIN_FRAMES = 3

HAMER_URL = "https://www.cs.utexas.edu/~pavlakos/hamer/data/hamer_demo_data.tar.gz"
HAMER_MEMBERS = {
    "_DATA/hamer_ckpts/checkpoints/hamer.ckpt": "hamer.ckpt",
    "_DATA/data/mano_mean_params.npz": "mano_mean_params.npz",
}
MANO_HINT = (
    "register at https://mano.is.tue.mpg.de/ , download 'Models & Code' (mano_v1_2.zip), "
    "place models/MANO_RIGHT.pkl at assets/body_models/mano/MANO_RIGHT.pkl"
)
HAND_WEIGHTS_NOTE = (
    "HaMeR hand weights (~2.7 GB) download into weights/hamer/ on the first "
    "`m2mr run --detect-hands`"
)
_MIRROR = np.diag([-1.0, 1.0, 1.0]).astype(np.float32)


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def mano_present() -> bool:
    return paths.MANO_RIGHT_NPZ.exists() or paths.MANO_RIGHT_PKL.exists()


def hand_requirements() -> list[CheckResult]:
    """MANO and the Python modules the finger pass imports."""
    label = f"MANO hand model    {paths.MANO_DIR.relative_to(paths.PROJECT_ROOT)}/MANO_RIGHT.pkl"
    results = [
        CheckResult(
            label,
            mano_present(),
            MANO_HINT,
            section="hand",
            audience="both",
        )
    ]
    for module in ("smplx", "timm", "skimage"):
        results.append(
            CheckResult(
                f"python module      {module}",
                _module_available(module),
                "pip install -e .",
                section="hand",
                audience="both",
            )
        )
    return results


def skeleton_from_still(path: Path) -> bool:
    """True when the skeleton file was recovered from a photo, not a video."""
    with np.load(path, allow_pickle=True) as data:
        if "image" not in data.files:
            return False
        value = np.asarray(data["image"]).reshape(-1)
        if value.size == 0:
            return False
        text = str(value[0])
        return bool(text) and text.lower() != "none"


def skeleton_has_hands(path: Path) -> bool:
    with np.load(path, allow_pickle=True) as data:
        return "hand_pose" in data.files and "hand_valid" in data.files


def read_hands_name(path: Path) -> str | None:
    """``hands`` on new files; ``hands_extractor`` on files written by the earlier hand pass."""
    with np.load(path, allow_pickle=True) as data:
        for key in ("hands", "hands_extractor"):
            if key not in data.files:
                continue
            text = str(np.asarray(data[key]).reshape(-1)[0]) if np.asarray(data[key]).size else ""
            if text and text.lower() != "none":
                return text
        return None


def find_body_cache(run_dir: Path) -> Path | None:
    """The GVHMR output folder that holds the staged video and vitpose cache."""
    cache = Path(run_dir) / "cache"
    if not cache.is_dir():
        return None
    found = []
    for pose in cache.glob(f"*/preprocess/vitpose.pt"):
        folder = pose.parent.parent
        if (folder / STAGED_VIDEO_NAME).is_file() and (folder / "preprocess" / "bbx.pt").is_file():
            found.append(folder)
    if len(found) == 1:
        return found[0]
    return None


def convert_mano_pkl(pkl: Path, npz: Path) -> Path:
    """MANO_RIGHT.pkl (chumpy pickle) -> MANO_RIGHT.npz that smplx can load."""
    import inspect
    import pickle

    if not hasattr(inspect, "getargspec"):
        inspect.getargspec = inspect.getfullargspec  # type: ignore[attr-defined]
    for name, typ in (
        ("bool", bool), ("int", int), ("float", float), ("complex", complex),
        ("object", object), ("unicode", str), ("str", str),
    ):
        if not hasattr(np, name):
            setattr(np, name, typ)
    with open(pkl, "rb") as fh:
        data = pickle.load(fh, encoding="latin1")
    out: dict[str, np.ndarray] = {}
    for key, value in data.items():
        if hasattr(value, "r"):
            value = np.asarray(value.r)
        elif hasattr(value, "toarray"):
            value = value.toarray()
        if isinstance(value, (int, float, str, list, tuple, np.ndarray)):
            out[key] = np.asarray(value)
    npz = Path(npz)
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npz, **out)
    return npz


def ensure_mano_npz() -> Path:
    if paths.MANO_RIGHT_NPZ.exists():
        return paths.MANO_RIGHT_NPZ
    if paths.MANO_RIGHT_PKL.exists():
        print(f"converting {paths.MANO_RIGHT_PKL.name} -> {paths.MANO_RIGHT_NPZ.name} (one time)")
        return convert_mano_pkl(paths.MANO_RIGHT_PKL, paths.MANO_RIGHT_NPZ)
    raise FileNotFoundError(f"MANO model missing: {MANO_HINT}")


def ensure_hamer_weights(verbose: bool = True) -> None:
    """Stream the official bundle and keep only the checkpoint and mean params."""
    if paths.HAMER_CKPT.exists() and paths.HAMER_MEAN_PARAMS.exists():
        return
    import tarfile
    import urllib.request

    paths.HAMER_WEIGHTS.mkdir(parents=True, exist_ok=True)
    if verbose:
        print(f"downloading HaMeR weights (bundle ~6 GB, keeping ~2.7 GB) -> {paths.HAMER_WEIGHTS}")
    wanted = dict(HAMER_MEMBERS)
    with urllib.request.urlopen(HAMER_URL) as resp:
        with tarfile.open(fileobj=resp, mode="r|gz") as tar:
            for member in tar:
                target = wanted.pop(member.name, None)
                if target is None:
                    continue
                src = tar.extractfile(member)
                assert src is not None
                tmp = paths.HAMER_WEIGHTS / (target + ".part")
                with open(tmp, "wb") as dst:
                    while chunk := src.read(1 << 24):
                        dst.write(chunk)
                tmp.replace(paths.HAMER_WEIGHTS / target)
                if verbose:
                    print(f"  saved {target}")
                if not wanted:
                    break
    if wanted:
        raise RuntimeError(f"HaMeR bundle did not contain {sorted(wanted)}")


def _as_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def hand_box_side(frame_kp: np.ndarray, body_xyxy: np.ndarray) -> float:
    """Crop side (pre-expansion) in pixels for one hand of the tracked person.

    [local patch 2026-12-31] Uses a body proportion instead of the 2-D
    elbow->wrist length: the latter collapses to ~20 px when the forearm points
    at the camera and explodes when an elbow keypoint jumps, both of which
    truncate the hand in the HaMeR crop.
    """
    box = np.asarray(body_xyxy, dtype=np.float64).reshape(-1)
    width = max(float(box[2] - box[0]), 1.0)
    height = max(float(box[3] - box[1]), 1.0)
    side = HAND_SIDE_BODY_FALLBACK * height
    shoulders_ok = all(
        np.asarray(frame_kp[i], dtype=np.float64).shape[0] >= 3
        and float(frame_kp[i, 2]) >= SHOULDER_CONF
        for i in (LEFT_SHOULDER, RIGHT_SHOULDER)
    )
    if shoulders_ok:
        span = float(np.linalg.norm(
            np.asarray(frame_kp[LEFT_SHOULDER, :2], dtype=np.float64)
            - np.asarray(frame_kp[RIGHT_SHOULDER, :2], dtype=np.float64)
        ))
        if span > 1.0:
            side = HAND_SIDE_SHOULDER * span
    # close-up / partial-body frames can have a small body box; the shoulder
    # estimate (when present) wins there, the floor only guards oblique views
    side = min(max(side, HAND_SIDE_BODY_FLOOR * height), HAND_SIDE_BODY_CAP * height)
    return max(side, HAND_SIDE_MIN_PX)


def _wrist_inside_body(wrist: np.ndarray, body_xyxy: np.ndarray) -> bool:
    """Reject wrist keypoints that jumped onto a neighbour / background."""
    box = np.asarray(body_xyxy, dtype=np.float64).reshape(-1)
    width = max(float(box[2] - box[0]), 1.0)
    height = max(float(box[3] - box[1]), 1.0)
    x, y = float(wrist[0]), float(wrist[1])
    return (
        box[0] - WRIST_BBOX_MARGIN_X * width <= x <= box[2] + WRIST_BBOX_MARGIN_X * width
        and box[1] - WRIST_BBOX_MARGIN_Y * height <= y <= box[3] + WRIST_BBOX_MARGIN_Y * height
    )


def wrist_box(frame_kp: np.ndarray, body_xyxy: np.ndarray, *, left: bool) -> np.ndarray | None:
    """A square crop around one COCO wrist, in the staged video's pixels.

    Side length comes from `hand_box_side` (body scale, not arm foreshortening).
    Wrists outside the tracked person's box are rejected so a mislabelled
    keypoint on a neighbour's hand does not produce a wrong-person crop.
    """
    wrist_i = LEFT_WRIST if left else RIGHT_WRIST
    wrist = np.asarray(frame_kp[wrist_i], dtype=np.float64)
    if wrist.shape[0] < 3 or float(wrist[2]) < WRIST_CONF:
        return None
    if not _wrist_inside_body(wrist, body_xyxy):
        return None
    side = hand_box_side(frame_kp, body_xyxy)
    half = side / 2.0
    center = wrist[:2]
    return np.array(
        [center[0] - half, center[1] - half, center[0] + half, center[1] + half],
        dtype=np.float32,
    )


def hand_frame(wrist: np.ndarray, middle1: np.ndarray, index1: np.ndarray, pinky1: np.ndarray) -> np.ndarray:
    """Columns: along the fingers, pinky->index, and their cross product."""
    e1 = np.asarray(middle1, dtype=np.float64) - np.asarray(wrist, dtype=np.float64)
    e1 /= max(float(np.linalg.norm(e1)), 1e-12)
    lateral = np.asarray(index1, dtype=np.float64) - np.asarray(pinky1, dtype=np.float64)
    e2 = lateral - e1 * float(lateral @ e1)
    e2 /= max(float(np.linalg.norm(e2)), 1e-12)
    return np.stack([e1, e2, np.cross(e1, e2)], axis=1)


def mano_frame(template_joints: np.ndarray, side: str) -> np.ndarray:
    """Hand axes in MANO template coordinates (left hands mirrored like HaMeR's pass)."""
    j = np.asarray(template_joints, dtype=np.float64)
    if side == "Left":
        j = j * np.array([-1.0, 1.0, 1.0])  # the hand pass mirrors left hands the same way
    return hand_frame(j[0], j[4], j[1], j[7])


def _axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def _rotation_angle(R: np.ndarray) -> np.ndarray:
    c = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(c))


def _min_rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking unit vector a onto unit vector b."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    b = b / max(float(np.linalg.norm(b)), 1e-12)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c > 1.0 - 1e-9:
        return np.eye(3)
    if c < -1.0 + 1e-9:
        seed = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, seed)
        return _axis_rotation(axis, np.pi)
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + K + K @ K * (1.0 / (1.0 + c))


def _slerp_hand(Ra: np.ndarray, Rb: np.ndarray, t: float, e1: np.ndarray, frame_a: np.ndarray) -> np.ndarray:
    """Interpolate two hand orientations along aim (great circle) and roll separately.

    A plain SO(3) slerp between two orientations that differ mostly in roll
    sweeps the finger direction (aim) far away from both endpoints (up to
    ~180 deg from the forearm), which no wrist can do. Interpolating the aim
    on the sphere and the roll about it keeps the aim inside the cone of the
    two endpoints.
    """
    aa = np.asarray(Ra, dtype=np.float64) @ e1
    ab = np.asarray(Rb, dtype=np.float64) @ e1
    na, nb = float(np.linalg.norm(aa)), float(np.linalg.norm(ab))
    if na < 1e-9 or nb < 1e-9:
        return Ra.copy()
    aa = aa / na
    ab = ab / nb
    angle = float(np.arccos(np.clip(float(np.dot(aa, ab)), -1.0, 1.0)))
    if angle < 1e-6:
        aim = aa
    else:
        s = np.sin(angle)
        aim = (np.sin((1.0 - t) * angle) * aa + np.sin(t * angle) * ab) / s
        aim = aim / max(float(np.linalg.norm(aim)), 1e-12)
    lateral_a = np.asarray(Ra, dtype=np.float64) @ frame_a[:, 1]
    lateral_b = np.asarray(Rb, dtype=np.float64) @ frame_a[:, 1]
    lateral_a = lateral_a - aa * float(np.dot(lateral_a, aa))
    lateral_b = lateral_b - ab * float(np.dot(lateral_b, ab))
    lateral_a = lateral_a / max(float(np.linalg.norm(lateral_a)), 1e-12)
    lateral_b = lateral_b / max(float(np.linalg.norm(lateral_b)), 1e-12)
    # transport each endpoint's lateral axis to the interpolated aim
    ta = _min_rotation(aa, aim) @ lateral_a
    tb = _min_rotation(ab, aim) @ lateral_b
    ta = ta - aim * float(np.dot(ta, aim))
    tb = tb - aim * float(np.dot(tb, aim))
    ta = ta / max(float(np.linalg.norm(ta)), 1e-12)
    tb = tb / max(float(np.linalg.norm(tb)), 1e-12)
    cross = np.cross(ta, tb)
    turn = float(np.arctan2(float(np.dot(aim, cross)), float(np.dot(ta, tb))))
    lateral = _axis_rotation(aim, t * turn) @ ta
    world_frame = np.stack([aim, lateral, np.cross(aim, lateral)], axis=1)
    return world_frame @ frame_a.T


def _smooth_quaternions(Q: np.ndarray, sigma_s: float, fps: float) -> np.ndarray:
    """Zero-phase Gaussian low-pass on a continuous sequence of rotations (zero order hold at the edges)."""
    from scipy.spatial.transform import Rotation

    if sigma_s <= 0 or len(Q) < 2:
        return Q.copy()
    q = Rotation.from_matrix(np.asarray(Q, dtype=np.float64).reshape(-1, 3, 3)).as_quat()
    for f in range(1, len(q)):
        if float(np.sum(q[f] * q[f - 1])) < 0.0:
            q[f] *= -1.0
    sigma = max(float(sigma_s) * float(fps), 1e-6)
    radius = int(np.ceil(3.0 * sigma))
    offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    acc = np.zeros_like(q)
    src_idx = np.arange(len(q))
    for off, weight in zip(offsets, kernel):
        acc += weight * q[np.clip(src_idx + off, 0, len(q) - 1)]
    acc /= np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
    return Rotation.from_quat(acc).as_matrix()


def _clamp_wrist_flexion(Q: np.ndarray, fore: np.ndarray | None, e1: np.ndarray) -> tuple[np.ndarray, int]:
    """Bound the wrist flexion (angle between finger axis and forearm) by rotating minimally."""
    out = np.asarray(Q, dtype=np.float64).copy()
    if fore is None:
        return out, 0
    clamped = 0
    for f in range(len(out)):
        a = out[f] @ e1
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(fore[f]))
        if na < 1e-9 or nb < 1e-9:
            continue
        a = a / na
        b = fore[f] / nb
        angle = float(np.degrees(np.arccos(np.clip(float(np.dot(a, b)), -1.0, 1.0))))
        if angle <= ORIENT_MAX_FLEX_DEG:
            continue
        axis = np.cross(a, b)
        n = float(np.linalg.norm(axis))
        if n < 1e-9:
            if float(np.dot(a, b)) > 0.0:
                continue
            seed = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            axis = np.cross(a, seed)
            n = float(np.linalg.norm(axis))
            if n < 1e-9:
                continue
        out[f] = _axis_rotation(axis / n, float(np.radians(angle - ORIENT_MAX_FLEX_DEG))) @ out[f]
        clamped += 1
    return out, clamped


def _forearm_frames(fore: np.ndarray) -> np.ndarray:
    """Smooth orthonormal frames whose first column follows `fore` (parallel transport, no spin)."""
    n = len(fore)
    G = np.zeros((n, 3, 3))
    prev_f = None
    prev_u = None
    for f in range(n):
        v = np.asarray(fore[f], dtype=np.float64)
        length = float(np.linalg.norm(v))
        if length < 1e-6:
            if prev_f is None:
                return None  # type: ignore[return-value]
            G[f] = G[f - 1]
            continue
        cur_f = v / length
        if prev_f is None:
            seed = np.array([0.0, 1.0, 0.0]) if abs(cur_f[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
            cur_u = seed - cur_f * float(np.dot(seed, cur_f))
            cur_u /= max(float(np.linalg.norm(cur_u)), 1e-12)
        else:
            cur_u = _min_rotation(prev_f, cur_f) @ prev_u
            cur_u = cur_u - cur_f * float(np.dot(cur_u, cur_f))
            cur_u /= max(float(np.linalg.norm(cur_u)), 1e-12)
        G[f] = np.stack([cur_f, cur_u, np.cross(cur_f, cur_u)], axis=1)
        prev_f, prev_u = cur_f, cur_u
    return G


def _stabilize_orient_side(
    Q: np.ndarray,
    valid: np.ndarray,
    fore: np.ndarray | None,
    frame_a: np.ndarray,
    fps: float,
) -> np.ndarray:
    """One side: robust local-medoid snap + outlier interpolation + low-pass + flex clamp."""
    from scipy.spatial.transform import Rotation

    n = len(Q)
    if n < ORIENT_MIN_FRAMES or int(valid.sum()) < ORIENT_MIN_FRAMES:
        return Q.copy()
    e1 = frame_a[:, 0]
    q = Rotation.from_matrix(np.asarray(Q, dtype=np.float64).reshape(-1, 3, 3)).as_quat()
    dots = np.clip(np.abs(q @ q.T), -1.0, 1.0)
    dist = np.degrees(2.0 * np.arccos(dots))
    cand = np.asarray(valid, dtype=bool).copy()
    if fore is not None:
        e1_world = np.einsum("fij,j->fi", Q, e1)
        flex = np.degrees(np.arccos(np.clip(np.sum(e1_world * fore, axis=1), -1.0, 1.0)))
        cand &= flex <= ORIENT_PRE_REJECT_FLEX_DEG
    if int(cand.sum()) < ORIENT_MIN_FRAMES:
        cand = np.asarray(valid, dtype=bool).copy()
    radius = max(2, int(round(ORIENT_WINDOW_S * float(fps))))
    medoid = np.zeros(n, dtype=np.int64)
    score = np.zeros(n, dtype=np.float64)
    for f in range(n):
        lo, hi = max(0, f - radius), min(n, f + radius + 1)
        window = np.arange(lo, hi)
        pool = window[cand[window]]
        if len(pool) == 0:
            pool = window
        d = dist[np.ix_(pool, pool)]
        total = np.minimum(d, ORIENT_CLIP_DEG).sum(axis=1)
        medoid[f] = int(pool[int(np.argmin(total))])
        score[f] = float(dist[f, medoid[f]])
    good = (score <= ORIENT_OUTLIER_DEG) & cand
    good_idx = np.flatnonzero(good)
    filled = np.asarray(Q, dtype=np.float64).copy()
    if len(good_idx) == 0:
        filled[:] = Q[medoid]
    else:
        forearm_frames = _forearm_frames(fore) if fore is not None else None
        if fore is not None and forearm_frames is None:
            forearm_frames = None
        nearest_prev = np.empty(n, dtype=np.int64)
        nearest_next = np.empty(n, dtype=np.int64)
        last = -1
        for f in range(n):
            if good[f]:
                last = f
            nearest_prev[f] = last
        last = -1
        for f in range(n - 1, -1, -1):
            if good[f]:
                last = f
            nearest_next[f] = last

        def fill_orientation(f: int, a: int, b: int, t: float) -> np.ndarray:
            if forearm_frames is None:
                if a == b:
                    return Q[medoid[a]].copy()
                return _slerp_hand(Q[medoid[a]], Q[medoid[b]], t, e1, frame_a)
            # interpolate in the forearm frame: the hand co-rotates with the
            # swinging forearm while the wrist angle stays in its plausible cone
            ga = forearm_frames[a]
            rel_a = ga.T @ Q[medoid[a]]
            if a == b:
                rel = rel_a
            else:
                rel_b = forearm_frames[b].T @ Q[medoid[b]]
                rel = _slerp_hand(rel_a, rel_b, t, e1, frame_a)
            return forearm_frames[f] @ rel

        for f in range(n):
            if good[f]:
                filled[f] = Q[medoid[f]]
                continue
            a = int(nearest_prev[f])
            b = int(nearest_next[f])
            if a < 0 and b < 0:
                filled[f] = Q[medoid[f]]
            elif a < 0:
                filled[f] = fill_orientation(f, b, b, 0.0)
            elif b < 0:
                filled[f] = fill_orientation(f, a, a, 0.0)
            else:
                filled[f] = fill_orientation(f, a, b, (f - a) / max(b - a, 1))
    out = _smooth_quaternions(filled, ORIENT_SMOOTH_S, fps)
    if fore is not None:
        out, _ = _clamp_wrist_flexion(out, fore, e1)
        out = _smooth_quaternions(out, ORIENT_RECLAMP_SMOOTH_S, fps)
        out, _ = _clamp_wrist_flexion(out, fore, e1)
    return out


def stabilize_hand_orientation(
    orient: np.ndarray,
    valid: np.ndarray,
    template_joints: np.ndarray,
    fps: float = 30.0,
    *,
    cam_to_world: np.ndarray | None = None,
    joints_world: np.ndarray | None = None,
    joint_names=None,
) -> np.ndarray:
    """Turn the raw per-frame HaMeR wrist orientations into a time-coherent track.

    [local patch 2026-12-31] HaMeR is single-image: global_orient flips up to
    180 deg between consecutive frames on small/blurred hands. The retarget
    maps that orientation 1:1 onto the Mixamo Hand bone, so the baked clip
    explodes. Each frame's orientation is treated as a noisy vote: snap to the
    robust local medoid, interpolate rejected frames, low-pass, and clamp the
    wrist flexion against the body skeleton's forearm. Runs in the human world
    frame when `cam_to_world` is cached (needed for the forearm gate), else in
    the camera frame.
    """
    orient = np.asarray(orient, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if orient.ndim != 4 or orient.shape[1] != 2:
        return orient.copy()
    n = orient.shape[0]
    if n < ORIENT_MIN_FRAMES:
        return orient.copy()
    c2w = None if cam_to_world is None else np.asarray(cam_to_world, dtype=np.float64)
    forearm: list[np.ndarray | None] = [None, None]
    if c2w is not None and joints_world is not None:
        joints = np.asarray(joints_world, dtype=np.float64)
        if joints.ndim == 3 and joints.shape[0] == n and joints.shape[1] >= 22:
            names = [str(x) for x in joint_names] if joint_names is not None else []
            index = {name: i for i, name in enumerate(names)}
            pairs = (
                ("left_elbow", "left_wrist", 18, 20),
                ("right_elbow", "right_wrist", 19, 21),
            )
            got = True
            for s, (elbow_name, wrist_name, elbow_fallback, wrist_fallback) in enumerate(pairs):
                ei = index.get(elbow_name, elbow_fallback)
                wi = index.get(wrist_name, wrist_fallback)
                if max(ei, wi) >= joints.shape[1]:
                    got = False
                    break
                vec = joints[:, wi] - joints[:, ei]
                lengths = np.linalg.norm(vec, axis=1, keepdims=True)
                if float(lengths.max()) < 1e-6:
                    got = False
                    break
                forearm[s] = vec / np.maximum(lengths, 1e-9)
            if not got:
                forearm = [None, None]
    out = orient.copy()
    for s, side in enumerate(("Left", "Right")):
        frame_a = mano_frame(template_joints, side)
        if c2w is not None:
            q_work = np.einsum("ij,fjk->fik", c2w, orient[:, s])
            fore = forearm[s]
        else:
            q_work = orient[:, s]
            fore = None
        q_fixed = _stabilize_orient_side(q_work, valid[:, s], fore, frame_a, fps)
        if c2w is not None:
            out[:, s] = np.einsum("ji,fjk->fik", c2w, q_fixed)
        else:
            out[:, s] = q_fixed
    return out


class HamerHandModel:
    """HaMeR ViT-H + MANO head, inference only."""

    def __init__(self, device: str = "cpu", verbose: bool = True) -> None:
        import torch

        from ..vendor.hamer.mano_head import MANOTransformerDecoderHead
        from ..vendor.hamer.vit import ViT

        ensure_hamer_weights(verbose=verbose)
        ensure_mano_npz()
        self.device = torch.device(device)
        t0 = time.time()
        self.backbone = ViT(
            img_size=(256, 192), patch_size=16, embed_dim=1280, depth=32, num_heads=16,
            ratio=1, use_checkpoint=False, mlp_ratio=4, qkv_bias=True, drop_path_rate=0.55,
        )
        self.head = MANOTransformerDecoderHead(str(paths.HAMER_MEAN_PARAMS))
        state = torch.load(paths.HAMER_CKPT, map_location="cpu", weights_only=False)
        state = state.get("state_dict", state)
        self.backbone.load_state_dict({k[9:]: v for k, v in state.items() if k.startswith("backbone.")})
        self.head.load_state_dict({k[10:]: v for k, v in state.items() if k.startswith("mano_head.")})
        for module in (self.backbone, self.head):
            module.to(self.device).eval()
        if verbose:
            print(f"HaMeR loaded in {time.time() - t0:.1f}s on {self.device}")

    def crop(self, img_bgr: np.ndarray, box_xyxy: np.ndarray, is_right: bool) -> tuple[np.ndarray, np.ndarray, float]:
        """One normalised (3, 256, 256) RGB patch. Left hands are mirrored."""
        from skimage.filters import gaussian

        from ..vendor.hamer.crop import expand_to_aspect_ratio, generate_image_patch_cv2
        import cv2

        box = np.asarray(box_xyxy, dtype=np.float32)
        center = (box[2:4] + box[0:2]) / 2.0
        scale = RESCALE_FACTOR * (box[2:4] - box[0:2]) / 200.0
        size = float(expand_to_aspect_ratio(scale * 200, target_aspect_ratio=BBOX_SHAPE).max())
        img = img_bgr
        down = size / IMAGE_SIZE / 2.0
        if down > 1.1:
            img = gaussian(img, sigma=(down - 1) / 2, channel_axis=2, preserve_range=True)
        patch, _ = generate_image_patch_cv2(
            img, float(center[0]), float(center[1]), size, size, IMAGE_SIZE, IMAGE_SIZE,
            not is_right, 1.0, 0, border_mode=cv2.BORDER_CONSTANT,
        )
        patch = patch[:, :, ::-1].astype(np.float32) / 255.0
        patch = (patch - IMAGE_MEAN) / IMAGE_STD
        return np.ascontiguousarray(patch.transpose(2, 0, 1)), center, size

    def predict(self, patches: np.ndarray, is_right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """MANO finger rotations + wrist global orientation for a batch.

        Left hands are mirrored back. [local patch 2026-12-30] global_orient was
        discarded before; without it the hand's own orientation (palm normal)
        cannot be recovered — hand_pose[..., 0] is the index1 finger joint, not
        the wrist.
        """
        import torch

        x = torch.from_numpy(np.asarray(patches, dtype=np.float32)).to(self.device)
        with torch.no_grad():
            feats = self.backbone(x[:, :, :, 32:-32])
            params, _cam = self.head(feats)
        hp = params["hand_pose"].float().cpu().numpy()
        orient = params["global_orient"].float().cpu().numpy().reshape(x.shape[0], 3, 3)
        for i in np.flatnonzero(~np.asarray(is_right, dtype=bool)):
            hp[i] = _MIRROR @ hp[i] @ _MIRROR
            orient[i] = _MIRROR @ orient[i] @ _MIRROR
        return (
            hp.reshape(x.shape[0], 15, 3, 3).astype(np.float32),
            orient.astype(np.float32),
        )


def _load_pose_and_boxes(cache_dir: Path, n_frames: int) -> tuple[np.ndarray, np.ndarray]:
    import torch

    pose_path = cache_dir / "preprocess" / "vitpose.pt"
    box_path = cache_dir / "preprocess" / "bbx.pt"
    video_path = cache_dir / STAGED_VIDEO_NAME
    if not pose_path.is_file() or not box_path.is_file() or not video_path.is_file():
        raise FileNotFoundError(
            f"hand detection needs {STAGED_VIDEO_NAME}, vitpose.pt and bbx.pt under {cache_dir}"
        )
    kp = _as_numpy(torch.load(pose_path, weights_only=False))
    bbx = torch.load(box_path, weights_only=False)["bbx_xyxy"]
    boxes = _as_numpy(bbx)
    if kp.ndim != 3 or kp.shape[1] < 17 or kp.shape[-1] < 3:
        raise ValueError(f"vitpose cache must be (frames, 17, 3), got {getattr(kp, 'shape', None)}")
    if len(kp) != n_frames or len(boxes) != n_frames:
        raise ValueError(
            f"body cache has {len(kp)} pose frames and {len(boxes)} boxes, "
            f"but the skeleton has {n_frames}"
        )
    return kp, boxes


def _blank_pose(n: int) -> np.ndarray:
    return np.tile(np.eye(3, dtype=np.float32), (n, 2, 15, 1, 1))


def detect_on_cache(
    cache_dir: Path,
    n_frames: int,
    *,
    device: str = "cpu",
    verbose: bool = True,
    single_frame: bool = False,
    fps: float = 30.0,
    joints_world: np.ndarray | None = None,
    joint_names=None,
) -> dict[str, np.ndarray]:
    """Finger rotations aligned with the body skeleton's frames."""
    import cv2

    kp, boxes = _load_pose_and_boxes(cache_dir, n_frames)
    video_path = cache_dir / STAGED_VIDEO_NAME
    use_n = 1 if single_frame else n_frames
    pose = _blank_pose(use_n)
    orient = np.tile(np.eye(3, dtype=np.float32), (use_n, 2, 1, 1))
    valid = np.zeros((use_n, 2), dtype=bool)
    model: HamerHandModel | None = None
    pending: list[tuple[int, int, np.ndarray, bool]] = []

    def flush() -> None:
        if not pending:
            return
        assert model is not None
        rotations, globals_ = model.predict(
            np.stack([item[2] for item in pending]),
            np.array([item[3] for item in pending]),
        )
        for i, (frame, side, *_rest) in enumerate(pending):
            pose[frame, side] = rotations[i]
            orient[frame, side] = globals_[i]
            valid[frame, side] = True
        pending.clear()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"cannot open staged video {video_path}")
    t0 = time.time()
    try:
        for frame_i in range(use_n):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(
                    f"{video_path.name} ended at frame {frame_i}, expected {use_n}"
                )
            for side, is_right in ((0, False), (1, True)):
                box = wrist_box(kp[frame_i], boxes[frame_i], left=not is_right)
                if box is None:
                    continue
                if model is None:
                    model = HamerHandModel(device=device, verbose=verbose)
                patch, _center, _size = model.crop(frame, box, is_right)
                pending.append((frame_i, side, patch, is_right))
            if len(pending) >= BATCH:
                flush()
            if verbose and use_n > 1 and (frame_i == 0 or (frame_i + 1) % 30 == 0 or frame_i == use_n - 1):
                seen = valid[: frame_i + 1].sum(axis=0)
                print(
                    f"  hands  frame {frame_i + 1}/{use_n}  "
                    f"left {int(seen[0])}  right {int(seen[1])}  {time.time() - t0:.0f}s"
                )
        flush()
    finally:
        cap.release()
    if single_frame and n_frames != 1:
        pose = np.repeat(pose, n_frames, axis=0)
        orient = np.repeat(orient, n_frames, axis=0)
        valid = np.repeat(valid, n_frames, axis=0)
    if verbose:
        seen = valid.sum(axis=0)
        print(
            f"hands done     {n_frames} frames, left seen {int(seen[0])}, "
            f"right seen {int(seen[1])}, {time.time() - t0:.0f}s"
        )
    with np.load(ensure_mano_npz()) as mano:
        template = np.asarray(mano["J"], dtype=np.float32)
    cam_to_world = cam_to_world_from_cache(cache_dir)
    if verbose:
        print("hand camera->world  " + ("found" if cam_to_world is not None else "not cached (hand_orient stays camera-frame)"))
    orient_raw = orient.copy()
    if not single_frame:
        orient = stabilize_hand_orientation(
            orient,
            valid,
            template,
            fps,
            cam_to_world=cam_to_world,
            joints_world=joints_world,
            joint_names=joint_names,
        ).astype(np.float32)
        if verbose and use_n > 1:
            before = _orientation_step_stats(orient_raw)
            after = _orientation_step_stats(orient)
            print(
                "hand orient stabilized  "
                + "  ".join(
                    f"{side}: max step {before[s]:.0f}->{after[s]:.0f} deg/frame"
                    for s, side in enumerate(("left", "right"))
                )
            )
    out = {
        "hand_pose": pose,
        "hand_orient": orient,
        "hand_orient_raw": orient_raw,
        "hand_valid": valid,
        "hand_template_joints": template,
        "hands": np.array(HAND_MODEL_NAME),
        "hand_pose_convention": np.array(HAND_POSE_CONVENTION),
    }
    if cam_to_world is not None:
        out["hand_cam_to_world"] = np.asarray(cam_to_world, dtype=np.float32)
    return out


def _orientation_step_stats(orient: np.ndarray) -> tuple[float, float]:
    """Max frame-to-frame orientation step (deg) per side; ignores placeholders."""
    steps = []
    for s in range(orient.shape[1]):
        Q = np.asarray(orient[:, s], dtype=np.float64)
        if len(Q) < 2:
            steps.append(0.0)
            continue
        delta = np.einsum("fji,fjk->fik", Q[1:], Q[:-1])
        steps.append(float(_rotation_angle(delta).max()))
    return (steps[0], steps[1])


def _rotation_from_axis_angle(aa: np.ndarray) -> np.ndarray:
    """Rodrigues: axis-angle (3,) -> 3x3 rotation matrix."""
    aa = np.asarray(aa, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(aa))
    if theta < 1e-12:
        return np.eye(3)
    k = aa / theta
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(theta) * kx + (1.0 - np.cos(theta)) * (kx @ kx)


def cam_to_world_from_cache(cache_dir: Path) -> np.ndarray | None:
    """Camera -> human-world rotation from the GVHMR cache next to the frames.

    Same static-camera recipe gvhmr's `_world_transl_from_incam` uses: the
    world- and camera-frame pelvis orientation of frame 0 differ exactly by the
    camera pose. Needed because HaMeR's global_orient lives in the camera frame
    while the body skeleton (joints_3d / joint_rotations) is in the world frame.
    """
    hmr = Path(cache_dir) / "hmr4d_results.pt"
    if not hmr.is_file():
        return None
    try:
        import torch

        pred = torch.load(hmr, map_location="cpu", weights_only=False)
        gl = pred.get("smpl_params_global")
        ic = pred.get("smpl_params_incam")
        if not gl or not ic:
            return None
        r_gl = _rotation_from_axis_angle(_as_numpy(gl["global_orient"])[0])
        r_ic = _rotation_from_axis_angle(_as_numpy(ic["global_orient"])[0])
        return r_gl @ r_ic.T
    except Exception:  # noqa: BLE001
        return None


def append_hands(skeleton_npz: Path, arrays: dict[str, np.ndarray]) -> Path:
    """Add the finger arrays to an existing skeleton file."""
    skeleton_npz = Path(skeleton_npz)
    with np.load(skeleton_npz, allow_pickle=True) as data:
        payload = {key: data[key] for key in data.files}
    payload.update(arrays)
    np.savez_compressed(skeleton_npz, **payload)
    return skeleton_npz


def detect_and_append(
    cache_dir: Path,
    skeleton_npz: Path,
    n_frames: int,
    *,
    device: str = "cpu",
    verbose: bool = True,
    single_frame: bool = False,
) -> Path:
    fps = 30.0
    joints_world = None
    joint_names = None
    skeleton_npz = Path(skeleton_npz)
    if skeleton_npz.is_file():
        with np.load(skeleton_npz, allow_pickle=True) as data:
            if "fps" in data.files:
                fps = float(np.asarray(data["fps"]).reshape(-1)[0])
            if "joints_3d" in data.files:
                joints_world = np.asarray(data["joints_3d"], dtype=np.float64)
            if "joint_names" in data.files:
                joint_names = [str(x) for x in data["joint_names"]]
    arrays = detect_on_cache(
        cache_dir,
        n_frames,
        device=device,
        verbose=verbose,
        single_frame=single_frame,
        fps=fps,
        joints_world=joints_world,
        joint_names=joint_names,
    )
    return append_hands(skeleton_npz, arrays)

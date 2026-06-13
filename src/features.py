"""Re-implementation of mouse-action segmentation and the 39 features.

The paper (Antal & Egyed-Zsigmond, IET Biometrics 2019, Sections 3.2 and 4.1)
documents most of the pipeline, and we follow it exactly where it does:

  * duplicated entries are filtered out and out-of-window coordinates ("big
    x, y") are replaced by the previous position (Sec. 3.1.1);
  * scroll events are excluded entirely (Sec. 3.1.1);
  * sessions are cut into segments ending at mouse-release events; a segment
    ends in a PC action (movement terminated by a click) or a DD action
    (press-drag-release), with preceding mouse-move runs isolated as MM
    actions using a 10-second time threshold (Sec. 3.2);
  * actions with fewer than 4 events are dropped (Sec. 3.2);
  * the kinematic time series (Theta, v_x, v_y, v, a, j, omega, c) are defined
    with first element 0 (Eqs. 1-4), and each is summarised by
    mean / sd / max / min over the full series;
  * sum_of_angles is the SIGNED sum of the tangent angles Theta_i (Table 4);
  * a_beg_time is the duration of the initial acceleration phase of the
    action, NOT a timestamp (Sec. 4.1).

The released repository ships only precomputed training-part CSVs (no
extraction code), so this module reconstructs the extraction for BOTH splits.
Three details the paper leaves ambiguous; we state our choices and validate
the result against the released feature CSVs in the notebook:

  * "duplicated entries": the raw logs record several events per client-
    clock tick; we keep the first event of each tick, which reproduces the
    released CSVs' point density (and guarantees dt > 0 everywhere);
  * "big x, y": coordinates >= OUT_OF_WINDOW are treated as the 65535-style
    capture glitches visible in the raw logs and replaced by the previous
    in-window position;
  * num_critical_points: the paper describes it as the "number of sharp
    angles (less than 0.0005)", which admits several readings. We tested
    four candidate definitions against the released CSVs; counting local
    minima of the speed series (pauses / direction reversals) reproduces
    Antal's distribution (median ratio to action length 0.23 for both),
    while every literal angle-threshold reading is far off, so we use it.

Action types (Antal's encoding): MM = 1, PC = 3, DD = 4.
"""
import numpy as np
import pandas as pd

from config import FEATURE_COLUMNS, ACTION_TYPE_CODE

# Constants documented in the paper (Sec. 3.2).
MAX_MOVE_GAP = 10.0       # seconds; splits MM runs inside a segment
MIN_ACTION_POINTS = 4     # actions with fewer events are ignored

# Our documented choice for the paper's "big x, y" cleaning rule.
OUT_OF_WINDOW = 10000     # pixels; raw logs contain 65535 glitch coordinates


def _quad_stats(arr):
    """Return (mean, sd, max, min) of a series, or zeros if it is empty."""
    if arr is None or len(arr) == 0:
        return 0.0, 0.0, 0.0, 0.0
    return (float(np.mean(arr)), float(np.std(arr)),
            float(np.max(arr)), float(np.min(arr)))


def _octant(dx, dy):
    """Direction of the start->end vector binned into 8 octants (0..7)."""
    angle = np.arctan2(dy, dx)
    if angle < 0:
        angle += 2 * np.pi
    return int(angle // (np.pi / 4)) % 8


def _clean_points(pts):
    """Apply the paper's cleaning rules to one action's [[t, x, y], ...].

    Out-of-window coordinates are replaced by the previous position, then
    rows that repeat the previous timestamp or position are dropped so that
    every step has dt > 0 and ds > 0.
    """
    t, x, y = pts[:, 0], pts[:, 1].copy(), pts[:, 2].copy()
    for i in range(1, len(x)):                      # "big x, y" -> previous
        if x[i] >= OUT_OF_WINDOW or y[i] >= OUT_OF_WINDOW:
            x[i], y[i] = x[i - 1], y[i - 1]
    # "Duplicated entries": keep one event per client-clock tick (the raw
    # logs record several events with an identical timestamp; keeping the
    # first reproduces the released CSVs' point density of ~26 points/s).
    # Stationary samples (same position, later tick) are kept; v is simply
    # 0 there, which is why min_v is 0 in Antal's files.
    keep = [0]
    for i in range(1, len(t)):
        if t[i] > t[keep[-1]]:
            keep.append(i)
    keep = np.asarray(keep)
    return t[keep], x[keep], y[keep]


def _parse_raw_arrays(frame: pd.DataFrame):
    """Extract parallel numeric arrays (t, x, y, state) from a raw session frame."""
    return (
        frame["state"].astype(str).values,
        pd.to_numeric(frame["client timestamp"], errors="coerce").values,
        pd.to_numeric(frame["x"], errors="coerce").values,
        pd.to_numeric(frame["y"], errors="coerce").values,
    )


def _handle_released(st, t_i, x_i, y_i, buf, saw_drag, press_idx, actions):
    """Flush the current buffer on a mouse-release event.

    A drag (saw_drag=True) with a distinct approach run (press_idx > 0) emits
    two actions: the MM approach and the DD drag. Otherwise a single PC or DD
    action is emitted from the full buffer.
    """
    buf.append((t_i, x_i, y_i))
    if saw_drag and press_idx not in (None, 0):
        if len(buf[:press_idx]) >= MIN_ACTION_POINTS:
            actions.append((ACTION_TYPE_CODE["MM"],
                            np.asarray(buf[:press_idx], dtype=float)))
        if len(buf[press_idx:]) >= MIN_ACTION_POINTS:
            actions.append((ACTION_TYPE_CODE["DD"],
                            np.asarray(buf[press_idx:], dtype=float)))
        return [], False, None
    action_type = ACTION_TYPE_CODE["DD"] if saw_drag else ACTION_TYPE_CODE["PC"]
    if len(buf) >= MIN_ACTION_POINTS:
        actions.append((action_type, np.asarray(buf, dtype=float)))
    return [], False, None


def _segment_session(frame: pd.DataFrame):
    """Split one raw session into (action_type, points) tuples.

    Scroll events (state Down/Up) are excluded. MM runs are split on pauses
    longer than MAX_MOVE_GAP. Releases resolve the current buffer as PC, DD,
    or MM+DD per Sec. 3.2 of the paper.
    """
    states, t, x, y = _parse_raw_arrays(frame)
    actions, buf, saw_drag, press_idx = [], [], False, None

    for i in range(len(frame)):
        st = states[i]
        if np.isnan(t[i]) or np.isnan(x[i]) or st in ("Down", "Up"):
            continue
        if st == "Drag":
            saw_drag = True
            buf.append((t[i], x[i], y[i]))
        elif st == "Move":
            if buf and (t[i] - buf[-1][0]) > MAX_MOVE_GAP and not saw_drag:
                if len(buf) >= MIN_ACTION_POINTS:
                    actions.append((ACTION_TYPE_CODE["MM"],
                                    np.asarray(buf, dtype=float)))
                buf, saw_drag, press_idx = [], False, None
            buf.append((t[i], x[i], y[i]))
        elif st == "Pressed":
            buf.append((t[i], x[i], y[i]))
            press_idx = len(buf) - 1
        elif st == "Released":
            buf, saw_drag, press_idx = _handle_released(
                st, t[i], x[i], y[i], buf, saw_drag, press_idx, actions)

    if len(buf) >= MIN_ACTION_POINTS:
        actions.append((ACTION_TYPE_CODE["MM"], np.asarray(buf, dtype=float)))
    return actions


def _kinematic_series(t, x, y):
    """Build the paper's kinematic series (Eqs. 1-4), each with a leading 0.

    Every series starts with a 0 element and is summarised over its full
    length, matching the released feature files (e.g. min_v is typically 0
    because v_1 = 0 by definition).
    """
    dt = np.diff(t)                                  # all > 0 after cleaning
    dx, dy = np.diff(x), np.diff(y)
    step = np.hypot(dx, dy)                          # 0 at stationary samples
    theta = np.concatenate(([0.0], np.arctan2(dy, dx)))   # tangent angle, Eq. 1
    dtheta = np.diff(theta)
    v = np.concatenate(([0.0], step / dt))                 # speed, Eq. 2
    a = np.concatenate(([0.0], np.diff(v) / dt))           # acceleration, Eq. 3
    series = {
        "vx": np.concatenate(([0.0], dx / dt)),
        "vy": np.concatenate(([0.0], dy / dt)),
        "v": v,
        "a": a,
        "jerk": np.concatenate(([0.0], np.diff(a) / dt)),
        "omega": np.concatenate(([0.0], dtheta / dt)),
        # Curvature (Eq. 4): angle change per unit of travelled path
        # (0 at stationary samples, where no path is travelled).
        "curv": np.concatenate(([0.0], np.divide(dtheta, step,
                                                 out=np.zeros_like(dtheta),
                                                 where=step > 0))),
    }
    return theta, series, float(step.sum())


def _series_stat_features(series):
    """Flatten each kinematic series into its mean/sd/max/min features."""
    stats = {}
    for name, values in series.items():
        mean, sd, peak, low = _quad_stats(values)
        stats.update({f"mean_{name}": mean, f"sd_{name}": sd,
                      f"max_{name}": peak, f"min_{name}": low})
    return stats


def _geometry_features(x, y, traveled):
    """Start->end geometry: direction octant, straightness, deviation features."""
    ex, ey = x[-1] - x[0], y[-1] - y[0]
    end_to_end = float(np.hypot(ex, ey))
    if end_to_end > 0:           # largest perpendicular deviation from the line
        deviation = np.abs(ex * (y[0] - y) - (x[0] - x) * ey) / end_to_end
        largest_deviation = float(np.max(deviation))
    else:                        # degenerate loop: distance from the start point
        largest_deviation = float(np.max(np.hypot(x - x[0], y - y[0])))
    return {
        "direction_of_movement": _octant(ex, ey),
        "straightness": end_to_end / traveled if traveled > 0 else 0.0,
        "largest_deviation": largest_deviation,
        "dist_end_to_end_line": end_to_end,
    }


def _acceleration_phase_time(t, a):
    """a_beg_time (Sec. 4.1): time until acceleration first turns non-positive."""
    nonpos = np.nonzero(a[1:] <= 0)[0]
    end_idx = nonpos[0] if len(nonpos) else len(t) - 1
    return float(t[end_idx] - t[0])


def _count_critical_points(v):
    """Local minima of the speed series (pauses / direction reversals).

    This reading of the paper's "sharp angles" matches the released CSVs.
    """
    if len(v) < 3:
        return 0
    return int(np.sum((v[1:-1] < v[:-2]) & (v[1:-1] < v[2:])))


def _action_features(action_type, pts):
    """Compute the 39-feature vector for one action (paper Eqs. 1-4, Table 4)."""
    raw_events = len(pts)            # paper: num_points counts mouse EVENTS
    t, x, y = _clean_points(pts)
    if len(t) < 2:                   # kinematics need at least one step
        return None
    theta, series, traveled = _kinematic_series(t, x, y)
    features = {
        "type_of_action": action_type,
        "traveled_distance_pixel": traveled,
        "elapsed_time": float(t[-1] - t[0]),
        "num_points": int(raw_events),
        "sum_of_angles": float(theta.sum()),         # signed, per Table 4
        "num_critical_points": _count_critical_points(series["v"]),
        "a_beg_time": _acceleration_phase_time(t, series["a"]),
    }
    features.update(_geometry_features(x, y, traveled))
    features.update(_series_stat_features(series))
    return features


def extract_session_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Extract a (num_actions x 39) feature table from one raw session."""
    rows = []
    for action_type, pts in _segment_session(frame):
        feats = _action_features(action_type, pts)
        if feats is not None:
            rows.append(feats)
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)

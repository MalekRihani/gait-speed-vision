"""Step 2 - From pixel tracks to physical gait metrics.

1. Camera self-calibration (no checkerboard): for a flat ground and a pinhole
   camera, a person's pixel height grows linearly with the image row of their
   feet:  h_px = k * (y_foot - y_horizon).  Fitting this line on all detections
   (RANSAC) gives the horizon row and, with an assumed adult stature, the
   camera height  H = stature / k.
2. Image -> ground plane (metres): the horizon row gives the camera tilt,
   tan(theta) = (cy - y_h) / f; each foot pixel's ray is rotated into the
   world frame and intersected with the ground, H metres below the camera.
3. Kinematics: Savitzky-Golay smoothing of the ground trajectory, analytic
   derivatives -> velocity and acceleration.
4. Cadence from pose: the signed left-minus-right ankle/knee offset completes
   one cycle per stride (2 steps); its FFT peak gives the cadence. This is
   scale-free and independent of the calibration.
5. Physics & health metrics: gait speed, step length = v / f_step,
   Froude number Fr = v^2 / (g L), and the clinical gait-speed band.

Usage:
    python gait.py --tracks outputs/tracks.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.linear_model import RANSACRegressor, LinearRegression

G = 9.81
STATURE = 1.70           # assumed adult height (m) - the only scale prior
LEG = 0.53 * STATURE     # leg length ~ 0.53 x stature (anthropometric ratio)
W, H_IMG = 768, 576
KP = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder",
      "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip",
      "l_knee", "r_knee", "l_ankle", "r_ankle"]


def foot_point(df):
    """Mid-ankle when both ankles are confident, else bottom-centre of the box."""
    good = (df.l_ankle_c > 0.5) & (df.r_ankle_c > 0.5)
    fx = np.where(good, (df.l_ankle_x + df.r_ankle_x) / 2, (df.x1 + df.x2) / 2)
    fy = np.where(good, (df.l_ankle_y + df.r_ankle_y) / 2, df.y2)
    return fx, fy


def calibrate(df):
    """Fit h_px = k (y_foot - y_h) on clean, full-body detections."""
    h = df.y2 - df.y1
    full = ((df.nose_c > 0.5) & (df.l_ankle_c > 0.5) & (df.r_ankle_c > 0.5)
            & (df.y2 < H_IMG - 3) & (df.y1 > 3) & (h / (df.x2 - df.x1) > 1.6))
    d = df[full]
    y = d.y2.values.reshape(-1, 1)
    model = RANSACRegressor(LinearRegression(), residual_threshold=6, random_state=0)
    model.fit(y, (d.y2 - d.y1).values)
    k = model.estimator_.coef_[0]
    b = model.estimator_.intercept_
    y_h = -b / k
    inl = model.inlier_mask_.mean()
    return {"k": k, "y_horizon": y_h, "camera_height_m": STATURE / k,
            "n_fit": int(len(d)), "inlier_ratio": float(inl)}


def to_ground(fx, fy, cal, f_px):
    """Back-project the foot point onto the ground plane of a tilted camera.

    The horizon row fixes the camera tilt: tan(theta) = (cy - y_h) / f.
    Each pixel ray is rotated into the world frame and intersected with the
    ground, H metres below the camera.
    """
    H, cy = cal["camera_height_m"], H_IMG / 2
    theta = np.arctan((cy - cal["y_horizon"]) / f_px)
    u, w = (fx - W / 2) / f_px, (fy - cy) / f_px
    down = w * np.cos(theta) + np.sin(theta)
    fwd = np.cos(theta) - w * np.sin(theta)
    t = H / np.maximum(down, 1e-3)
    return t * u, t * fwd


def _spectrum(sig, fps):
    d = pd.Series(sig).interpolate(limit_direction="both").values
    d = d - savgol_filter(d, min(len(d) // 2 * 2 - 1, 31), 1)   # remove slow trend
    d = (d - d.mean()) / (d.std() + 1e-9) * np.hanning(len(d))
    n = 16 * len(d)                                              # zero-pad
    p = np.abs(np.fft.rfft(d, n)) ** 2
    f = np.fft.rfftfreq(n, 1 / fps)
    return f, p / p[(f > 0.4) & (f < 4)].sum()


def cadence(track, fps):
    """Cadence (steps/min) from the signed left-right leg signal.

    The left-minus-right ankle (and knee) offset, projected on its main axis,
    completes one cycle per stride (= 2 steps), whatever the walking direction.
    Ankle and knee are measured independently: if they agree, the estimate is
    trusted. Scale-free, so it does not depend on the camera calibration.
    """
    h = (track.y2 - track.y1).values
    est, P = {}, 0
    for j in ("ankle", "knee"):
        ok = (track[f"l_{j}_c"] > 0.3) & (track[f"r_{j}_c"] > 0.3)
        dx = np.where(ok, (track[f"l_{j}_x"] - track[f"r_{j}_x"]) / h, np.nan)
        dy = np.where(ok, (track[f"l_{j}_y"] - track[f"r_{j}_y"]) / h, np.nan)
        M = np.c_[dx - np.nanmean(dx), dy - np.nanmean(dy)]
        M = pd.DataFrame(M).interpolate(limit_direction="both").values
        axis = np.linalg.svd(M, full_matrices=False)[2][0]
        f, p = _spectrum(M @ axis, fps)
        band = (f >= 0.7) & (f <= 1.45)                  # stride 0.7-1.45 Hz
        est[j] = 2 * 60 * f[band][np.argmax(p[band])]
        P = P + p
    band = (f >= 0.7) & (f <= 1.45)
    f_stride = f[band][np.argmax(P[band])]
    share = P[np.abs(f - f_stride) < 0.1].sum() / P[(f > 0.4) & (f < 4)].sum()
    agree = abs(est["ankle"] - est["knee"]) <= 5
    return 2 * f_stride, {"f": f, "p": P / 2, "ankle_spm": est["ankle"],
                          "knee_spm": est["knee"], "peak_share": share,
                          "reliable": bool(agree and share > 0.3)}


def speed_band(v):
    if v >= 1.0:
        return "normal (>= 1.0 m/s)"
    if v >= 0.6:
        return "reduced (0.6-1.0 m/s)"
    return "low (< 0.6 m/s)"


def analyse(tracks, fps=7.0, hfov_deg=60.0, min_seconds=4.0):
    df = pd.read_csv(tracks)
    cal = calibrate(df)
    f_px = (W / 2) / np.tan(np.radians(hfov_deg / 2))
    df["fx"], df["fy"] = foot_point(df)
    df["X"], df["Z"] = to_ground(df.fx.values, df.fy.values, cal, f_px)

    people, series = [], {}
    for tid, tr in df.groupby("id"):
        tr = tr.sort_values("frame").reset_index(drop=True)
        # keep tracks long enough for a spectrum, and with no big gaps
        if len(tr) < min_seconds * fps or tr.frame.diff().max() > 3:
            continue
        win = 11 if len(tr) >= 11 else len(tr) // 2 * 2 - 1   # ~1.5 s window at 7 fps
        X = savgol_filter(tr.X, win, 2)
        Z = savgol_filter(tr.Z, win, 2)
        dt = 1 / fps
        vx = savgol_filter(tr.X, win, 2, deriv=1, delta=dt)
        vz = savgol_filter(tr.Z, win, 2, deriv=1, delta=dt)
        ax = savgol_filter(tr.X, win, 2, deriv=2, delta=dt)
        az = savgol_filter(tr.Z, win, 2, deriv=2, delta=dt)
        v = np.hypot(vx, vz)
        a = np.hypot(ax, az)
        walking = v > 0.3
        if walking.mean() < 0.5:
            continue
        v_gait = float(np.median(v[walking]))
        f_step, spec = cadence(tr, fps)
        step_len = v_gait / f_step
        fr = v_gait ** 2 / (G * LEG)
        people.append({
            "id": int(tid), "duration_s": round(len(tr) / fps, 1),
            "distance_m": round(float(np.sum(np.hypot(np.diff(X), np.diff(Z)))), 1),
            "gait_speed_mps": round(v_gait, 2),
            "accel_p95_mps2": round(float(np.percentile(a, 95)), 2),
            "cadence_spm": round(f_step * 60, 1),
            "step_length_m": round(step_len, 2),
            "step_len_over_height": round(step_len / STATURE, 2),
            "froude": round(fr, 3),
            "walk_ratio_m_per_spm": round(step_len / (f_step * 60), 4),
            "cadence_reliable": spec["reliable"],
            "health_band": speed_band(v_gait),
        })
        series[int(tid)] = {"frame": tr.frame.values, "t": tr.frame.values / fps, "X": X, "Z": Z, "v": v,
                            "fx": tr.fx.values, "fy": tr.fy.values, "spec": spec}
    return cal, f_px, pd.DataFrame(people), series


def sensitivity(tracks):
    """How much do speeds move if the camera FOV or stature prior is wrong?"""
    out = []
    for fov in (50, 60, 70):
        _, _, p, _ = analyse(tracks, hfov_deg=fov)
        out.append({"hfov_deg": fov, "median_speed": round(p.gait_speed_mps.median(), 2)})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", default="outputs/tracks.csv")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    cal, f_px, people, _ = analyse(a.tracks)
    print("calibration:", json.dumps({k: round(v, 3) for k, v in cal.items()}))
    print(people.to_string(index=False))
    sens = sensitivity(a.tracks)
    print("FOV sensitivity:", sens)
    print("stature prior: speeds scale linearly, +/-0.10 m -> +/-6%")
    Path(a.out).mkdir(exist_ok=True)
    people.to_csv(f"{a.out}/gait_metrics.csv", index=False)
    json.dump({"calibration": cal, "focal_px": f_px, "fov_sensitivity": sens},
              open(f"{a.out}/calibration.json", "w"), indent=2, default=float)

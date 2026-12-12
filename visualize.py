"""Step 3 - Figures and an annotated video.

Usage:
    python visualize.py --video data/vtest.avi --tracks outputs/tracks.csv
"""
import argparse
import subprocess
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import gait  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GOOD, WARN, CRIT = "#0aac23", "#fbb315", "#dc3c3d"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlecolor": INK, "figure.dpi": 130})

SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16)]


def band_color(v):
    return GOOD if v >= 1.0 else WARN if v >= 0.6 else CRIT


def fig_calibration(df, cal, out):
    df = df[(df.nose_c > 0.5) & (df.l_ankle_c > 0.5) & (df.r_ankle_c > 0.5)
            & (df.y2 < 573) & (df.y1 > 3)]
    h = df.y2 - df.y1
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(df.y2, h, s=4, color=BLUE, alpha=0.25, lw=0, label="full-body detections")
    ys = np.linspace(df.y2.min(), df.y2.max(), 50)
    ax.plot(ys, cal["k"] * (ys - cal["y_horizon"]), color=ORANGE, lw=2,
            label="RANSAC fit  h = k (y - y_horizon)")
    ax.set_xlabel("foot row in image (px)")
    ax.set_ylabel("person height in image (px)")
    ax.set_title("Camera self-calibration from people's height")
    ax.text(0.02, 0.97, f"horizon row = {cal['y_horizon']:.0f} px\n"
            f"camera height ~ {cal['camera_height_m']:.1f} m", transform=ax.transAxes,
            va="top", color=INK)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_birdseye(series, people, out):
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for _, p in people.iterrows():
        s = series[p.id]
        sc = ax.scatter(s["X"], s["Z"], c=s["v"], cmap="Blues", vmin=0, vmax=2,
                        s=6, lw=0)
        ax.annotate(f"#{p.id}", (s["X"][-1], s["Z"][-1]), fontsize=8, color=INK)
    cb = fig.colorbar(sc, ax=ax, shrink=0.8)
    cb.set_label("speed (m/s)", color=INK2)
    ax.set_xlabel("X - across the scene (m)")
    ax.set_ylabel("Z - distance from camera (m)")
    ax.set_aspect("equal")
    ax.set_title("Walking paths on the ground plane (bird's-eye view)")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_speed(people, out):
    p = people.sort_values("gait_speed_mps")
    fig, ax = plt.subplots(figsize=(7, 4))
    y = np.arange(len(p))
    ax.axvspan(0, 0.6, color=CRIT, alpha=0.07)
    ax.axvspan(0.6, 1.0, color=WARN, alpha=0.10)
    ax.axvspan(1.0, 2.1, color=GOOD, alpha=0.07)
    ax.barh(y, p.gait_speed_mps, height=0.6, color=[band_color(v) for v in p.gait_speed_mps])
    for yi, v in zip(y, p.gait_speed_mps):
        ax.text(v + 0.03, yi, f"{v:.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [f"person #{i}" for i in p.id])
    ax.set_xlim(0, 2.1)
    ax.set_xlabel("gait speed (m/s)")
    ax.set_title("Gait speed per person vs clinical bands")
    for x, t in [(0.3, "low"), (0.8, "reduced"), (1.55, "normal")]:
        ax.text(x, len(p) - 0.2, t, ha="center", color=INK2, fontsize=9)
    ax.set_ylim(-0.6, len(p) + 0.2)
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_cadence(series, people, out):
    pid = int(people.sort_values("duration_s").iloc[-1].id)
    s = series[pid]["spec"]
    f, p = s["f"], s["p"]
    m = (f > 0.3) & (f < 3.0)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(f[m], p[m], color=BLUE, lw=2)
    fs = s["ankle_spm"] / 120
    ax.axvline(fs, color=ORANGE, lw=1.5, ls="--")
    ax.set_ylim(0, p[m].max() * 1.15)
    ax.text(fs + 0.12, p[m].max() * 0.75,
            f"stride {fs:.2f} Hz\n= {2 * fs * 60:.0f} steps/min\n"
            f"(ankle {s['ankle_spm']:.0f}, knee {s['knee_spm']:.0f})", color=INK)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("normalised power")
    ax.set_title(f"Cadence from the left-right leg signal (person #{pid})")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def annotated_video(video, df, series, out_mp4, out_gif, fps=7.0):
    lookup = {}
    for pid, s in series.items():
        for fr, v in zip(s["frame"], s["v"]):
            lookup[(int(fr), pid)] = v
    cap = cv2.VideoCapture(video)
    tmp = Path(out_mp4).with_suffix(".frames")
    tmp.mkdir(exist_ok=True)
    i = 0
    by_frame = dict(tuple(df.groupby("frame")))
    while True:
        ok, img = cap.read()
        if not ok:
            break
        for _, r in by_frame.get(i, pd.DataFrame()).iterrows():
            v = lookup.get((i, int(r.id)))
            if v is None:
                cv2.rectangle(img, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)),
                              (170, 170, 170), 1, cv2.LINE_AA)
                continue
            hexc = band_color(v).lstrip("#")
            col = tuple(int(hexc[j:j + 2], 16) for j in (4, 2, 0))
            for a, b in SKELETON:
                pa = (r[f"{gait.KP[a]}_x"], r[f"{gait.KP[a]}_y"], r[f"{gait.KP[a]}_c"])
                pb = (r[f"{gait.KP[b]}_x"], r[f"{gait.KP[b]}_y"], r[f"{gait.KP[b]}_c"])
                if pa[2] > 0.4 and pb[2] > 0.4:
                    cv2.line(img, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])),
                             col, 2, cv2.LINE_AA)
            label = f"#{int(r.id)} {v:.2f} m/s"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            x, y = int(r.x1), int(r.y1) - 6
            cv2.rectangle(img, (x - 2, y - th - 4), (x + tw + 2, y + 3), (25, 25, 25), -1)
            cv2.putText(img, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(img, (0, 0), (768, 26), (25, 25, 25), -1)
        cv2.putText(img, f"Gait speed from video  |  t = {i / fps:5.1f} s  |  "
                    "green >= 1.0 m/s, amber 0.6-1.0, red < 0.6",
                    (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(tmp / f"{i:04d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        i += 1
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
                    "-i", str(tmp / "%04d.jpg"), "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "28", "-pix_fmt", "yuv420p", out_mp4], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
                    "-start_number", "150", "-i", str(tmp / "%04d.jpg"), "-frames:v", "56",
                    "-vf", "crop=600:330:168:20,scale=440:-1:flags=lanczos,split[a][b];"
                    "[a]palettegen=max_colors=48:stats_mode=diff[p];"
                    "[b][p]paletteuse=dither=none:diff_mode=rectangle",
                    out_gif], check=True)
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="data/vtest.avi")
    ap.add_argument("--tracks", default="outputs/tracks.csv")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    cal, f_px, people, series = gait.analyse(a.tracks)
    df = pd.read_csv(a.tracks)
    Path(a.out).mkdir(exist_ok=True)
    fig_calibration(df, cal, f"{a.out}/calibration.png")
    fig_birdseye(series, people, f"{a.out}/birdseye.png")
    fig_speed(people, f"{a.out}/gait_speed.png")
    fig_cadence(series, people, f"{a.out}/cadence.png")
    annotated_video(a.video, df, series, f"{a.out}/annotated.mp4", f"{a.out}/demo.gif")
    print("figures and video written to", a.out)

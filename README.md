# Gait Speed from Video: Computer Vision + Physics for Health Monitoring

Measures **walking speed, cadence and step length** for every person in an ordinary surveillance video, with **no markers, no wearables and no camera calibration pattern**. The physical metres are recovered from the people themselves.

![demo](outputs/demo.gif)

**Why it matters:** gait speed is called the *"sixth vital sign"*. In older adults it predicts survival (Studenski et al., *JAMA* 2011; pooled hazard ratio 0.88 per 0.1 m/s). Clinical bands (Studenski et al., 2003):

| Gait speed | Interpretation |
|---|---|
| ≥ 1.0 m/s | normal / healthy mobility |
| 0.6 – 1.0 m/s | reduced: higher risk of hospitalisation and functional decline |
| < 0.6 m/s | low: "dismobility" range |

A camera-based estimate could screen mobility passively, for example in a care home corridor or a clinic waiting area, without asking anyone to do a timed walk test.

> This is a research / portfolio project, not a medical device. The labels below describe the walkers in a public benchmark video, not patients.

---

## Data

The input is **real footage: PETS 2009 S2L1**, a standard public benchmark. It is shipped as `vtest.avi` in OpenCV's official samples: 795 frames at 768×576, filmed outdoors with actors walking through a campus scene.

One detail matters for the physics. The AVI header says 10 fps, but PETS 2009 was recorded at **about 7 fps**. Using the wrong frame rate scales every speed and cadence by 43%. The pipeline uses 7 fps.

## Pipeline

```
video ─► YOLOv8-pose + ByteTrack ─► per-person keypoint tracks
                                   │
          ┌────────────────────────┴───────────────────────┐
          ▼                                                ▼
 camera self-calibration                     left/right leg signal (scale-free)
 (people's pixel height vs foot row)          └► FFT ► stride freq ► cadence
          ▼
 tilted-camera back-projection ► ground-plane path (metres)
          ▼
 Savitzky-Golay smoothing ► velocity, acceleration
          ▼
 gait speed · step length · Froude number · clinical band
```

### 1. Detection and tracking (`track.py`)
YOLOv8s-pose runs at 1280 px, because people are only 50–150 px tall in this video. ByteTrack keeps the same ID for each person. The output is the bounding box and the 17 COCO keypoints per person per frame.

### 2. Camera self-calibration (physics of perspective)
For a pinhole camera above flat ground, a person's height in pixels grows **linearly** with the image row of their feet:

$$h_{px} = k\,(y_{foot} - y_{horizon})$$

A RANSAC line fitted on 2,000+ full-body detections gives the horizon row. With one prior, an average adult stature of 1.70 m, it also gives the camera height: $H = 1.70 / k \approx 8.3$ m.

![calibration](outputs/calibration.png)

### 3. Back-projection to the ground plane
The horizon row fixes the camera tilt, $\tan\theta = (c_y - y_h)/f$, which comes out at about 32° looking down. Each foot pixel's ray is rotated into the world frame and intersected with the ground, H metres below the camera. The result is a bird's-eye path in metres.

![birdseye](outputs/birdseye.png)

### 4. Kinematics
The path is smoothed with a Savitzky-Golay filter (about 1.5 s window, quadratic). Its analytic derivatives give velocity and acceleration. Gait speed is the median speed over the walking frames (speed above 0.3 m/s).

### 5. Cadence from pose, independent of the calibration
The left-minus-right ankle offset, projected on its main axis, completes **one cycle per stride (2 steps)** in any walking direction. Its FFT peak gives the stride frequency.

The same is computed independently from the **knees**. When ankle and knee agree within 5 steps/min, the estimate is flagged reliable. They agree for 10 of 12 people.

![cadence](outputs/cadence.png)

### 6. Physics and health metrics
- **Step length** = speed / step frequency
- **Froude number** $Fr = v^2 / (gL)$, with leg length $L = 0.53 \times$ stature. This is dimensionless walking speed. Humans walk at Fr of about 0.1–0.3 and switch to running near 0.5.
- **Walk ratio** = step length / cadence
- **Clinical band** from gait speed

## Results (12 people tracked ≥ 4 s)

![speed](outputs/gait_speed.png)

| | median | range |
|---|---|---|
| Gait speed | 0.95 m/s | 0.61 – 1.57 m/s |
| Cadence | 101 steps/min | 84 – 131 |
| Step length | 0.59 m | 0.39 – 0.74 m |
| Froude number | 0.10 | 0.04 – 0.28 |

Full table: [`outputs/gait_metrics.csv`](outputs/gait_metrics.csv)

**Physical plausibility checks.** Nothing here is fitted to the expected answers.
- All Froude numbers are below 0.5, so every person is walking, not running, as expected.
- Cadence, which needs no metric scale, falls in the normal human range (about 85–130 steps/min).
- Step length is 0.23–0.44 × stature. Typical walking is about 0.35–0.45, so the metric scale is in the right range. The slowest walkers are actors who stop and turn, which shortens their steps.

**Sensitivity.** The unknown camera field of view barely matters: median speed is 0.99, 0.95 and 0.96 m/s at 50°, 60° and 70°. The stature prior scales speeds linearly, so ±10 cm gives ±6%.

## Limitations (honest)
- There is no ground-truth speed in PETS 2009, so the validation is physical consistency, not error against a reference.
- The metric scale relies on an average-stature prior. A child or a very tall person will be off by their height ratio.
- At about 7 fps the cadence resolution is limited. Accuracy would improve with 25+ fps video.
- Far-away people (about 50 px tall) give noisier keypoints. Two of 12 tracks have ankle and knee cadence disagreeing, and are flagged.
- The actors' walking is staged, with stopping and milling about, so the "reduced" labels say nothing about their health.

## Run it

```bash
pip install -r requirements.txt
mkdir -p data && curl -L -o data/vtest.avi \
  https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi
python track.py        # ~10 min on CPU -> outputs/tracks.csv
python gait.py         # calibration + metrics -> outputs/gait_metrics.csv
python visualize.py    # figures + annotated video
```

## Stack
Python · Ultralytics YOLOv8-pose · ByteTrack · OpenCV · NumPy / SciPy (Savitzky-Golay, FFT) · scikit-learn (RANSAC) · pandas · Matplotlib · FFmpeg

## References
- Studenski S. et al. *Gait Speed and Survival in Older Adults.* JAMA, 2011.
- Studenski S. et al. *Physical Performance Measures in the Clinical Setting.* J Am Geriatr Soc, 2003.
- Middleton A., Fritz S., Lusardi M. *Walking Speed: The Functional Vital Sign.* J Aging Phys Act, 2015.
- Ferryman J., Shahrokni A. *PETS2009: Dataset and Challenge.* IEEE PETS Workshop, 2009.

---
**Author:** Malek Rihani · [Portfolio](https://malekrihani.vercel.app) · [GitHub](https://github.com/MalekRihani)

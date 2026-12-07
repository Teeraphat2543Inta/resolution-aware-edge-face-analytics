# Resolution-aware limits of edge face analytics

How far can a low-power edge camera pipeline see? This repository holds the code, raw results and manuscript source for a controlled simulation study of **face detection, gender and age estimation when a face is only 8–72 pixels wide** (about 8 m from a 1080p–4K camera), and of **scale-aware fine-tuning** that recovers part of the lost accuracy.

Author: Teeraphat Inta (Silpakorn University), teerapat2543jame@gmail.com

---

## Results at a glance

| Question | Finding | Evidence |
|---|---|---|
| Can the usual "resize the whole frame to 640 px" pipeline see far faces? | **No.** It finds 0% of faces narrower than 20 px. | Fig. 2, Table D1 |
| What recovers them? | Cut a **head region from the full-resolution frame and enlarge it** before face detection: **86% at 16 px, 95% at 26 px**. Tiling or a native-scale crop fail below 20 px, so *enlargement*, not just resolution, is what the detector needs. | Fig. 2 |
| How does gender accuracy fall with size? | 93.2% (full size) → 84.3% (26 px) → 73.4% (12 px) on an independent set (UTKFace, n=533). | Fig. 3, Table G1 |
| Is the error fair across sexes? | **No.** At 16–26 px male recall stays at 90–93% while female recall is 68–75%. A size-conditioned threshold lifts female recall 68%→80% at 16 px with no retraining. | Fig. 3b, Fig. 4a |
| Age? | Age regresses to the middle: children over-estimated by 12–16 years at ≤16 px; people over 60 under-estimated by 24–43 years. | Fig. 5 |
| Is the score still useful? | Yes: AUC 0.90 at 16 px and 0.95 at 26 px even where thresholded accuracy is 79–84%. | Fig. 4 |
| Image quality vs size? | At 12 px gender accuracy ranges 84.8% → 62.5% across noise/compression levels. Nearest-neighbour enlargement costs 22 points at 12 px; bilinear, bicubic and Lanczos agree within noise; flip TTA gives nothing. | paper §Ablations |
| Is there a simple law? | A pooled logistic law of accuracy against face width, validated by leaving one size out (mean error 0.9 points): 80/85/90% accuracy at about **18 / 28 / 50 px**. The score is over-confident on small faces (ECE 4%→10% from 26 to 8 px). | Fig. 6 |
| Can the system say "I don't know" with a guarantee? | A **certified abstention rule** that conditions the threshold on face size keeps the error among answered faces at 5–8% (target 10%) from 16 px up; one threshold calibrated at 72 px gives 13–27% at 8–26 px. Below 16 px nothing can be certified at that target. | Fig. 4b, Fig. 7 |
| What actually improves the model? | **Scale-aware fine-tuning** (2 epochs, half of FairFace images degraded to a random 8–72 px width): +10.5 points at 8 px (95% CI 9.3–11.5), +4.7 at 12 px, +3.6 at 16 px, +1.7 at 26 px on UTKFace (6,000 images, paired), **no loss at full size** (94.4% both); the male–female recall gap at 12–26 px shrinks 2–4×. A size-aware head gives no gain over a shared head. | Fig. 8 |
| INT8? | A post-training-quantisation *proxy* costs about 1.5–3.6 points at ≥26 px and is not demonstrably worse at smaller sizes. | paper §Quantisation |

All numbers except the model-only board measurements are float-model or proxy simulation results. An end-to-end board study is specified but not yet reported (see Limitations).

---

## Method

**Simulation.** A real face image is rescaled to a target width *p* with an area filter, jittered by rotation (±5°), scale (±8%) and translation (±6%) to imitate detector box noise, corrupted by Gaussian noise (σ=3) and JPEG (q=85), and enlarged bicubically to the classifier input. Three jittered copies per image are generated; the "vote" is the mean probability over the three. For detection, the degraded face is pasted into a synthetic 1080p scene.

**Pipeline (Fig. 1).** Person/head box → crop from the *full-resolution* frame → enlarge to 640 px → face detector → face-selection rule (centre-penalised score, robust to neighbours) → EfficientNet-B3 gender and age heads → size gate and size-conditioned abstention.

![pipeline](figs/f1_pipeline.png)

**Statistics.** 95% bootstrap intervals over images (cluster bootstrap for the logistic law), paired differences wherever two models see the same degraded image, 2-fold cross-validation by image for every mitigation, detection rates over 100 scenes per setting (about ±5–10 points).

---

## 1. Detection: enlarge, do not just crop

| Face width (px) | 8 | 12 | 16 | 20 | 26 | 36 | 48 |
|---|---|---|---|---|---|---|---|
| A whole frame resized to 640 | 0 | 0 | 0 | 0 | 1 | 4 | 26 |
| B tiling at native scale | 0 | 0 | 1 | 19 | 64 | 86 | 92 |
| C head ROI, native scale | 0 | 0 | 0 | 22 | 62 | 93 | 93 |
| **D head ROI, enlarged (proposed)** | **29** | **81** | **86** | **93** | **95** | **94** | **95** |

Face found (%), head-box error ±0.3 face widths, plain scenes.

![detection](figs/f2_detection.png)

---

## 2. Gender and age at small sizes

| Face (px) | Overall single [95% CI] | Vote | Male recall | Female recall |
|---|---|---|---|---|
| full | 93.2 [91.2, 95.1] | 93.2 | 94.8 | 91.7 |
| 72 | 90.8 [88.7, 92.9] | 91.4 | 94.3 | 87.3 |
| 48 | 90.2 [88.0, 92.2] | 91.4 | 93.6 | 86.8 |
| 36 | 89.1 [86.7, 91.2] | 91.0 | 94.4 | 83.8 |
| 26 | 84.3 [81.6, 86.9] | 86.1 | 93.3 | 75.3 |
| 20 | 81.9 [79.0, 84.5] | 82.9 | 93.0 | 70.7 |
| 16 | 78.9 [75.9, 81.9] | 79.9 | 89.9 | 67.9 |
| 12 | 73.4 [70.4, 76.5] | 75.2 | 77.9 | 68.9 |
| 10 | 71.7 [69.0, 74.7] | 74.5 | 66.5 | 76.9 |
| 8 | 69.4 [66.4, 72.3] | 71.7 | 63.7 | 75.2 |

UTKFace, n=533, float model. The preferred class flips between 12 and 10 px.

![gender](figs/f3_gender.png)

![age](figs/f5_age.png)

---

## 3. Calibration, thresholds and certified abstention

A single threshold fixed at full size is wrong at small sizes in a *sex-dependent* way. Conditioning the threshold on face size removes the imbalance, and a distribution-free certificate (target error α=10%, confidence δ=10%) tells you at which sizes an answer can be trusted at all.

![calibration](figs/f4_calibration.png)

![selective](figs/f_sel.png)

![law](figs/f_law.png)

---

## 4. Scale-aware fine-tuning

| Face (px) | 8 | 10 | 12 | 16 | 20 | 26 | 36 | 48 | full |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 66.8 | 74.2 | 80.6 | 85.0 | 88.3 | 90.3 | 91.8 | 92.9 | 94.5 |
| Scale-aware | 77.3 | 82.7 | 85.3 | 88.6 | 90.3 | 92.0 | 92.9 | 93.8 | 94.5 |
| Difference | +10.5 | +8.6 | +4.7 | +3.6 | +2.0 | +1.7 | +1.1 | +0.8 | 0.0 |
| 95% CI | 9.3–11.5 | 7.6–9.6 | 3.9–5.6 | 2.8–4.3 | 1.4–2.6 | 1.1–2.2 | 0.6–1.6 | 0.4–1.3 | −0.4–0.4 |

Independent set (UTKFace, n=6,000), paired bootstrap, 1,000 resamples.

![scale-aware](figs/f_scale.png)

---

## 5. Additional detail from the raw results

**Image quality matters as much as size.** Gender accuracy (%) by face width and degradation level (clean / default noise σ=3, JPEG 85 / harsh):

| Face (px) | clean | default | harsh |
|---|---|---|---|
| 12 | 84.8 | 73.7 | 62.5 |
| 18 | 90.2 | 83.0 | 69.3 |
| 26 | 91.5 | 87.7 | 79.8 |

![quality](figs/x1_quality_heatmap.png)

**Age error by true-age group.** Mean absolute error and signed bias grow sharply below 20 px; the model shrinks every prediction toward the middle of the age range.

![age](figs/x2_age_mae_bias.png)

**Sex-recall gap before and after scale-aware fine-tuning** (FairFace validation subset, 3,000 images; the epoch-0/1 curves are intermediate checkpoints).

![gap](figs/x3_fairface_gap.png)

**Detector confidence threshold.** Raising the threshold lowers false positives (text-like regions dominate them) but costs recall at small sizes; 0.3 is used.

![conf](figs/x4_conf_tradeoff.png)

Every figure and table above is regenerated from the JSON/CSV files in `results/`.

---

## Deployment guidance (from the paper)

1. Gate by measured face width: report gender only above about 16 px, age only above about 35 px for children.
2. Use head-ROI-enlarged detection, never whole-frame resize, for faces under 40 px.
3. Use a size-conditioned decision threshold and a size-conditioned abstention rule.
4. Prefer scale-aware fine-tuned weights; keep bicubic/bilinear/Lanczos enlargement, never nearest-neighbour.

## Reproduce

```bash
cd paper && pdflatex manuscript.tex && pdflatex manuscript.tex   # manuscript
ls code/        # sim*.py, quant_proxy.py, rep_second_dataset.py, selective_risk.py,
                # size_aware_head.py, scale_aware_*.py  (fixed seeds, resumable)
ls results/     # raw JSON/CSV behind every table and figure
```
`scale_train_kaggle.py` is the fine-tuning script as run on Kaggle (2 × T4). Datasets (UTKFace, FairFace, WIDER FACE) are public and not redistributed; model weights are not included.

## Limitations

- Float-model and proxy simulation, not an end-to-end board study; the INT8 result is a proxy.
- Degradation is synthetic (rescale + noise + JPEG); real optics, motion blur and lighting may differ.
- Gender is treated as the binary label of the public datasets; per-group sample sizes (e.g. by race label) are small and indicative only.
- Absolute numbers depend on the checkpoint; the baseline for the fine-tuning study is an earlier checkpoint of the same line.
- This analysis is for aggregate audience measurement; it is not suitable for identifying or making decisions about individuals.

## Notes

- Assistance by an AI system is declared in the paper's Declarations section.
- No licence has been chosen yet; add one before reuse by others.

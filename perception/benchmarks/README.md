# Perception Quality Benchmark & Evaluation Suite

This directory provides a permanent, repeatable benchmark harness ([`evaluate_perception.py`](./evaluate_perception.py)) and versioned report ([`latest_report.json`](./latest_report.json)) to prevent regressions and measure continuous quality improvements across releases.

## Six Scientific Evaluation Pillars & Hard Quality Gates

| Pillar | What It Evaluates | Hard Gate |
| --- | --- | --- |
| **1. Held-Out Perception Accuracy** | General-population (`Typical Brain`) correlation on held-out **MEBeauty 6-race** (`n=527`) and **SCUT-FBP5500** (`n=498`) | `MEBeauty r ≥ 0.58`, `SCUT r ≥ 0.84` |
| **2. Observer-Demographic Alignment** | Out-of-sample MEBeauty per-rater demographic generalization (Female, Male, White/European, East Asian, Black/African, Hispanic/Latino), Valentine/Golby 6-race Visual-Diet diagonal accuracy, and race-invariant Facial Dimorphism accuracy | `Visual-Diet 6/6`, `Dimorphism ≥ 90%`, `28/28 profiles valid` |
| **3. Multi-Photo & Inclusive Consistency** | Within-person stability across angles, lighting, age, and diverse representation (**LFW held-out** `n=147` + **Wikimedia Inclusive** `n=150` spanning disability, LGBTQ+/transgender/non-binary, vitiligo, and age diversity) | `LFW ICC ≥ 0.72`, `Wikimedia Inclusive ICC ≥ 0.72` |
| **4. Demographic Fairness & Nuisance Invariance** | Zero-bias equity under `Typical Brain` across FairFace 6-race test (`n=433`), gender, Fitzpatrick CIE `L*` & `ITA°`, head yaw, and CelebA nuisances (beard, eyeglasses, hat, blur) | `RaceGap ≤ 0.25 SD`, `GenderGap ≤ 0.15 SD`, `|SkinR| ≤ 0.10` |
| **5. Neuroscience & Anthropology Cue Validity** | Skin-tone independence (`ITA°` correlation) of Matts/Fink CIE `L*a*b*` skin homogeneity, Stephen/Perrett carotenoid/oxygenated vitality, Porcheron perceptual facial contrast, and counterfactual observer-aware coaching | Low spurious `ITA°` bias + monotonic counterfactual lifts |
| **6. Local WebAssembly vs Server Parity & Static Gates** | Exact `PFK3` INT8 kernel vs Float64 parity, self-hosted file size limits (`< 35 MB` per file for GitHub Pages), and complete model asset integrity | `Parity r ≥ 0.9995`, max asset `< 35 MB`, zero missing assets |

## Running the Benchmark Suite

Static deployment & schema verification (zero external datasets required):

```bash
python3 perception/benchmarks/evaluate_perception.py
```

Full 6-pillar offline evaluation (when dataset feature cache is present):

```bash
python3 perception/benchmarks/evaluate_perception.py \
  --feature-cache /path/to/feature_cache \
  --output perception/benchmarks/latest_report.json
```

## Privacy Guarantee

`latest_report.json` records **only aggregate benchmark statistics on public academic datasets** (MEBeauty, SCUT-FBP5500, FairFace, CelebA, LFW, Wikimedia Commons, PSA001). Private user uploads are never stored, referenced, or exported into repository artifacts.

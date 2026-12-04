| theta | b_m | scheme | replications | rejections | rate | Wilson 95% CI |
|---:|---:|---|---:|---:|---:|---|
| 0.0 | 0.3 | label | 200 | 45 | 0.225 | [0.173, 0.288] |
| 0.0 | 0.3 | attribute | 200 | 12 | 0.060 | [0.035, 0.102] |
| 0.0 | 1.5 | label | 200 | 43 | 0.215 | [0.164, 0.277] |
| 0.0 | 1.5 | attribute | 200 | 11 | 0.055 | [0.031, 0.096] |
| 0.5 | 0.3 | label | 200 | 200 | 1.000 | [0.981, 1.000] |
| 0.5 | 0.3 | attribute | 200 | 197 | 0.985 | [0.957, 0.995] |
| 0.5 | 1.5 | label | 200 | 200 | 1.000 | [0.981, 1.000] |
| 0.5 | 1.5 | attribute | 200 | 191 | 0.955 | [0.917, 0.976] |
| 1.0 | 0.3 | label | 200 | 200 | 1.000 | [0.981, 1.000] |
| 1.0 | 0.3 | attribute | 200 | 200 | 1.000 | [0.981, 1.000] |
| 1.0 | 1.5 | label | 200 | 200 | 1.000 | [0.981, 1.000] |
| 1.0 | 1.5 | attribute | 200 | 200 | 1.000 | [0.981, 1.000] |
| 2.0 | 0.3 | label | 200 | 200 | 1.000 | [0.981, 1.000] |
| 2.0 | 0.3 | attribute | 200 | 200 | 1.000 | [0.981, 1.000] |
| 2.0 | 1.5 | label | 200 | 200 | 1.000 | [0.981, 1.000] |
| 2.0 | 1.5 | attribute | 200 | 200 | 1.000 | [0.981, 1.000] |

```json
{
  "script": "scripts/calibration_validation.py",
  "generated": "2026-12-02T13:18:13",
  "python": "3.14.9",
  "platform": "Linux-6.18.56-amd64-desktop-rolling-x86_64-with-glibc2.38",
  "numpy": "2.4.6",
  "seed": 2026,
  "replications": 200,
  "permutations": 499,
  "alpha": 0.05,
  "b_m": [
    0.3,
    1.5
  ],
  "b_s": 300.0,
  "cutoff_factor": 3.0,
  "theta_grid": [
    0.0,
    0.5,
    1.0,
    2.0
  ],
  "spatial_pattern": "3km x 3km uniform, A=200 C=200 B_bg=120",
  "conditional_mechanism": "z in [7,10], 150m radius, Poisson(theta), sigma_eps=0.3",
  "schemes": [
    "label (naive, within source type)",
    "attribute (full-point)"
  ],
  "elapsed_sec": 513.0
}
```

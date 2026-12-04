| kernel | cutoff | nnz | mean abs dev | max abs dev | flipped cells |
|---|---:|---:|---:|---:|---:|
| gaussian | 0 | 359400 | 0 | 0 | 0 |
| gaussian | 1.5 | 30472 | 0.004452 | 0.00739 | 0 |
| gaussian | 2 | 52442 | 0.001726 | 0.00309 | 0 |
| gaussian | 3 | 107064 | 0.0002024 | 0.0005865 | 0 |
| gaussian | 4 | 167418 | 4.677e-06 | 1.11e-05 | 0 |
| gaussian | 6 | 270464 | 2.255e-10 | 4.695e-10 | 0 |
| gaussian | 10 | 352002 | 0 | 0 | 0 |
| inverse_distance | 0 | 359400 | 0 | 0 | 0 |
| inverse_distance | 1.5 | 30472 | 0.02376 | 0.03836 | 1 |
| inverse_distance | 2 | 52442 | 0.01993 | 0.0308 | 0 |
| inverse_distance | 3 | 107064 | 0.01575 | 0.02833 | 0 |
| inverse_distance | 4 | 167418 | 0.01262 | 0.02017 | 0 |
| inverse_distance | 6 | 270464 | 0.0064 | 0.01056 | 0 |
| inverse_distance | 10 | 352002 | 0.000559 | 0.001088 | 0 |

```json
{
  "script": "scripts/cutoff_sensitivity.py",
  "generated": "2026-12-02T13:17:04",
  "python": "3.14.9",
  "platform": "Linux-6.18.56-amd64-desktop-rolling-x86_64-with-glibc2.38",
  "numpy": "2.4.6",
  "n": 600,
  "bandwidth": 300.0,
  "cutoffs": [
    1.5,
    2,
    3,
    4,
    6,
    10
  ],
  "attr_bw": 1.0,
  "note": "untruncated = all-pairs with no cutoff; flips counted against CLQ>1, not p-values"
}
```

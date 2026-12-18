"""Four classes when the mutation size cannot exceed 0.03?

A large size smears a lineage's shade within a few generations, so "dark with large mutations"
cannot stay dark. Here the size is capped at 0.03, the two size classes are divided at 0.008, and
the light is that of four_detail.py with a fast swing of 40% and a slow one of 11% (20 lifetimes).

    python3 four_capped.py      # 12 runs in sequence, about two minutes
Exploratory.
"""
import numpy as np

import four_detail
from pilot import sw

four_detail.HIGH, four_detail.CUT = 0.03, 0.008
rows, kept = [], None
for seed in range(12):
    row, k = four_detail.run((.504, .14, seed, seed == 0))
    rows.append(row)
    kept = k or kept
np.savez_compressed("four_capped.npz", **kept)
med = lambda k: float(np.nanmedian([r[k] for r in rows]))
print("12 runs; cap 0.03, classes divided at 0.008")
print("four classes at all 24 dates:", sum(r["four"] for r in rows), "of 12; dates with four classes per run:", sorted(r["dates_both"] for r in rows))
print(f"mean shares: dark small {100*med('dark_small'):.0f}%, light small {100*med('light_small'):.0f}%, dark large {100*med('dark_large'):.0f}%, "
      f"light large {100*med('light_large'):.0f}%; sizes {med('small'):.4f} / {med('large'):.4f}; error {med('error'):.1f} K; "
      f"runs without a skipped update {sum(r['skipped'] == 0 for r in rows)}")
for ph in range(4):
    a, m = kept[f"40+11/{ph}"]
    big = m > .008
    h = lambda x: (np.histogram(x, bins=[0, .2, .4, .6, .8, 1.0001])[0] / max(1, len(x)) * 100).round(0).astype(int)
    print(f"  run 0, phase {ph}: large class {100*big.mean():.0f}%; shades by fifth: large {h(a[big])} (split score {sw.distribution(a[big])[0]:.2f}), small {h(a[~big])} (split score {sw.distribution(a[~big])[0]:.2f})")

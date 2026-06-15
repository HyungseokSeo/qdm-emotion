"""Bootstrap CI for the Spearman correlation between VA distance and
mean off-diagonal coherence magnitude across the six emotion pairs."""

import numpy as np
from scipy.stats import spearmanr

# Six pairs sorted by VA distance, matching Table 3 of the paper
pairs = [
    ("sad-neutral",    0.762, 0.0841),
    ("angry-neutral",  0.922, 0.0870),
    ("happy-neutral",  0.943, 0.0448),
    ("sad-angry",      1.005, 0.0519),
    ("happy-angry",    1.414, 0.0480),
    ("happy-sad",      1.700, 0.0369),
]

va_dist  = np.array([p[1] for p in pairs])
coh      = np.array([p[2] for p in pairs])

# Point estimate
rho, p = spearmanr(va_dist, coh)
print(f"Point estimate: Spearman rho = {rho:+.3f}, p = {p:.3f}")

# Bootstrap
n_boot = 10_000
rng = np.random.default_rng(42)
boot_rhos = []
for _ in range(n_boot):
    idx = rng.integers(0, len(pairs), size=len(pairs))
    if len(np.unique(idx)) < 2:    # need >=2 distinct points for spearman
        continue
    r, _ = spearmanr(va_dist[idx], coh[idx])
    if not np.isnan(r):
        boot_rhos.append(r)

boot_rhos = np.array(boot_rhos)
ci_lo, ci_hi = np.percentile(boot_rhos, [2.5, 97.5])
print(f"Bootstrap n = {len(boot_rhos)} (of {n_boot})")
print(f"95% CI: [{ci_lo:+.3f}, {ci_hi:+.3f}]")

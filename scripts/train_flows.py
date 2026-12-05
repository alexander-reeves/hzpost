"""Fit the density estimates of the released posteriors (data/flows/<name>.*).

The trained flows are part of the release, so users do not need to run this. It takes a few minutes per posterior on
a GPU and longer on a CPU.

    python scripts/train_flows.py                 # all posteriors
    python scripts/train_flows.py baseline        # one
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hzpost import Posterior, available                     # noqa: E402
from hzpost.density import Density                          # noqa: E402
from hzpost.posterior import DATA                           # noqa: E402

for name in sys.argv[1:] or available():
    post = Posterior(name, load_density=False)
    t0 = time.time()
    print(f"{name}: {post.label}, {len(post.A)} samples")
    density = Density.fit(post.samples, post.weights)
    density.save(f"{DATA}/flows/{name}")
    print(f"{name}: {density.k} of {post.samples.shape[1]} components in the flows, {time.time() - t0:.0f} s")

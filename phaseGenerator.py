import numpy as np
from scipy.integrate import simpson
import matplotlib.pyplot as plt

def phaseGenerator(a, b, c, aRnd, bRnd, cRnd, n, N, k, seed=None, type=None, x=None, y=None):
    """Randomly perturbed ellipsoid → phase field Δφ(x,y)=k(n−1)∫dz′ ; aRnd/bRnd/cRnd in µm"""
    rng = np.random.default_rng(seed)
    rnd = (lambda: rng.uniform(-1, 1)) if type else (lambda: np.clip(rng.standard_normal(), -1, 1))
    P = np.array([[rnd() for _ in range(4)] for _ in range(4)])        # random coefficients of ξ
    def xi(u, v):                                                      # angular random field ∈[-1,1]
        return np.clip(sum(P[i, j] * u**i * v**j for i in range(4) for j in range(4 - i)), -1, 1)
    if x is None: x = np.arange(N) + .5 - N / 2
    if y is None: y = np.arange(N) + .5 - N / 2
    X, Y = np.asarray(x, float), np.asarray(y, float)
    X = X[None, :] if X.ndim == 1 else X
    Y = Y[:, None] if Y.ndim == 1 else Y
    # Parametric equations x=(a+aRnd·ξ)u, y=(b+bRnd·ξ)v, z=(c+cRnd·ξ)w, u²+v²+w²=1
    u, v = X / a, Y / b
    for _ in range(3):                                                 # iteratively solve for (u,v)
        s = xi(u, v)
        u, v = X / (a + aRnd * s), Y / (b + bRnd * s)
    return k * (n - 1) * 2 * (c + cRnd * xi(u, v)) * np.sqrt(np.clip(1 - u*u - v*v, 0, None))
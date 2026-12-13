"""Smoothed copy of the data (Sections 8 and 9). Each score is replaced by a
N(z_i, h^2) bump with the same label, which makes the accuracy curve smooth."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ndtr


def silverman_bandwidth(z):
    """Silverman's rule of thumb (h = 0.126 on the reviews)."""
    q75, q25 = np.quantile(z, [0.75, 0.25])
    return 1.06 * min(z.std(), (q75 - q25) / 1.349) * len(z) ** (-1 / 5)


class SmoothPopulation:
    def __init__(self, z, y, h):
        self.z, self.y, self.h = z, y, h

    def sample(self, m, rng):
        """m random reviews with N(0, h^2) noise added to the scores."""
        i = rng.integers(0, len(self.z), size=m)
        return self.z[i] + self.h * rng.standard_normal(m), self.y[i]

    def accuracy(self, cutoffs):
        """Exact accuracy at each cutoff, using P(bump i < k) = Phi((k - z_i)/h).
        Chunks of 256 cutoffs to save memory."""
        cutoffs = np.atleast_1d(cutoffs)
        spam = self.y == -1
        out = np.empty(len(cutoffs))
        for i in range(0, len(cutoffs), 256):
            below = ndtr((cutoffs[i:i + 256, None] - self.z) / self.h)
            out[i:i + 256] = below[:, spam].sum(1) + (1 - below[:, ~spam]).sum(1)
        return out / len(self.z)

    def mass_between(self, lo, hi):
        """P(lo < z <= hi)."""
        return np.mean(ndtr((hi - self.z) / self.h) - ndtr((lo - self.z) / self.h))

    def density(self, k):
        """Density f of the scores at k."""
        u = (k - self.z) / self.h
        return np.mean(np.exp(-u**2 / 2)) / (self.h * np.sqrt(2 * np.pi))

    def curvature(self, k):
        """a = -acc''(k)/2, computed exactly."""
        u = (k - self.z) / self.h
        sign = np.where(self.y == -1, 1, -1)
        dphi = -u * np.exp(-u**2 / 2) / np.sqrt(2 * np.pi)
        return -np.sum(sign * dphi) / (len(self.z) * self.h**2) / 2

    def curve(self):
        """Accuracy on 4001 cutoffs between the 0.5% and 99.5% quantiles."""
        lo, hi = np.quantile(self.z, [0.005, 0.995])
        grid = np.linspace(lo, hi, 4001)
        return grid, self.accuracy(grid)

    def best(self, grid, acc):
        """k* and OPT. Best grid point, refined with minimize_scalar."""
        i = np.argmax(acc)
        bounds = (grid[max(i - 2, 0)], grid[min(i + 2, len(grid) - 1)])
        res = minimize_scalar(lambda k: -self.accuracy(k)[0], bounds=bounds,
                              method="bounded", options={"xatol": 1e-10})
        return res.x, -res.fun

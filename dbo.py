"""Simplified Dung Beetle Optimizer (minimises fitness)."""
import numpy as np

def dbo(fitness, dim, low=0.5, high=1.5, pop=10, iters=50, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.uniform(low, high, (pop, dim))
    X[0] = 1.0                      # keep the unchanged trained weights as a candidate
    prev = X.copy()
    best = X.copy()
    score = np.array([fitness(x) for x in X])
    for t in range(iters):
        g = best[score.argmin()].copy()
        worst = X[np.argmax([fitness(x) for x in X])].copy()
        r = 1 - t / iters
        old = X.copy()
        for i in range(pop):
            group = i % 4
            if group == 0:          # ball rolling
                a = rng.choice([-1, 1])
                new = X[i] + 0.1 * a * prev[i] * 0.1 + 0.3 * np.abs(X[i] - worst)
            elif group == 1:        # brood ball (region shrinks over time)
                lo, hi = np.clip(g * (1 - r), low, high), np.clip(g * (1 + r), low, high)
                new = g + rng.random(dim) * (X[i] - lo) + rng.random(dim) * (X[i] - hi)
            elif group == 2:        # small beetle foraging
                new = X[i] + rng.normal() * (X[i] - g * (1 - r)) + rng.random(dim) * (X[i] - g * (1 + r))
            else:                   # thief
                new = g + 0.5 * rng.normal(size=dim) * (np.abs(X[i] - g) + np.abs(X[i] - best[i]))
            X[i] = np.clip(new, low, high)
            s = fitness(X[i])
            if s < score[i]:
                best[i], score[i] = X[i].copy(), s
        prev = old
    return best[score.argmin()]

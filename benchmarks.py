import numpy as np


# ==========================================
# 1. Functions & Bounds
# ==========================================
def sphere(x):
    return float(np.sum(x ** 2))


def rastrigin(x):
    d = len(x)
    return float(10 * d + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)))


def ackley(x):
    d = len(x)
    sum1 = np.sum(x ** 2)
    sum2 = np.sum(np.cos(2 * np.pi * x))
    term1 = -20.0 * np.exp(-0.2 * np.sqrt(sum1 / d))
    term2 = -np.exp(sum2 / d)
    return float(term1 + term2 + 20.0 + np.e)


def griewank(x):
    sum_part = np.sum(x ** 2) / 4000.0
    indices = np.arange(1, len(x) + 1)
    prod_part = np.prod(np.cos(x / np.sqrt(indices)))
    return float(sum_part - prod_part + 1.0)


def rosenbrock(x):
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


BENCHMARKS = {
    "Sphere": {"func": sphere, "bounds": (-5.12, 5.12)},
    "Rastrigin": {"func": rastrigin, "bounds": (-5.12, 5.12)},
    "Ackley": {"func": ackley, "bounds": (-32.768, 32.768)},
    "Griewank": {"func": griewank, "bounds": (-600.0, 600.0)},
    "Rosenbrock": {"func": rosenbrock, "bounds": (-5.0, 10.0)},
}


def clip_to_bounds(ind, low, high):
    return np.clip(ind, low, high)
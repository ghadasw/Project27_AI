import time
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
#   my functions
# ==========================================


def sphere(x):
    return np.sum(x**2)


def rastrigin(x):
    A = 10
    n = len(x)
    return A * n + np.sum(x**2 - A * np.cos(2 * np.pi * x))


def ackley(x):
    n = len(x)
    sum1 = np.sum(x**2)
    sum2 = np.sum(np.cos(2 * np.pi * x))
    return (
        -20 * np.exp(-0.2 * np.sqrt(sum1 / n))
        - np.exp(sum2 / n)
        + 20
        + np.exp(1)
    )


def griewank(x):
    sum_part = np.sum(x**2) / 4000
    prod_part = np.prod(np.cos(x / np.sqrt(np.arange(1, len(x) + 1))))
    return sum_part - prod_part + 1


def rosenbrock(x):
    return np.sum(100.0 * (x[1:] - x[:-1] ** 2.0) ** 2.0 + (1 - x[:-1]) ** 2.0)


functions = {
    "Sphere": (sphere, [-5.12, 5.12]),
    "Rastrigin": (rastrigin, [-5.12, 5.12]),
    "Ackley": (ackley, [-32.768, 32.768]),
    "Griewank": (griewank, [-600, 600]),
    "Rosenbrock": (rosenbrock, [-5, 10]),
}


# ==========================================
# (Local Search) ->Memetic (MA) 
# ==========================================
def local_search(func, individual, bounds, step_size=0.05, steps=8):
    best_sol = np.copy(individual)
    best_val = func(best_sol)

    for _ in range(steps):
        candidate = best_sol + np.random.uniform(
            -step_size, step_size, size=best_sol.shape
        )
        candidate = np.clip(candidate, bounds[0], bounds[1])
        candidate_val = func(candidate)

        if candidate_val < best_val:
            best_sol = candidate
            best_val = candidate_val

    return best_sol


# ==========================================
# algorizm (GA if use_ma=False ،  MA if use_ma=True)
# ==========================================
def run_algorithm(
    func,
    bounds,
    dim=5,
    pop_size=40,
    generations=60,
    mutation_rate=0.1,
    use_ma=False,
):
    # (1) (Initial Population)
    population = np.random.uniform(bounds[0], bounds[1], (pop_size, dim))

    best_overall_val = float("inf")
    best_overall_gen = 0
    history = []

    for gen in range(1, generations + 1):
        # (2) (Evaluation)
        scores = np.array([func(ind) for ind in population])

        gen_best_idx = np.argmin(scores)
        gen_best_val = scores[gen_best_idx]

        # best value
        if gen_best_val < best_overall_val:
            best_overall_val = gen_best_val
            best_overall_gen = gen

        history.append(best_overall_val)

        # (3) Elitism
        next_gen = [population[gen_best_idx]]

        while len(next_gen) < pop_size:
            # (4) Selection
            i1, i2 = np.random.choice(pop_size, 2, replace=False)
            parent1 = population[i1] if scores[i1] < scores[i2] else population[i2]

            i3, i4 = np.random.choice(pop_size, 2, replace=False)
            parent2 = population[i3] if scores[i3] < scores[i4] else population[i4]

            # (5) Crossover 
            alpha = np.random.rand()
            child = alpha * parent1 + (1 - alpha) * parent2

            # (6) Mutation 
            if np.random.rand() < mutation_rate:
                child = child + np.random.normal(0, 0.2, size=dim)
                child = np.clip(child, bounds[0], bounds[1])

            # (7) Local Search 
            if use_ma:
                child = local_search(func, child, bounds)

            next_gen.append(child)

        population = np.array(next_gen)

    return best_overall_val, best_overall_gen, history


# ==========================================
# run and print
# ==========================================
print("=" * 78)
print(
    f"{'Function':<12} | {'Alg':<4} | {'Best Value':<14} | {'Best Gen':<10} | {'Time (s)':<10}"
)
print("=" * 78)

plt.figure(figsize=(15, 8))

for idx, (name, (func, bounds)) in enumerate(functions.items(), 1):
    # run GA
    t0 = time.time()
    ga_val, ga_gen, ga_hist = run_algorithm(func, bounds, use_ma=False)
    ga_time = time.time() - t0

    # run MA
    t0 = time.time()
    ma_val, ma_gen, ma_hist = run_algorithm(func, bounds, use_ma=True)
    ma_time = time.time() - t0

    print(
        f"{name:<12} | {'GA':<4} | {ga_val:<14.6f} | {ga_gen:<10} | {ga_time:<10.4f}"
    )
    print(
        f"{'':<12} | {'MA':<4} | {ma_val:<14.6f} | {ma_gen:<10} | {ma_time:<10.4f}"
    )
    print("-" * 78)

    plt.subplot(2, 3, idx)
    plt.plot(ga_hist, label="GA", linestyle="--", color="blue")
    plt.plot(ma_hist, label="MA", color="red")
    plt.title(f"{name} Function")
    plt.xlabel("Generation")
    plt.ylabel("Best Value")
    plt.yscale("log")
    plt.legend()
    plt.grid(True)

plt.tight_layout()
plt.savefig("results_comparison.png", dpi=300)
print("\nSaved chart: results_comparison.png")
plt.show()
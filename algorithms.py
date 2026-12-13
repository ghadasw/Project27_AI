import time
import numpy as np
from benchmarks import clip_to_bounds


# ==========================================
# 2. Evolutionary & Memetic Operators
# ==========================================
def tournament_selection(pop, fitness, k=3, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    idx = rng.integers(0, len(pop), size=k)
    best_local = idx[np.argmin(fitness[idx])]
    return pop[best_local].copy()


def arithmetic_crossover(parent1, parent2, alpha=0.5, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    w = rng.uniform(0.0, 1.0, size=parent1.shape) * alpha + (1.0 - alpha) * 0.5
    child1 = w * parent1 + (1.0 - w) * parent2
    child2 = (1.0 - w) * parent1 + w * parent2
    return child1, child2


def gaussian_mutation(ind, low, high, sigma_ratio=0.05, mut_prob=0.2, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    mutated = ind.copy()
    span = high - low
    sigma = sigma_ratio * span
    mask = rng.random(size=ind.shape) < mut_prob
    mutated[mask] += rng.normal(0.0, sigma, size=np.sum(mask))
    return clip_to_bounds(mutated, low, high)


def local_search(ind, func, low, high, step_ratio=0.01, steps=8, rng=None):
    if rng is None:
        rng = np.random.default_rng()

    best_sol = ind.copy()
    best_val = func(best_sol)
    span = high - low
    step_size = step_ratio * span

    for _ in range(steps):
        candidate = best_sol + rng.normal(0.0, step_size, size=best_sol.shape)
        candidate = clip_to_bounds(candidate, low, high)
        cand_val = func(candidate)
        if cand_val < best_val:
            best_sol = candidate
            best_val = cand_val

    return best_sol, best_val


# ==========================================
# 3. GA & MA Single Run
# ==========================================
def run_single_algorithm(
    func,
    bounds,
    use_local_search=False,
    dim=10,
    pop_size=40,
    generations=80,
    cx_prob=0.8,
    mut_prob=0.2,
    elitism=2,
    ls_top_k=5,
    step_ratio=0.01,
    ls_steps=8,
    seed=None,
):
    rng = np.random.default_rng(seed)
    low, high = bounds
    start_time = time.perf_counter()

    # 1. Initialization
    pop = rng.uniform(low, high, size=(pop_size, dim))
    fitness = np.array([func(ind) for ind in pop])

    best_idx = int(np.argmin(fitness))
    best_overall_sol = pop[best_idx].copy()
    best_overall_val = float(fitness[best_idx])
    best_overall_gen = 0
    history = [best_overall_val]

    for gen in range(1, generations + 1):
        # 2. Elitism
        elite_indices = np.argsort(fitness)[:elitism]
        next_pop = [pop[i].copy() for i in elite_indices]

        # 3. Selection, Crossover & Mutation
        while len(next_pop) < pop_size:
            p1 = tournament_selection(pop, fitness, k=3, rng=rng)
            p2 = tournament_selection(pop, fitness, k=3, rng=rng)

            if rng.random() < cx_prob:
                c1, c2 = arithmetic_crossover(p1, p2, rng=rng)
            else:
                c1, c2 = p1.copy(), p2.copy()

            c1 = gaussian_mutation(c1, low, high, mut_prob=mut_prob, rng=rng)
            next_pop.append(c1)

            if len(next_pop) < pop_size:
                c2 = gaussian_mutation(c2, low, high, mut_prob=mut_prob, rng=rng)
                next_pop.append(c2)

        pop = np.array(next_pop[:pop_size])

        # 4. Local Search (only in MA)
        if use_local_search:
            temp_fitness = np.array([func(ind) for ind in pop])
            top_indices = np.argsort(temp_fitness)[:ls_top_k]
            for idx in top_indices:
                refined_sol, _ = local_search(
                    pop[idx],
                    func,
                    low,
                    high,
                    step_ratio=step_ratio,
                    steps=ls_steps,
                    rng=rng,
                )
                pop[idx] = refined_sol

        fitness = np.array([func(ind) for ind in pop])
        gen_best_idx = int(np.argmin(fitness))
        gen_best_val = float(fitness[gen_best_idx])

        if gen_best_val < best_overall_val:
            best_overall_val = gen_best_val
            best_overall_sol = pop[gen_best_idx].copy()
            best_overall_gen = gen

        history.append(best_overall_val)

    final_fitness = np.array([func(ind) for ind in pop])
    final_best_idx = int(np.argmin(final_fitness))
    final_best_val = float(final_fitness[final_best_idx])
    if final_best_val < best_overall_val:
        best_overall_val = final_best_val
        best_overall_sol = pop[final_best_idx].copy()
        best_overall_gen = generations
        history[-1] = best_overall_val

    elapsed = time.perf_counter() - start_time
    return {
        "best_val": best_overall_val,
        "best_sol": best_overall_sol,
        "best_gen": best_overall_gen,
        "time": elapsed,
        "history": np.array(history),
    }
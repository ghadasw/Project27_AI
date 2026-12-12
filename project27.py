import os
import time
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import matplotlib.pyplot as plt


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


# ==========================================
# 2. Evolutionary & Memetic Operators
# ==========================================
def clip_to_bounds(ind, low, high):
    return np.clip(ind, low, high)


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


# ==========================================
# 4. Experiment Runner, Table & Plots
# ==========================================
def run_experiments(
    selected_functions=None,
    n_runs=15,
    dim=10,
    pop_size=40,
    generations=80,
    base_seed=42,
):
    if selected_functions is None or len(selected_functions) == 0:
        func_items = list(BENCHMARKS.items())
    else:
        func_items = [(k, BENCHMARKS[k]) for k in selected_functions if k in BENCHMARKS]

    summary_rows = []
    curves_data = {}

    for name, cfg in func_items:
        func = cfg["func"]
        bounds = cfg["bounds"]

        ga_bests, ga_gens, ga_times, ga_histories = [], [], [], []
        ma_bests, ma_gens, ma_times, ma_histories = [], [], [], []

        for r in range(n_runs):
            run_seed = base_seed + r * 100

            ga_res = run_single_algorithm(
                func=func,
                bounds=bounds,
                use_local_search=False,
                dim=dim,
                pop_size=pop_size,
                generations=generations,
                seed=run_seed + 1,
            )
            ma_res = run_single_algorithm(
                func=func,
                bounds=bounds,
                use_local_search=True,
                dim=dim,
                pop_size=pop_size,
                generations=generations,
                step_ratio=0.01,
                ls_steps=8,
                seed=run_seed + 2,
            )

            ga_bests.append(ga_res["best_val"])
            ga_gens.append(ga_res["best_gen"])
            ga_times.append(ga_res["time"])
            ga_histories.append(ga_res["history"])

            ma_bests.append(ma_res["best_val"])
            ma_gens.append(ma_res["best_gen"])
            ma_times.append(ma_res["time"])
            ma_histories.append(ma_res["history"])

        ga_bests = np.array(ga_bests)
        ma_bests = np.array(ma_bests)

        summary_rows.append({
            "Function": name,
            "GA Best": float(np.min(ga_bests)),
            "GA Mean": float(np.mean(ga_bests)),
            "GA Std": float(np.std(ga_bests)),
            "GA Avg Gen": float(np.mean(ga_gens)),
            "GA Avg Time (s)": float(np.mean(ga_times)),
            "MA Best": float(np.min(ma_bests)),
            "MA Mean": float(np.mean(ma_bests)),
            "MA Std": float(np.std(ma_bests)),
            "MA Avg Gen": float(np.mean(ma_gens)),
            "MA Avg Time (s)": float(np.mean(ma_times)),
        })

        curves_data[name] = {
            "ga_mean_curve": np.mean(ga_histories, axis=0),
            "ma_mean_curve": np.mean(ma_histories, axis=0),
        }

    return summary_rows, curves_data


def format_summary_table(rows, n_runs):
    lines = []
    lines.append(f"\n=== Comparison Summary ({n_runs} Runs per Algorithm) ===")
    header = (
        f"{'Function':<11} | "
        f"{'GA Best':<10} | {'GA Mean':<10} | {'GA Std':<10} | {'GA Time':<8} | "
        f"{'MA Best':<10} | {'MA Mean':<10} | {'MA Std':<10} | {'MA Time':<8}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    for r in rows:
        lines.append(
            f"{r['Function']:<11} | "
            f"{r['GA Best']:<10.3e} | {r['GA Mean']:<10.3e} | {r['GA Std']:<10.3e} | {r['GA Avg Time (s)']:<8.3f} | "
            f"{r['MA Best']:<10.3e} | {r['MA Mean']:<10.3e} | {r['MA Std']:<10.3e} | {r['MA Avg Time (s)']:<8.3f}"
        )
    return "\n".join(lines)


def save_and_show_plots(
    curves_data,
    n_runs,
    combined_path="results_comparison.png",
    separate_dir="plots",
    show_combined=True,
    show_separate=False,
):
    saved_separate = []

    if show_separate:
        os.makedirs(separate_dir, exist_ok=True)
        for name, data in curves_data.items():
            ga_curve = data["ga_mean_curve"]
            ma_curve = data["ma_mean_curve"]

            fig, ax = plt.subplots(figsize=(7, 4.5))
            ax.plot(ga_curve, label="GA (Mean Best Fitness)", linewidth=2)
            ax.plot(ma_curve, label="MA (Mean Best Fitness)", linewidth=2)
            ax.set_title(f"{name} - GA vs. MA Convergence ({n_runs} Runs)")
            ax.set_xlabel("Generation")
            ax.set_ylabel("Best Fitness (Log Scale)")
            ax.set_yscale("log")
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend()

            single_path = os.path.join(separate_dir, f"{name.lower()}_convergence.png")
            plt.tight_layout()
            plt.savefig(single_path, dpi=200)
            saved_separate.append(single_path)

    func_names = list(curves_data.keys())
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for idx, name in enumerate(func_names):
        if idx >= len(axes):
            break
        ax = axes[idx]
        ga_curve = curves_data[name]["ga_mean_curve"]
        ma_curve = curves_data[name]["ma_mean_curve"]

        ax.plot(ga_curve, label="GA (Mean)", linewidth=2)
        ax.plot(ma_curve, label="MA (Mean)", linewidth=2)
        ax.set_title(f"{name} ({n_runs} Runs Avg)")
        ax.set_xlabel("Generation")
        ax.set_ylabel("Best Fitness (Log Scale)")
        ax.set_yscale("log")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend()

    for idx in range(len(func_names), len(axes)):
        axes[idx].axis("off")

    plt.tight_layout()
    plt.savefig(combined_path, dpi=200)

    if not show_combined:
        plt.close(fig)

    if show_combined or show_separate:
        plt.show()

    return combined_path, saved_separate


# ==========================================
# 5. Simple GUI for Inputs & Outputs
# ==========================================
def launch_gui():
    root = tk.Tk()
    root.title("GA vs. MA Benchmark Optimizer (Project 27)")
    root.geometry("780x630")

    input_frame = ttk.LabelFrame(root, text="Experiment Inputs", padding=10)
    input_frame.pack(fill="x", padx=12, pady=8)

    ttk.Label(input_frame, text="Benchmark:").grid(row=0, column=0, padx=5, pady=4, sticky="w")
    func_choices = ["All Functions"] + list(BENCHMARKS.keys())
    func_var = tk.StringVar(value="All Functions")
    ttk.Combobox(input_frame, textvariable=func_var, values=func_choices, state="readonly", width=16).grid(
        row=0, column=1, padx=5, pady=4
    )

    ttk.Label(input_frame, text="Runs:").grid(row=0, column=2, padx=5, pady=4, sticky="w")
    runs_var = tk.StringVar(value="15")
    ttk.Entry(input_frame, textvariable=runs_var, width=8).grid(row=0, column=3, padx=5, pady=4)

    ttk.Label(input_frame, text="Dimensions:").grid(row=0, column=4, padx=5, pady=4, sticky="w")
    dim_var = tk.StringVar(value="10")
    ttk.Entry(input_frame, textvariable=dim_var, width=8).grid(row=0, column=5, padx=5, pady=4)

    ttk.Label(input_frame, text="Pop Size:").grid(row=1, column=0, padx=5, pady=4, sticky="w")
    pop_var = tk.StringVar(value="40")
    ttk.Entry(input_frame, textvariable=pop_var, width=10).grid(row=1, column=1, padx=5, pady=4)

    ttk.Label(input_frame, text="Generations:").grid(row=1, column=2, padx=5, pady=4, sticky="w")
    gen_var = tk.StringVar(value="80")
    ttk.Entry(input_frame, textvariable=gen_var, width=8).grid(row=1, column=3, padx=5, pady=4)

    show_combined_var = tk.BooleanVar(value=True)
    ttk.Checkbutton(input_frame, text="Show Combined Plot", variable=show_combined_var).grid(
        row=1, column=4, padx=5, pady=4, sticky="w"
    )

    show_sep_var = tk.BooleanVar(value=False)
    ttk.Checkbutton(input_frame, text="Show Separate Plots", variable=show_sep_var).grid(
        row=1, column=5, padx=5, pady=4, sticky="w"
    )

    output_frame = ttk.LabelFrame(root, text="Outputs & Summary Table", padding=10)
    output_frame.pack(fill="both", expand=True, padx=12, pady=6)

    output_text = tk.Text(output_frame, wrap="none", font=("Consolas", 9), height=20)
    output_text.pack(fill="both", expand=True)

    status_var = tk.StringVar(value="Ready.")
    ttk.Label(root, textvariable=status_var, padding=(12, 4)).pack(fill="x")

    def on_run():
        try:
            n_runs = int(runs_var.get())
            dim = int(dim_var.get())
            pop_size = int(pop_var.get())
            generations = int(gen_var.get())
            if n_runs <= 0 or dim <= 0 or pop_size <= 0 or generations <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Invalid Input",
                "Please enter positive integers for Runs, Dimensions, Pop Size, and Generations.",
            )
            return

        selected = None if func_var.get() == "All Functions" else [func_var.get()]
        status_var.set("Running experiments... please wait.")
        root.update()

        rows, curves = run_experiments(
            selected_functions=selected,
            n_runs=n_runs,
            dim=dim,
            pop_size=pop_size,
            generations=generations,
            base_seed=42,
        )

        table_str = format_summary_table(rows, n_runs)

        output_text.delete("1.0", tk.END)
        output_text.insert(tk.END, table_str + "\n\n")
        output_text.insert(tk.END, "Combined plot saved to: results_comparison.png\n")
        status_var.set("Done! Table ready, opening plot...")
        root.update()

        combined_path, sep_paths = save_and_show_plots(
            curves,
            n_runs,
            combined_path="results_comparison.png",
            separate_dir="plots",
            show_combined=show_combined_var.get(),
            show_separate=show_sep_var.get(),
        )

        if show_sep_var.get():
            output_text.insert(tk.END, f"Separate plots saved & shown: {len(sep_paths)} files in plots/\n")
        status_var.set("Done! Results and plots updated.")

    ttk.Button(input_frame, text="Run GA vs. MA", command=on_run).grid(
        row=2, column=0, columnspan=6, pady=8
    )

    root.mainloop()


if __name__ == "__main__":
    launch_gui()
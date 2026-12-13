import os
import numpy as np
import matplotlib.pyplot as plt
from benchmarks import BENCHMARKS
from algorithms import run_single_algorithm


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
                seed=run_seed,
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
                seed=run_seed,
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
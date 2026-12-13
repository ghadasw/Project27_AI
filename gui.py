import tkinter as tk
from tkinter import ttk, messagebox
from benchmarks import BENCHMARKS
from experiments import run_experiments, format_summary_table, save_and_show_plots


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
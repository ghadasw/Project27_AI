# Project 27: Function Optimisation using GA and MA

A concise Python implementation comparing **Genetic Algorithm (GA)** and **Memetic Algorithm (MA)** (GA combined with local search) across standard benchmark optimisation functions.

## What Was Implemented
* **Benchmark Functions:** Implemented five standard test functions (`Sphere`, `Rastrigin`, `Ackley`, `Griewank`, and `Rosenbrock`) with their respective search bounds.
* **GA & MA Pipeline:** Built population initialisation, fitness/objective evaluation, tournament selection, arithmetic crossover, Gaussian mutation, elitism, and local search refinement for **MA**.
* **Evaluation & Visualisation:** Tracked best value, generation of best improvement, and execution time, generating a comparison plot saved as `results_comparison.png`.

## How to Run
```bash
pip install numpy matplotlib contourpy cycler
python project27.py
```

## Outputs
* Console comparison table of **GA** vs. **MA** (`Best Value`, `Best Gen`, and `Time (s)`).
* Convergence chart saved to `results_comparison.png`.

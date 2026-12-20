# TestSQRLab

Research notebooks for **quantum Cramér-Rao bounds of squeezed Fock states under decoherence** in a trapped ⁴⁰Ca⁺ ion (Scalable Quantum Research Lab, University of Washington; with Prof. Sara Mouradian). Each notebook is dated (MMDD) and produces the figures for one step of the work. They use the [SQRLab.jl](https://github.com/park2003/SQRLab) package, built on IonSim.jl and QuantumOptics.jl.

> The newest notebooks and plots (November 2026) are on the [`linux` branch](https://github.com/park2003/TestSQRLab/tree/linux). Project overview: [park2003.github.io](https://park2003.github.io).

## Results

**Which Fock state to prepare, at each noise level.** With weak noise the highest Fock state wins. As dephasing grows the best state falls to |1⟩ or the vacuum, and at strong dephasing the higher Fock states come back, because the dephased drive acts as a hot bath of strength Γβ = 4β²/Γφt that switches off as dephasing grows.

<p align="center"><img src="https://raw.githubusercontent.com/park2003/TestSQRLab/linux/plots/1121/dephasing_P7_phase_diagram_wigner.png" width="860" alt="Best Fock state over dephasing and heating, with Wigner snapshots at three marked points"></p>

**Squeezing helps only at weak dephasing:** up to 6.4 dB at Γφt ~ 10⁻³–10⁻², under 1 dB near 0.1, and nothing beyond about 1.

<p align="center"><img src="https://raw.githubusercontent.com/park2003/TestSQRLab/linux/plots/1121/squeezed_C_gain_and_rstar.png" width="860" alt="Gain from squeezing over the best plain Fock state, and the best squeezing and Fock number"></p>

**Checks.** Every closed form is reproduced by two independent simulations, a full Lindblad master equation and a stepwise splitting engine, to under 1 %. Raising the Fock cutoff from 61 to 91, doubling the time steps and widening the readout grid changed the best state at none of 84 test points. A separate Python cross-check lives in [`crosscheck_python/`](https://github.com/park2003/TestSQRLab/tree/linux/crosscheck_python).

| Notebook | What it shows |
|---|---|
| [`1113_unified_qcrb`](https://github.com/park2003/TestSQRLab/blob/linux/1113_unified_qcrb.ipynb) | Closed forms and the simulation engine in one place; heatmaps of the best state |
| [`1120_ionsim_check`](https://github.com/park2003/TestSQRLab/blob/linux/1120_ionsim_check.ipynb) | IonSim.jl check of the effective model |
| [`1121_dephasing_reentrance`](https://github.com/park2003/TestSQRLab/blob/linux/1121_dephasing_reentrance.ipynb) | Why higher Fock states return at strong dephasing; convergence and master-equation checks |
| [`1121_squeezed_atlas`](https://github.com/park2003/TestSQRLab/blob/linux/1121_squeezed_atlas.ipynb) | Best squeezed Fock state over heating × dephasing, and what squeezing adds |
| [`1122_weak_dephasing_wigner`](https://github.com/park2003/TestSQRLab/blob/linux/1122_weak_dephasing_wigner.ipynb) | Wigner functions of one- and two-phonon states under weak dephasing |

## Setup

### 1. Setup & Linking the Development Package

Because SQRLab is a local package in development, you cannot simply Pkg.add("SQRLab"). You must link it via your local file system using development mode.

Activating the Environment

    1. Open your terminal in the TestSQRLab folder.

    2. Open the Julia REPL by typing julia.

    3. Press ] to enter the Package Manager (pkg>).

    4. Run activate . to activate the TestSQRLab environment.

Linking SQRLab

While still in the Package Manager (pkg>), run:

``` 
dev "C:/Users/WHERE_YOU_IMPORT_PACKAGE/SQRLab"  # Adjust path as necessary
```


### 2. The Revise.jl Workflow (Crucial)

If you modify source code inside the SQRLab repository, Jupyter Notebooks will not see the changes unless you restart the kernel. To fix this, always use Revise.jl.

At the top of your Jupyter Notebooks, run this block:

using Revise   # MUST be imported first!
using SQRLab
using PyPlot   # Or your preferred plotting library


Now, whenever you save a file in SQRLab (like Pulse.jl), your notebook will instantly use the updated code without requiring a kernel restart.

### 3. Running Simulations & Plotting

When plotting, pay close attention to the time steps. QuantumOptics and IonSim generally use standard SI units, but SQRLab scales times to microseconds (1e-6) internally for convenience.

Example: Running a fast Ramsey Sweep

Notice how we use Ref here to avoid a 10-hour compilation time!

```
using Revise
using SQRLab
using PyPlot

# 1. Setup Chamber
chamber = SQRLab.Trap.create_standard_chamber()

# 2. Define the sweep parameters
wait_times = 4.0:0.1:20.0  # Sweep from 4us to 20us
current_wait = Ref(wait_times[1])

# 3. Compile the Hamiltonian ONCE using the dynamic pointer
h = SQRLab.Pulse.pulse_dynamic(chamber, current_wait, 4e-6)

# 4. Run the loop
populations = Float64[]

for w in wait_times
    current_wait[] = w  # Update the pointer instantly
    
    # Run simulation. tspan must reach 'w'.
    tout, pop_e = SQRLab.Simulation.run_simulation_hamiltonian(chamber, h, 0:0.1:w)
    
    # Save the ground state population (1 - Excited)
    push!(populations, 1.0 - real(pop_e[end]))
end

# 5. Plotting
figure(figsize=(10, 6))
plot(wait_times, populations, label="Ground State", color="C0", linewidth=2)
xlabel("Wait Time (μs)")
ylabel("Population")
title("Ramsey Fringes")
ylim(0, 1.05)
grid(true, linestyle="--")
legend()
display(gcf())
```

### Plotting Rules to Remember:

1. Arrays vs Numbers: run_simulation_hamiltonian returns a full array of populations over time. If you are doing a sweep, only grab the last element (pop[end]).

2. Real Numbers: The solver returns complex floats (ComplexF64). Always use real(pop[end]) before plotting to satisfy the plotting libraries.

3. Time Vector matches Pulse: Ensure your run_simulation_hamiltonian time vector (0:0.1:w) reaches exactly to the end of your scheduled sequence, or your pulses will fall out of bounds.
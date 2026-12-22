# Flow matching from scratch

Working through MIT 6.S184 (*Generative AI with Stochastic Differential Equations*, Holderrieth & Erives) by implementing it.
Everything here is small enough to check by hand: the first script is flow matching on a dataset of **two numbers**, with every quantity printed.

## `toy_flow.py`

Dataset: p_data puts probability ½ on z = −2 and ½ on z = 4.
Path: α_t = t, β_t = 1 − t, so p_t(x|z) = N(t·z, (1−t)²) and the conditional arrow is u_t(x|z) = (z − x)/(1 − t).

| part | what it does | section of the notes |
|---|---|---|
| 1 | computes the marginal vector field exactly on a grid: p_t(x\|z), p_t(x), the posterior weights, the conditional arrows, their weighted average | 3.1, 3.2, eq. 13 and 18 |
| 2 | samples by Euler (Algorithm 1) with the **exact** marginal arrow; checks the cloud against the theory at t = 0.25, 0.5, 0.9; lands on {−2, 4} | Theorem 9, Algorithm 1 |
| 3 | trains a 2-in-1-out MLP with the conditional flow matching loss (Algorithm 3), whose targets are only ever z − ε; compares the learned arrows to Part 1's exact ones; samples with the network | 3.3, Theorem 12, Algorithm 3 |

```bash
pip install numpy torch
python toy_flow.py                                   # ~10 s on CPU, output in toy_flow_output.txt
python toy_flow.py --hidden 128 --iters 20000 --lr 1e-3   # sharper learned spikes, toy_flow_output_sharp.txt
python toy_flow.py --data -2 1 4                     # three data points
python toy_flow.py --steps 4                         # fewer Euler steps
python toy_flow.py --clamp_t 0.99                    # train and sample on t in [0, 0.99]
```

### Three things the output shows that prose can't

1. **The loss never reaches zero, and shouldn't.** L_CFM plateaus near 3. At locations where the two data points are equally plausible, half the targets say +5 and half say −3; the best any function of (x, t) can output is their mean, leaving an irreducible squared error. That residual is the constant C in Theorem 12 (L_FM = L_CFM + C).

2. **The network is only right where the data lives.** At t = 0.9 and x = 0.25 the exact arrow is −22.5 and the network says about −6. No training example ever lands there (p_t(x) ≈ 0), and no sampled point ever visits there either, so it doesn't matter. The model is trained on p_t and evaluated on p_t and owes nothing elsewhere.

3. **Few Euler steps are enough here, and why.** With the exact arrows, 4 steps already land exactly on the data; 1 step collapses everything onto the dataset mean (+1). Once the posterior commits to one data point, the arrow is a constant straight line to it and Euler is exact regardless of step size; error only accumulates while the posterior is mixed. Images keep the posterior mixed for much longer, which is why image models need ~50 steps and action models get away with ~10.

With the default small network (64 hidden, 4k iterations) the learned sampler's spikes are centred on the data (means −1.98 and 3.99) but have spread 0.12; with `--hidden 128 --iters 20000 --lr 1e-3` the spread drops to 0.035. Clamping t away from 1 did **not** help here; the blur was under-training, not the late-time blow-up. (First guess was wrong, the measurement settled it.)

## `blog/`

The write-up, *Flow matching on a dataset of two numbers*, is published on Substack: https://vaishnavikhindkar.substack.com/p/an-interesting-toy-flow-matching. This folder has the source as Markdown, as HTML with the interactive Euler-steps widget embedded inline, and as PDF. `blog/figs/` has the four figures and the GIF, all generated from `toy_flow.py`'s functions.

## `viz/euler_steps.html`

A standalone page (no dependencies) showing the exact marginal arrow field as gray ticks over (x, t), twelve Euler trajectories for a selectable number of steps (1 to 40), and a step-by-step table for one traced point: position, posterior weight, arrow, move = h·arrow, new position. Open it in a browser, or view it live at https://vaishnvi.github.io/flow-matching-from-scratch/viz/euler_steps.html.

## Notes

The course: https://diffusion.csail.mit.edu/ (lecture notes, recordings, labs). This repo is my own implementation while reading; the labs are the course's reference code and the natural next step (Lab 3 does MNIST with a U-Net and classifier-free guidance).

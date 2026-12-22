"""
toy_flow.py  --  flow matching on a dataset of two numbers, every number printed.

Dataset:  p_data puts probability 1/2 on z = -2 and 1/2 on z = 4.
Schedule: alpha_t = t, beta_t = 1 - t   (the CondOT path from Example 13)
          so the conditional path is  p_t(x|z) = N(t*z, (1-t)^2)
          and the conditional arrow is u_t(x|z) = (z - x)/(1 - t)     (Example 10, eq. 20)

Part 1: the five ingredients of the marginal arrow (eq. 18), computed exactly on a grid.
Part 2: sample by Euler (Algorithm 1) using the EXACT marginal arrow -> should land on {-2, 4}.
Part 3: train a tiny MLP with the conditional flow matching loss (Algorithm 3),
        compare its arrows to the exact marginal arrows, then sample with it.

Run:  python toy_flow.py
"""
import math
import argparse
import numpy as np
import torch
import torch.nn as nn

parser = argparse.ArgumentParser()
parser.add_argument("--data", type=float, nargs="+", default=[-2.0, 4.0],
                    help="the data points, e.g. --data -2 1 4 (equal weights)")
parser.add_argument("--clamp_t", type=float, default=1.0,
                    help="train with t ~ Unif[0, clamp_t]; try 0.99 to remove the late-time blow-up")
parser.add_argument("--steps", type=int, default=40, help="Euler steps when sampling")
parser.add_argument("--hidden", type=int, default=64, help="MLP width (try 128 for sharper spikes)")
parser.add_argument("--iters", type=int, default=4000, help="training iterations (try 20000 for sharper spikes)")
parser.add_argument("--lr", type=float, default=2e-3, help="learning rate (cosine-decayed to 0)")
ARGS = parser.parse_args()

np.random.seed(0)
torch.manual_seed(0)

DATA = np.array(ARGS.data, dtype=float)                 # the "images"
P_DATA = np.ones(len(DATA)) / len(DATA)                 # p_data(z): equal weight on each


# ----------------------------------------------------------------------------
# Section 3.1 / 3.2 formulas, written out
# ----------------------------------------------------------------------------
def alpha(t):  return t
def beta(t):   return 1.0 - t

def gauss_pdf(x, mean, std):
    """Height of the Gaussian N(mean, std^2) at location x (eq. 87 in Appendix A)."""
    return math.exp(-0.5 * ((x - mean) / std) ** 2) / (std * math.sqrt(2 * math.pi))

def p_cond(x, z, t):
    """p_t(x|z) = N(x; alpha_t z, beta_t^2): how likely x is as a noisy copy of z at time t."""
    return gauss_pdf(x, alpha(t) * z, beta(t))

def u_cond(x, z, t):
    """u_t(x|z) = (z - x)/(1 - t): the conditional arrow, remaining distance / remaining time."""
    return (z - x) / (1.0 - t)

def p_marg(x, t):
    """p_t(x) = sum_z p_data(z) p_t(x|z)   (eq. 13)."""
    return sum(P_DATA[i] * p_cond(x, DATA[i], t) for i in range(len(DATA)))

def posterior(x, t):
    """w(z|x) = p_t(x|z) p_data(z) / p_t(x)   (the bracket in eq. 18). Returns one weight per z."""
    px = p_marg(x, t)
    return np.array([p_cond(x, DATA[i], t) * P_DATA[i] / px for i in range(len(DATA))])

def u_marg(x, t):
    """u_t(x) = sum_z w(z|x) u_t(x|z)   (eq. 18, the integral is a sum for a finite dataset)."""
    w = posterior(x, t)
    return sum(w[i] * u_cond(x, DATA[i], t) for i in range(len(DATA)))


# ----------------------------------------------------------------------------
# Part 1: the five ingredients on a grid
# ----------------------------------------------------------------------------
def part1():
    print("=" * 96)
    print("PART 1  the marginal arrow, ingredient by ingredient   (eq. 18)")
    print("=" * 96)
    for t in [0.1, 0.25, 0.5, 0.9]:
        blobs = ",  ".join(f"N({alpha(t)*z:+.2f}, sd {beta(t):.2f}) for z={z:g}" for z in DATA)
        print(f"\n--- t = {t}   blobs: {blobs}")
        hdr_p = " ".join(f"{'p(x|'+format(z,'g')+')':>9}" for z in DATA)
        hdr_w = " ".join(f"{'w('+format(z,'g')+'|x)':>9}" for z in DATA)
        hdr_u = " ".join(f"{'u(x|'+format(z,'g')+')':>9}" for z in DATA)
        print(f"{'x':>6} | {hdr_p} {'p(x)':>8} | {hdr_w} | {hdr_u} | {'u(x) marg':>9}")
        lo, hi = DATA.min(), DATA.max()
        for x in np.linspace(lo, hi, 9):
            pc = [p_cond(x, z, t) for z in DATA]
            pm = p_marg(x, t)
            w = posterior(x, t)
            uc = [u_cond(x, z, t) for z in DATA]
            um = u_marg(x, t)
            print(f"{x:>6.2f} | {' '.join(f'{v:>9.4f}' for v in pc)} {pm:>8.4f} | "
                  f"{' '.join(f'{v:>9.3f}' for v in w)} | {' '.join(f'{v:>9.2f}' for v in uc)} | {um:>9.2f}")


# ----------------------------------------------------------------------------
# Part 2: Euler sampling (Algorithm 1) with the exact marginal arrow
# ----------------------------------------------------------------------------
def euler_sample(arrow_fn, n_points=2000, n_steps=50, report_at=(0.25, 0.5, 0.9), t_end=1.0):
    h = t_end / n_steps                    # integrate from t=0 to t=t_end (t_end < 1 when clamping)
    x = np.random.randn(n_points)          # X_0 ~ N(0, 1)
    t = 0.0
    print(f"\nstart  t=0.00  mean {x.mean():+.3f}  std {x.std():.3f}   (should be ~0, ~1)")
    for step in range(n_steps):
        v = np.array([arrow_fn(xi, t) for xi in x])    # look up the arrow where each point is
        x = x + h * v                                  # move for time h
        t = t + h
        for r in report_at:
            if abs(t - r) < 1e-9:
                # what the cloud SHOULD look like at time r: mixture of N(r*z, (1-r)^2)
                # split the cloud at the midpoints between neighbouring blob centres (crude, overlaps at small t)
                centres = alpha(r) * DATA
                cuts = (centres[:-1] + centres[1:]) / 2
                parts = []
                for i, z in enumerate(DATA):
                    lo = -np.inf if i == 0 else cuts[i-1]
                    hi = np.inf if i == len(DATA)-1 else cuts[i]
                    sel = x[(x >= lo) & (x < hi)]
                    parts.append(f"around {z:g}: mean {sel.mean():+.3f} std {sel.std():.3f} (target {centres[i]:+.2f}, {beta(r):.2f})")
                print(f"       t={r:.2f}  " + " | ".join(parts))
    return x

def histogram(x, lo=-4.0, hi=6.0, width=0.5):
    edges = np.arange(lo, hi + width, width)
    counts, _ = np.histogram(x, bins=edges)
    for e, c in zip(edges[:-1], counts):
        bar = "#" * int(60 * c / max(counts.max(), 1))
        print(f"  [{e:+5.1f},{e+width:+5.1f})  {c:5d}  {bar}")

def part2():
    print("\n" + "=" * 96)
    print("PART 2  Euler sampling with the EXACT marginal arrow   (Algorithm 1)")
    print("=" * 96)
    x1 = euler_sample(u_marg, n_steps=ARGS.steps)
    near = ", ".join(f"{z:g}: {np.mean(np.abs(x1-z)<0.25):.3f}" for z in DATA)
    print(f"\nend    t=1.00  fraction landing within 0.25 of each data point:  {near}")
    print("histogram of X_1 (should be one spike per data point, equal heights):")
    histogram(x1, lo=DATA.min()-2, hi=DATA.max()+2)


# ----------------------------------------------------------------------------
# Part 3: learn the arrow with the conditional flow matching loss (Algorithm 3)
# ----------------------------------------------------------------------------
class ArrowNet(nn.Module):
    """u_theta(x, t): two numbers in, one number out."""
    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 1))
    def forward(self, x, t):
        return self.net(torch.stack([x, t], dim=-1)).squeeze(-1)

def part3(n_iters=None, batch=512, lr=None):
    n_iters = n_iters or ARGS.iters
    lr = lr or ARGS.lr
    print("\n" + "=" * 96)
    print("PART 3  train u_theta with the conditional flow matching loss   (Algorithm 3)")
    print("=" * 96)
    net = ArrowNet(ARGS.hidden)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_iters)   # decay lr to 0 over training
    data = torch.tensor(DATA, dtype=torch.float32)

    print("\none training example, by hand:")
    z, t, eps = 4.0, 0.25, 0.667
    x = t * z + (1 - t) * eps
    print(f"  z={z}  t={t}  eps={eps}  ->  x = t*z + (1-t)*eps = {x:.3f}")
    print(f"  target = z - eps = {z-eps:.3f}   (check: (z - x)/(1-t) = {(z-x)/(1-t):.3f})")
    print(f"  loss = (u_theta(x,t) - {z-eps:.3f})^2")

    print("\ntraining:")
    for it in range(1, n_iters + 1):
        idx = torch.randint(0, len(DATA), (batch,))        # z ~ p_data  (pick a dog)
        z = data[idx]
        t = torch.rand(batch) * ARGS.clamp_t               # t ~ Unif[0, clamp_t]  (default clamp_t = 1)
        eps = torch.randn(batch)                           # eps ~ N(0,1)
        x = t * z + (1 - t) * eps                          # noisy copy   (eq. 28)
        target = z - eps                                   # conditional arrow (eq. 31 w/ alpha=t, beta=1-t)
        loss = ((net(x, t) - target) ** 2).mean()          # L_CFM        (eq. 26)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it in (1, 100, 500, 1000, 2000, 4000, 10000, 20000):
            print(f"  iter {it:5d}  L_CFM = {loss.item():.4f}")

    print("\nlearned arrow vs exact marginal arrow (the network was never shown the marginal):")
    print(f"{'t':>5} {'x':>6} | {'exact u(x)':>10} {'learned':>8} | {'w(z_max|x)':>16}")
    with torch.no_grad():
        for t in [0.25, 0.5, 0.9]:
            for x in np.linspace(DATA.min()+1, DATA.max()-0.5, 4):
                exact = u_marg(x, t)
                learned = net(torch.tensor([x], dtype=torch.float32), torch.tensor([t], dtype=torch.float32)).item()
                print(f"{t:>5.2f} {x:>6.2f} | {exact:>10.2f} {learned:>8.2f} | {posterior(x, t)[-1]:>16.3f}")

    print("\nsampling with the LEARNED arrow:")
    with torch.no_grad():
        def learned_arrow(xi, ti):
            return net(torch.tensor([xi], dtype=torch.float32), torch.tensor([ti], dtype=torch.float32)).item()
        n_steps = int(round(ARGS.steps * ARGS.clamp_t)) if ARGS.clamp_t < 1 else ARGS.steps
        x1 = euler_sample(learned_arrow, n_points=1000, n_steps=ARGS.steps, report_at=(0.5,),
                          t_end=ARGS.clamp_t)
    near = ", ".join(f"{z:g}: {np.mean(np.abs(x1-z)<0.25):.3f}" for z in DATA)
    print(f"\nend    t={ARGS.clamp_t:.2f}  fraction within 0.25 of each data point:  {near}")
    centres = DATA.copy(); cuts = (centres[:-1] + centres[1:]) / 2
    for i, z in enumerate(DATA):
        lo = -np.inf if i == 0 else cuts[i-1]; hi = np.inf if i == len(DATA)-1 else cuts[i]
        sel = x1[(x1 >= lo) & (x1 < hi)]
        print(f"       cluster near {z:g}: mean {sel.mean():+.3f}  std {sel.std():.3f}  (exact arrows give {z:+.3f}, 0.000)")
    histogram(x1, lo=DATA.min()-2, hi=DATA.max()+2)
    return net


if __name__ == "__main__":
    part1()
    part2()
    part3()

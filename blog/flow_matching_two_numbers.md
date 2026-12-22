**Flow matching on a dataset of two numbers**

I have been reading the MIT 6.S184 notes on flow matching and diffusion (Holderrieth and Erives), and I got stuck in the same place most people seem to: Section 3, where a "conditional probability path" turns into a "marginal vector field" through an integral with a posterior inside it. The words made sense one at a time and not together. So I did what worked for me with GRPO: I shrank the problem until every number could be printed, and I wrote the code myself.

The dataset is two numbers, minus 2 and 4, each with probability one half. That is it. Two "images". The code is about 150 lines, runs in ten seconds on a laptop, and prints every quantity in the chapter. This post is what I learned from the printouts. Code, figures and an interactive page: github.com/Vaishnvi/flow-matching-from-scratch.

![Euler along the exact marginal arrows for 1, 2, 4 and 40 steps](figs/euler_steps.gif)

*Twelve noise points following the exact arrows. The gray field is the marginal arrow at every (x, t). Green dots are the two data points at t = 1. With one step everything lands on the mean; with four, every point lands on a data point. There is a live version of this where you can pick the step count and read every number of one trajectory: vaishnvi.github.io/flow-matching-from-scratch/viz/euler_steps.html*

**The setup, in words**

A flow model generates by starting at random noise and following arrows. At every location x and time t there is an arrow u(x, t), a velocity. You start at a point drawn from N(0, 1) at t = 0, move for a small time h at the arrow's velocity, look up the arrow again where you now are, and repeat until t = 1. Where you end up is your sample. Training means choosing the arrows so that the endpoints look like data.

The notes build the arrows in two steps. First, for one fixed data point z, the "conditional" arrow is the one that carries noise in a straight line to z. With the simplest schedule (x_t = t z + (1 minus t) ε) that arrow is (z minus x) / (1 minus t): remaining distance over remaining time. Second, the "marginal" arrow at a location is the average of the conditional arrows over all data points, each weighted by how plausible that data point is as the origin of this noisy location. That weight is the posterior p_t(x | z) p_data(z) / p_t(x). The integral in equation 18 is that weighted average. With two data points it is a sum of two terms.

**Part 1: printing the five ingredients**

Here is the table for t = 0.25, where the two blobs are N(minus 0.5, 0.75 squared) and N(1.0, 0.75 squared). The columns are the two conditional densities, the marginal density, the two posterior weights, the two conditional arrows, and finally the marginal arrow.

```
    x |  p(x|-2)   p(x|4)     p(x) |  w(-2|x)   w(4|x) |  u(x|-2)   u(x|4) | u(x) marg
-1.00 |   0.4259   0.0152   0.2206 |    0.966    0.034 |    -1.33     6.67 |     -1.06
 0.25 |   0.3226   0.3226   0.3226 |    0.500    0.500 |    -3.00     5.00 |      1.00
 1.50 |   0.0152   0.4259   0.2206 |    0.034    0.966 |    -4.67     3.33 |      3.06
```

Read the x = 1.5 row. A point at 1.5 is close to the centre of the "4" blob and far out in the tail of the "minus 2" blob, so the posterior is 96.6 percent "this came from 4". The marginal arrow is 0.966 times 3.33 plus 0.034 times minus 4.67, which is 3.06: almost the arrow toward 4, pulled down a little by the small chance it is headed to minus 2. At x = 0.25 the two densities are identical, the posterior is 50/50, and the arrow is the plain average, plus 1. The point does not commit yet.

![Posterior weight and marginal arrow as functions of x at four times](figs/fig2_posterior_arrow.png)

*Left: how sure the model is that a point at x came from 4, at four noise levels. Early (t = 0.1) it is unsure almost everywhere. Late (t = 0.9) it is a step function. Right: the resulting marginal arrow. Early it is a gentle push toward the dataset mean; late it is two steep straight lines, one to each data point, with the switch at the midpoint.*

**Part 2: following the exact arrows**

Two thousand noise points, forty Euler steps along the exact marginal arrow. At t = 0.5 the cloud has split into two clumps with means minus 0.95 and 1.92 and spreads 0.50 and 0.53, against a theory of minus 1.0 and 2.0 with spread 0.5. At t = 1 the histogram is two spikes, 964 points at minus 2 and 992 at 4. Noise in, dataset out, with no learning anywhere. This is Theorem 9 running.

Then I tried fewer steps, because I wanted to know why anyone needs fifty.

![Trajectories for 1, 2, 4 and 40 Euler steps](figs/fig1_euler_steps.png)

With one step everything lands on exactly 1.0, the mean of the dataset: at t = 0 both blobs are the same N(0, 1), so the posterior is 50/50 everywhere, every arrow points at the mean, and one full step takes you there. With two steps several points land between the data points. With four they all land on the data, and from ten on the result is exact to three decimals. The reason is in the trace of a single point starting at 0.3 (the orange path): its posterior goes 50/50, then 35/65, then 0.5/99.5, then 0/100, and once it is 0/100 the arrow is a constant straight line to 4 and Euler follows a straight line exactly whatever the step size. Error only accumulates while the posterior is mixed, in the lower half of the plot where the gray field is curving. For images the posterior stays mixed much longer, so image models need many more steps.

**Part 3: learning the arrows without ever seeing them**

The network is a two layer MLP, two numbers in (position and time), one out. It never sees z. The training loop is Algorithm 3: pick a data point, pick a time, pick noise, form x = t z + (1 minus t) ε, and regress the network output at (x, t) onto z minus ε. No simulation during training, no marginal arrow anywhere, just squared error against the conditional target for whichever z was drawn.

Three things in the output were worth the whole exercise.

![Training loss plateaus at the irreducible constant](figs/fig4_loss_plateau.png)

The loss settles around 3 and never reaches zero. At the 50/50 locations, half the training examples say "plus 5" and half say "minus 3", and no function of (x, t) can satisfy both. The best it can do is output the mean and absorb the spread as error. That residual is the constant C in Theorem 12, L_FM = L_CFM + C. I estimated C directly, as the average squared gap between the conditional targets and the exact marginal arrow, and got 3.06; both training runs flatten onto that line. If you train a diffusion model and the loss stops well above zero, this is why.

The learned arrows match the exact ones where points actually are. At (1.5, 0.25) the network says 3.01 and the exact answer is 3.06. It was never told about posteriors; 96 percent of the examples that landed near that location simply carried a "toward 4" target, and regression averaged them. Where no points ever land, the network is wrong and it does not matter. At (0.25, 0.9) the exact arrow is minus 22.5 and the network says minus 6.3; p_t(x) is zero there, nothing is ever trained there, and no sampled point ever visits there either.

![Histograms of endpoints: exact arrows, small network, larger network](figs/fig3_histograms.png)

And one I got wrong before I measured it. The first histogram from the learned sampler looked like it undershot the data: most mass in the bin just short of minus 2 and the bin just short of 4. I assumed the late time arrows, which blow up like 1 over (1 minus t), were being under-fit, and that clamping t to 0.99 would fix it. When I printed the cluster means instead of looking at bins, they were minus 1.98 and 3.99: centred correctly, just spread out (standard deviation 0.12). The bin edges sat exactly on the data points and were splitting each spike in two. Clamping t did nothing. Training longer with a wider network and a decaying learning rate brought the spread down to 0.035 (right panel). The lesson is older than flow matching: when a check disagrees with the method, suspect the check first.

**Why I care about this particular toy**

A diffusion or flow policy for a robot is this exact object with a different x. Instead of one number, x is a chunk of actions, fifty by fourteen joint positions in pi zero, and the arrow network is conditioned on camera images. The training loop is Algorithm 3 line for line. The sampler is the Euler loop line for line. I wanted to be able to read that code and see the two number case underneath it, and now I can.

Next: Section 4 (the same thing with noise added to the sampler, which is what makes it a "diffusion" model), then the course labs, where Lab 3 trains the same recipe on MNIST with a U-Net.

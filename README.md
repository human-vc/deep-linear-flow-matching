# Deep linear flow matching on Gaussian targets

Small NumPy simulations of how gradient descent trains a deep linear velocity network for flow matching from N(0, I) to a Gaussian N(m, Σ). In this setting the optimal velocity is known in closed form and is linear in position, so training error can be measured exactly.

These are pilot runs: dimension 1 or 2, one or two covariances, fixed seeds.

## Run

```
pip install -r requirements.txt
python code/pilot.py
python code/check_small.py
python code/gd_timecond.py
```

`pilot.py` takes about 90 seconds and writes to `figures/`. The other two take a few seconds each and print to the terminal.

## 1. A separate network at each time (`pilot.py`)

For a target variance λ, the optimal velocity coefficient changes sign at t = 1/(1+λ). With λ = 1/2 the change is at t = 2/3. The table gives median gradient descent steps to excess loss below 1e-8 over 32 random starts.

| Depth | t = 0.2 | t = 2/3 |
|---|---|---|
| 1 | 170 | 151 |
| 2 | 126 | 706 |
| 3 | 143 | 5,121 |

![Target coefficient and steps to converge](figures/fig1_crossing.png)

- Starting with all layers equal and positive, depths 2 and 3 did not converge at any tested time before the sign change. They stopped at zero.
- With m samples, the error in the estimated regression target fell like m^(-1/2) (fitted exponent -0.495).
- KL divergence of the generated distribution fell with the velocity error. The fitted log-log slope is 1.17, from a few checkpoints of one run, so it is not a rate estimate.
- KL levels off near 1e-9. The exact velocity field gives the same value on this 101-point time grid, so that floor is numerical.

![Distribution error against velocity error](figures/fig2_endtoend.png)

## 2. Finite samples (`check_small.py`)

With 40 target samples and time features of degree 8, the learned map is within 0.0014 (Frobenius norm) of the square root of the sample second moment, and 0.2568 from the square root of the true covariance. Almost all of the error comes from the sample.

## 3. One network for all times (`gd_timecond.py`)

The network takes time features multiplied by position. All 320 random starts converged to loss below 1e-10, for depths 1 to 4, two feature degrees and two initialization scales. Median steps for degree 1:

| Depth | Small start (0.1) | Normal start (1.0) |
|---|---|---|
| 1 | 220 | 227 |
| 2 | 324 | 196 |
| 3 | 656 | 154 |
| 4 | 2,406 | 135 |

The slowdown at the sign change in part 1 comes from training each time separately. It does not appear here. Badly conditioned covariances and higher dimensions are not tested.

## References

- Arora, Cohen, Golowich, Hu. A Convergence Analysis of Gradient Descent for Deep Linear Neural Networks. [arXiv:1810.02281](https://arxiv.org/abs/1810.02281)
- Dax et al. Flow Matching for Scalable Simulation-Based Inference. [arXiv:2305.17161](https://arxiv.org/abs/2305.17161)

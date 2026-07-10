# Theory: from STAT 212 to the code

This document derives the mathematics behind each module so the code can be read
alongside the theory it implements. Notation follows a standard stochastic-analysis
course (e.g. Harvard STAT 212 / Øksendal, *Stochastic Differential Equations*).

---

## 1. Brownian motion and Itô's lemma

Standard Brownian motion $W_t$ is the canonical continuous martingale with
quadratic variation $\langle W \rangle_t = t$. **Itô's lemma** is the chain rule
for functions of a diffusion $dX_t = \mu_t\,dt + \sigma_t\,dW_t$:

$$
df(t, X_t) = \Big(\partial_t f + \mu_t\,\partial_x f + \tfrac12 \sigma_t^2\,\partial_{xx} f\Big)dt
             + \sigma_t\,\partial_x f\,dW_t .
$$

The extra $\tfrac12\sigma^2 \partial_{xx}f$ term (absent from ordinary calculus)
is what makes stochastic calculus its own subject and drives every result below.

**Code:** `processes/brownian.py`. Applying Itô to $\log S_t$ under
$dS_t = \mu S_t\,dt + \sigma S_t\,dW_t$ gives the exact GBM solution used to
simulate paths without discretisation bias.

---

## 2. Ornstein–Uhlenbeck: the mean-reversion engine

The OU process solves the linear SDE

$$
dX_t = \kappa(\theta - X_t)\,dt + \sigma\,dW_t, \qquad \kappa > 0 .
$$

Applying Itô's lemma to $Y_t = X_t e^{\kappa t}$ gives $dY_t = \kappa\theta e^{\kappa t}dt
+ \sigma e^{\kappa t}dW_t$, which integrates to the closed form

$$
X_t = \theta + (X_0 - \theta)e^{-\kappa t} + \sigma\!\int_0^t e^{-\kappa(t-s)}\,dW_s .
$$

The Itô integral is Gaussian with zero mean, so the **transition density** is
Gaussian:

$$
X_{t+\Delta}\mid X_t \sim \mathcal N\!\Big(\theta + (X_t-\theta)e^{-\kappa\Delta},\;
\tfrac{\sigma^2}{2\kappa}\big(1-e^{-2\kappa\Delta}\big)\Big).
$$

Two consequences the code relies on:

- **Exact simulation** (`simulate_ou`): sample straight from this density — no
  Euler–Maruyama bias, stable at any step size.
- **Exact MLE = OLS AR(1)** (`fit_ou_mle`): discretely sampled OU *is* an AR(1)
  process $X_{t+1} = a + bX_t + \varepsilon_t$ with $b=e^{-\kappa\Delta}$,
  $a = \theta(1-b)$, $\mathrm{Var}(\varepsilon)=\tfrac{\sigma^2}{2\kappa}(1-b^2)$.
  Regressing $X_{t+1}$ on $X_t$ therefore recovers $(\kappa,\theta,\sigma)$.

The **half-life** $\ln 2/\kappa$ is the natural holding period and the single
most useful trading statistic derived from the fit.

**Code:** `processes/ornstein_uhlenbeck.py`, `stats/stationarity.py`.

---

## 3. Cointegration: making a real spread behave like OU

Individual prices are (near-)unit-root non-stationary, so no single price is a
tradable OU process. **Cointegration** rescues the idea: if $y_t$ and $x_t$ are
each $I(1)$ but a linear combination $y_t - \beta x_t$ is stationary ($I(0)$),
then that *spread* is mean-reverting and can be modelled as OU.

- **Engle–Granger** (`stats/cointegration.engle_granger`): OLS for the hedge
  ratio $\beta$, then a unit-root test on the residual spread. Critical values
  must account for the estimated $\beta$ (MacKinnon), which is why we defer to
  `statsmodels.coint`.
- **Johansen** (`stats/cointegration.johansen`): a maximum-likelihood VECM test
  that finds *all* cointegrating vectors in a basket, each an eigenvector giving
  a candidate hedge portfolio.

**Code:** `stats/cointegration.py`, `signals/pairs.py`.

---

## 4. Martingales and the limits of prediction

Under weak-form efficiency, discounted (log-)prices are a **martingale**:
$\mathbb E[X_{t+1}\mid \mathcal F_t] = X_t$, so returns are unpredictable. This is
the honest null the project tests itself against.

The **Lo–MacKinlay variance ratio** exploits that martingale increments have
variance linear in the horizon:

$$
VR(q) = \frac{\mathrm{Var}(X_{t+q}-X_t)}{q\,\mathrm{Var}(X_{t+1}-X_t)} = 1
\quad\text{under the null.}
$$

$VR(q)<1$ ⇒ mean reversion (our edge); $VR(q)>1$ ⇒ momentum. The
heteroskedasticity-robust statistic separates genuine autocorrelation from
volatility clustering.

**Takeaway for the strategy:** an edge exists only where markets measurably
*depart* from the martingale null. `stats/martingale_tests.py` quantifies that
departure rather than assuming it.

---

## 5. Risk-neutral (martingale) pricing and Black–Scholes

By the fundamental theorem of asset pricing, absence of arbitrage is equivalent
to the existence of a measure $\mathbb Q$ under which the **discounted** price
$e^{-rt}S_t$ is a martingale. Girsanov's theorem changes the drift from $\mu$ to
$r$ (minus dividends $q$) while preserving the Brownian structure. Any European
claim is then

$$
V_0 = e^{-rT}\,\mathbb E^{\mathbb Q}\!\big[\text{payoff}(S_T)\big].
$$

For a call this integral evaluates to the Black–Scholes formula. Equivalently,
Itô + a self-financing replicating portfolio yields the Black–Scholes PDE, and
**Feynman–Kac** shows the PDE solution equals the expectation.

**Code:** `pricing/black_scholes.py` (closed form + greeks + implied-vol inversion).

---

## 6. Heston stochastic volatility

Constant volatility cannot fit the market's implied-vol smile. Heston makes
variance a CIR (square-root) diffusion correlated with the price:

$$
dS_t = rS_t\,dt + \sqrt{v_t}\,S_t\,dW_t^S,\qquad
dv_t = \kappa(\theta - v_t)\,dt + \xi\sqrt{v_t}\,dW_t^v,\qquad
d\langle W^S,W^v\rangle_t = \rho\,dt .
$$

Negative $\rho$ reproduces the equity skew; $\xi$ (vol-of-vol) controls smile
curvature. We price by Monte-Carlo on a full-truncation Euler scheme
(`heston_mc_price`); the semi-analytic characteristic-function pricer and
surface calibration are roadmap items.

**Code:** `processes/heston.py`, `pricing/heston_pricing.py`.

---

## References

- B. Øksendal, *Stochastic Differential Equations*, 6th ed.
- S. Shreve, *Stochastic Calculus for Finance II*.
- A. Lo & C. MacKinlay, "Stock Market Prices Do Not Follow Random Walks" (1988).
- R. Engle & C. Granger, "Co-integration and Error Correction" (1987).
- S. Heston, "A Closed-Form Solution for Options with Stochastic Volatility" (1993).
- T. Leung & X. Li, *Optimal Mean Reversion Trading* (2015).
- D. Bailey & M. López de Prado, "The Deflated Sharpe Ratio" (2014).

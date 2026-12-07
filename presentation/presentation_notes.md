# Presentation Speaker Notes & Timing Guide

**Course:** Sequential Monte Carlo (ENSAE Paris, Prof. Nicolas Chopin)  
**Project:** Cholesky Multivariate Stochastic Volatility (ChMSV): Model Setup, Filtering & Estimation  
**Date:** 17.12.2026  
**Target Duration:** **12 min 15 s** (strict 15-minute limit; **2 min 45 s** safety buffer for speaker handoffs)  
**Deck Structure:** **15 Main Slides** (plot-first, zero dense tables) + **3 Appendix Backup Slides (A1-A3)** for Q&A.

---

## Speaker Time Budget

| Speaker | Slides | Topics | Planned Time |
| :--- | :--- | :--- | :---: |
| **Gabriel Himmelein** | Slides 1-4 | Title, Agenda, Motivation & Empirical Data (Fig. 1), ChMSV State-Space Model | **2 min 45 s** |
| **Maria-Giulia Salvarani** | Slides 5-9 | Bootstrap PF & Tracking, CLT & Resampling, Empirical Volatilities & Correlations (Figs. 2-4) | **4 min 05 s** |
| **Tomàs Planelles Alonso** | Slides 10-11, 14 (Left) | Iterated Filtering (IF2): Setup, 30D Synthetic Recovery, Real 4-Asset Fit & Limitations | **2 min 30 s** |
| **Matteo Mola** | Slides 12-13, 14 (Right), 15 | Bayesian Estimation (PMMH), IF2 vs. PMMH, Key Conclusions & Closing/Questions | **2 min 55 s** |
| **Total** | **15 Main Slides** | *(Backup tables ready on Appendix Slides A1-A3)* | **12 min 15 s** |

---

## Slide-by-Slide Speaker Notes

### Slide 1 - Title Slide (`0:20`, Gabriel)
- Introduce the team and topic: implementing and evaluating the Cholesky Multivariate Stochastic Volatility (ChMSV) model of Szczepocki (2023) in Python using `particles`.
- Highlight that we cover the full pipeline: empirical alignment, Bootstrap Particle Filtering, frequentist Iterated Filtering (IF2), and Bayesian PMMH.

### Slide 2 - Agenda (`0:20`, Gabriel)
- Briefly walk through the five main blocks: empirical data, ChMSV specification, Bootstrap PF & safe-haven results, parameter inference (IF2 vs. PMMH), and limitations/conclusion.

### Slide 3 - Motivation & Empirical Data (Fig. 1) (`1:00`, Gabriel)
- Point directly to Fig. 1: 1,258 daily percentage log-returns (June 2018 to June 2023) for S&P 500, Spot Gold, Bitcoin, and Ethereum.
- Explain why static correlations fail during crashes: we test whether Gold, BTC, or ETH act as a strong safe haven (negatively correlated with SPX during market turmoil).
- Highlight the empirical regimes visible in the plots: SPX COVID tail shock (kurtosis 16.22), Gold stability (0.93% daily std), and persistent crypto volatility bursts (4.3%-5.7% std).
- Briefly mention our Stooq close-time alignment discovery (Warsaw midnight ETH aligns the March 2020 crash; full Table 1 numbers are in Appendix A1).

### Slide 4 - ChMSV State-Space Specification (`1:05`, Gabriel)
- Present the LDL^T Cholesky covariance factorization: diagonal log-variances `h_{i,t}` and lower-triangular Cholesky factors `q_{ij,t}` evolve as independent mean-reverting AR(1) processes.
- Emphasize the core advantage: `d_x = p(p+1)/2` unconstrained latent states automatically guarantee positive-definite covariance matrices `Sigma_t` at every step (10 states, 30 parameters for `p = 4`).
- Walk down the right-hand `particles` architecture pipeline: `PX0` (Dirac at unconditional mean), `PX` (diagonal Gaussian AR(1)), `PY` (Cholesky-solved multivariate normal density), and deterministic transforms to volatilities and correlations.

### Slide 5 - Bootstrap Particle Filter & Simulated Tracking (`0:55`, Maria-Giulia)
- Introduce the Feynman-Kac Bootstrap SMC setup (`N = 1,000` particles, systematic resampling, 90% credibility bands).
- Point to the 4-panel tracking plot: filtered means and 90% credibility bands accurately recover true hidden SPX/Gold volatilities (RMSE 0.180 and 0.379) and dynamic SPX-Gold correlation (RMSE 0.026).
- Note the bottom-right ESS panel: mean daily ESS stays healthy at 401.3 / 1,000, dropping below 500 only during sharp shocks where systematic resampling triggers.

### Slide 6 - Monte Carlo CLT Scaling & Resampling (`0:50`, Maria-Giulia)
- Left chart: empirical `Std(log L)` across 10 runs decays cleanly at the theoretical `O(N^{-1/2})` CLT rate (halving from 7.56 at `N = 250` to 3.66 at `N = 1,000`).
- Right chart: on real 4-asset data under extreme COVID shocks, switching from adaptive resampling (`gamma = 0.5`) to every-step resampling (`gamma = 1.0`) cuts single-run `Std(log L)` in half (9.11 to 4.16) and closely reproduces Paper Table 2 (`-9975.17 +/- 1.12` vs. `-9972.73 +/- 0.65`).
- Note that full CLT and Table 2 numbers are available in Appendix A2.

### Slide 7 - Empirical Results: Return Volatilities (Fig. 2) (`0:45`, Maria-Giulia)
- Walk down the four empirical conditional standard deviation trajectories:
  - SPX stays calm (~0.7%-1.5%) and spikes near ~3.0% during March 2020.
  - Spot Gold is the calmest asset (~0.7%-1.1% baseline, peaking near ~2.6%).
  - Bitcoin (~2%-12%) and Ethereum (~3%-16%) exhibit recurrent high-volatility bursts.
- Summarize the empirical hierarchy: Gold < SPX (extreme COVID tail) << BTC < ETH.

### Slide 8 - Empirical Results: SPX Correlations (Fig. 3) (`0:45`, Maria-Giulia)
- Show the three pairwise dynamic correlations with S&P 500: all three remain strictly positive throughout 2018-2023 and spike upward during the March 2020 equity sell-off.
- Deliver the safe-haven verdict (Baur & McDermott, 2010): none of Gold, Bitcoin, or Ethereum is a strong safe haven against SPX; Gold provides the best diversifier profile due to its lowest volatility and mildest crisis co-movement.

### Slide 9 - Empirical Results: Cross-Correlations (Fig. 4) (`0:40`, Maria-Giulia)
- Highlight the benefit of joint 4D modeling over prior 2D studies: we recover cross-candidate co-movement directly.
- Gold vs. Crypto stays low-to-moderate and briefly dips negative in 2018, 2019, and 2022.
- BTC vs. ETH shows strong, noisy co-movement (`rho_{34,t} ~ 0.40-0.95`), confirming limited mutual diversification.

### Slide 10 - Iterated Filtering (IF2): Algorithm Setup (`0:55`, Tomàs)
- Explain why we use IF2 (Ionides et al., 2015): plug-and-play frequentist MLE for all 30 ChMSV parameters jointly in unconstrained `(\mu, logit(\phi), log(\sigma))` space, requiring no priors.
- Emphasize the two keys to stability: carrying the full resampled parameter swarm across `M = 200` passes and continuous geometric cooling (`alpha = 0.5` every 50 passes) so the cloud concentrates cleanly at the MLE.

### Slide 11 - Iterated Filtering (IF2): Recovery & Real Fit (`1:05`, Tomàs)
- Left panel: 200-pass real 4-asset IF2 trajectory climbs steadily above the Paper Table 2 benchmark, reaching a 10-run fixed-PF `logmeanexp` of `-9878.71 (+/- 1.10)` vs. `-9972.73 (+/- 0.65)`.
- Right bar chart: across 10 independent 30D synthetic runs, log-vol persistence `phi_i` achieves the lowest RMSE (`0.13`), while unbounded means `mu_i` show the widest spread (`0.26`), matching Szczepocki (2023).
- Note that swarm carry-over + `logit(phi)` + `/50` cooling reduced recovery RMSE by ~10x; full Table 3 numbers are in Appendix A3.

### Slide 12 - Bayesian Estimation: PMMH (`1:05`, Matteo)
- Left side: `StructDist` priors in `particles` (`Beta(2, 1.5)` via `LogitD` for `0 < phi < 1`, Normal means, LogNormal noise) and 6-chain PMMH in 9D (`N = 500`) and 30D (`N = 1,000`, `gamma = 1.0`).
- Top-right plot: in 9D (2-asset synthetic), 6 chains mix cleanly (`29.8%` acceptance, median split `R-hat = 1.06`) with tight 95% credible intervals tracking ground truth.
- Bottom-right plots: in 30D (real 4-asset), Bootstrap PF likelihood noise (`Std(log L) ~ 6.9`, far above the ~1.5 threshold) stalls Metropolis-Hastings acceptance at `7.1%` (`median R-hat = 6.36`). Full diagnostics are in Appendix A3.

### Slide 13 - Evaluation: IF2 vs. PMMH Comparison (`1:05`, Matteo)
- Top-left plot: on 2-asset synthetic truth, IF2 MLE (`MAE 0.093`, `log L -1455.6`) and PMMH posterior mean (`MAE 0.112`, `log L -1456.4`) agree closely across all 9 parameters.
- Bottom-left plot: on real 4-asset data (`N = 2,000`, 10 runs), both IF2 MLE (`-9859.1`) and exploratory PMMH (`-9831.2`) substantially improve over Paper Table 2 (`-9961.0`).
- Right cards: summarize the trade-off across accuracy, uncertainty/mixing, and runtime (`~1.8 min` for 30D IF2 vs. `~5.6 min` for 6-chain 30D PMMH).

### Slide 14 - Limitations & Conclusion (`1:00`, Tomàs: Left / Matteo: Right)
- **Left column - Model Boundaries & Future Extensions (`0:30`, Tomàs):**
  1. **Latent Cholesky Interpretability:** Raw AR(1) Cholesky states mix variances and covariances; interpretable volatilities and correlations require reconstructing `Sigma_t`.
  2. **Weight Degeneracy Under Extreme Crashes:** During COVID shocks, adaptive ESS drops to `~2.1/1000` (`Std 9.11`); every-step resampling (`gamma = 1.0`) halves variance (`Std 4.16`).
  3. **Symmetric Gaussian Innovations:** Current ChMSV omits leverage effects and heavy-tailed Student-t shocks; correlated PMMH or `SMC^2` unlocks full 30D Bayes.
- **Right column - Key Project Conclusions (`0:30`, Matteo):**
  1. **Empirical Alignment:** 1,258 Stooq returns verified; Warsaw midnight ETH aligns the 2020 crash.
  2. **Safe-Haven Verdict:** No asset is a strong safe haven; Gold is the most stable diversifier.
  3. **Frequentist IF2 (30D):** Converges reliably in 30D, beating the paper baseline (`-9878.71` vs. `-9972.73`).
  4. **Bayesian PMMH:** Delivers calibrated 9D posteriors (`R-hat 1.06`) and quantifies the 30D PF-noise barrier.

### Slide 15 - Questions? (`0:15`, Matteo / All)
- Matteo thanks Prof. Chopin and opens the floor for questions with the whole team (Appendix Slides A1-A3 ready for detailed Table 1, Table 2, Table 3, and PMMH numbers).

---

## Backup Appendix Slides (Q&A Only)
- **Appendix A1 (Slide 16):** Full Table 1 Stooq summary statistics, Paper vs. Repo alignment table, and St.Dev./Kurtosis bar charts.
- **Appendix A2 (Slide 17):** Synthetic testbed configurations, full CLT particle count table (`N = 250..2000`), and Real 4-Asset Log-Likelihood vs. Paper Table 2 table.
- **Appendix A3 (Slide 18):** Full Table 3 IF2 10-run parameter recovery table and 6-chain PMMH diagnostic table (9D & 30D).

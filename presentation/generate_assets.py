#!/usr/bin/env python3
"""Process official ENSAE logo, topic cover photo, 4 minimalist icons, and Calibri charts."""

from __future__ import annotations

import os
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import cairosvg
import matplotlib
from matplotlib import font_manager

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
RAW_DIR = ASSETS_DIR / "raw"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

CALIBRI_DIR = Path("/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts")
for fname in ("Calibri.ttf", "Calibrib.ttf", "Calibrii.ttf", "Calibriz.ttf"):
    fp = CALIBRI_DIR / fname
    if fp.exists():
        font_manager.fontManager.addfont(str(fp))


def _fmt2(val: float) -> str:
    """Format float to 2 decimals using standard half-up rounding."""
    return str(Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def process_ensae_logo(out_path: Path) -> None:
    """Trim whitespace around official ENSAE Paris / IP Paris PNG logo cleanly."""
    src = RAW_DIR / "LOGO-ENSAE.png"
    im = Image.open(src).convert("RGBA")
    arr = np.array(im)
    # Detect foreground pixels (non-transparent AND not pure white)
    alpha_mask = arr[:, :, 3] > 15
    non_white = (arr[:, :, 0] < 245) | (arr[:, :, 1] < 245) | (arr[:, :, 2] < 245)
    fg = alpha_mask & non_white
    ys, xs = np.where(fg)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    # Add 3% clean padding
    pad = int(0.03 * max(x1 - x0, y1 - y0))
    cropped = im.crop((
        max(0, x0 - pad),
        max(0, y0 - pad),
        min(im.width, x1 + pad),
        min(im.height, y1 + pad),
    ))
    # Make near-white background transparent so it blends cleanly on slides
    carr = np.array(cropped)
    is_bg = (carr[:, :, 0] > 246) & (carr[:, :, 1] > 246) & (carr[:, :, 2] > 246)
    carr[is_bg, 3] = 0
    Image.fromarray(carr, mode="RGBA").save(out_path)


def process_cover_banner(out_path: Path) -> None:
    """Crop Paris La Defense financial skyline panorama cleanly to 2400x640 (3.75:1)."""
    src = RAW_DIR / "Panorama_La_Defense.jpg"
    im = Image.open(src).convert("RGB")
    # 2206 * 3.75 = 8272 px wide out of 13187 px; centering=(0.56, 0.50) captures
    # Grande Arche, central financial towers, and the Eiffel Tower in the distance.
    banner = ImageOps.fit(
        im,
        (2400, 640),
        method=Image.Resampling.LANCZOS,
        centering=(0.56, 0.50),
    )
    banner.save(out_path, quality=95)


def generate_icons() -> None:
    """Generate four minimalist navy line-art icons for Slide 4's 4-role architecture."""
    # Icon 1: Data & Empirical Replication (3 source feeds -> unified dataset)
    svg_data = """<svg xmlns="http://www.w3.org/2000/svg" width="300" height="300" viewBox="0 0 300 300">
  <g fill="none" stroke="#002752" stroke-width="7" stroke-linecap="round" stroke-linejoin="round">
    <rect x="24" y="42" width="66" height="52" rx="8"/>
    <line x1="38" y1="60" x2="76" y2="60"/>
    <line x1="38" y1="76" x2="66" y2="76"/>

    <rect x="117" y="42" width="66" height="52" rx="8"/>
    <line x1="131" y1="60" x2="169" y2="60"/>
    <line x1="131" y1="76" x2="159" y2="76"/>

    <rect x="210" y="42" width="66" height="52" rx="8"/>
    <line x1="224" y1="60" x2="262" y2="60"/>
    <line x1="224" y1="76" x2="252" y2="76"/>

    <path d="M 57 94 V 126 L 136 164"/>
    <path d="M 150 94 V 164"/>
    <path d="M 243 94 V 126 L 164 164"/>

    <rect x="64" y="168" width="172" height="90" rx="10"/>
    <line x1="64" y1="198" x2="236" y2="198"/>
    <line x1="86" y1="220" x2="214" y2="220"/>
    <line x1="86" y1="238" x2="188" y2="238"/>
  </g>
</svg>"""
    cairosvg.svg2png(bytestring=svg_data.encode("utf-8"), write_to=str(ASSETS_DIR / "icon_data.png"))

    # Icon 2: Bootstrap Particle Filter & Dynamic Tracking
    svg_filter = """<svg xmlns="http://www.w3.org/2000/svg" width="300" height="300" viewBox="0 0 300 300">
  <g fill="none" stroke="#002752" stroke-width="7" stroke-linecap="round" stroke-linejoin="round">
    <rect x="34" y="54" width="204" height="148" rx="12"/>
    <polyline points="54,152 84,140 108,158 134,88 158,136 188,118 216,128" stroke="#008BD2"/>
    <circle cx="134" cy="112" r="4" fill="#002752"/>
    <circle cx="150" cy="116" r="4" fill="#002752"/>
    <circle cx="122" cy="126" r="4" fill="#002752"/>
    <circle cx="192" cy="186" r="48" fill="#F4F7FB" stroke="#002752"/>
    <polyline points="164,196 180,174 196,192 218,166" stroke="#008BD2"/>
    <line x1="228" y1="222" x2="264" y2="258" stroke-width="10"/>
  </g>
</svg>"""
    cairosvg.svg2png(bytestring=svg_filter.encode("utf-8"), write_to=str(ASSETS_DIR / "icon_filter.png"))

    # Icon 3: Iterated Filtering (IF2): iterative cooling / swarm convergence
    svg_model = """<svg xmlns="http://www.w3.org/2000/svg" width="300" height="300" viewBox="0 0 300 300">
  <g fill="none" stroke="#002752" stroke-width="7" stroke-linecap="round" stroke-linejoin="round">
    <path d="M 58 64 H 40 V 214 H 58"/>
    <path d="M 164 64 H 182 V 214 H 164"/>
    <circle cx="72" cy="94" r="9" fill="#002752"/>
    <circle cx="111" cy="139" r="9" fill="#002752"/>
    <circle cx="150" cy="184" r="9" fill="#002752"/>
    <circle cx="72" cy="139" r="9" stroke="#008BD2"/>
    <circle cx="72" cy="184" r="9" stroke="#008BD2"/>
    <circle cx="111" cy="184" r="9" stroke="#008BD2"/>
    <line x1="105" y1="94" x2="117" y2="94"/>
    <line x1="144" y1="94" x2="156" y2="94"/>
    <line x1="144" y1="139" x2="156" y2="139"/>
    <line x1="196" y1="139" x2="222" y2="139"/>
    <polyline points="212,128 224,139 212,150"/>
    <rect x="230" y="96" width="48" height="86" rx="8"/>
    <line x1="242" y1="120" x2="266" y2="120" stroke="#008BD2"/>
    <line x1="242" y1="140" x2="266" y2="140"/>
    <line x1="242" y1="160" x2="266" y2="160" stroke="#008BD2"/>
    <circle cx="84" cy="252" r="10"/>
    <circle cx="150" cy="252" r="10"/>
    <circle cx="216" cy="252" r="10"/>
    <line x1="94" y1="252" x2="136" y2="252"/>
    <line x1="160" y1="252" x2="202" y2="252"/>
  </g>
</svg>"""
    cairosvg.svg2png(bytestring=svg_model.encode("utf-8"), write_to=str(ASSETS_DIR / "icon_model.png"))

    # Icon 4: Bayesian PMCMC / SMC^2 posterior distribution & parameter inference
    svg_estimate = """<svg xmlns="http://www.w3.org/2000/svg" width="300" height="300" viewBox="0 0 300 300">
  <g fill="none" stroke="#002752" stroke-width="7" stroke-linecap="round" stroke-linejoin="round">
    <line x1="40" y1="224" x2="260" y2="224"/>
    <line x1="40" y1="74" x2="40" y2="224"/>
    <path d="M 52 214 C 95 210, 118 145, 150 145 C 182 145, 205 210, 248 214"
          stroke="#7A93AC" stroke-dasharray="10,9"/>
    <path d="M 64 218 C 110 218, 128 74, 150 74 C 172 74, 190 218, 236 218"
          stroke="#002752"/>
    <line x1="150" y1="74" x2="150" y2="224" stroke="#008BD2" stroke-dasharray="6,6"/>
    <circle cx="150" cy="74" r="8" fill="#008BD2" stroke="#002752"/>
    <circle cx="90" cy="256" r="8"/>
    <circle cx="150" cy="256" r="8" fill="#002752"/>
    <circle cx="210" cy="256" r="8"/>
    <line x1="98" y1="256" x2="142" y2="256"/>
    <line x1="158" y1="256" x2="202" y2="256"/>
  </g>
</svg>"""
    cairosvg.svg2png(bytestring=svg_estimate.encode("utf-8"), write_to=str(ASSETS_DIR / "icon_estimate.png"))

    # Muted gray-slate variants for upcoming Phase III & IV placeholder cards on Slide 4
    svg_if2_muted = svg_model.replace("#002752", "#8A9BB0").replace("#008BD2", "#A3B3C6")
    cairosvg.svg2png(bytestring=svg_if2_muted.encode("utf-8"), write_to=str(ASSETS_DIR / "icon_if2_muted.png"))

    svg_bayes_muted = svg_estimate.replace("#002752", "#8A9BB0").replace("#008BD2", "#A3B3C6").replace("#7A93AC", "#B0BECB")
    cairosvg.svg2png(bytestring=svg_bayes_muted.encode("utf-8"), write_to=str(ASSETS_DIR / "icon_bayes_muted.png"))


def render_equation(latex: str, out_path: Path, fontsize: float = 15.0, color: str = "#002752") -> None:
    """Render a crisp transparent high-DPI display equation PNG via Matplotlib mathtext."""
    plt.rcParams["mathtext.fontset"] = "stixsans"
    fig = plt.figure(figsize=(8.0, 0.9), dpi=400)
    fig.patch.set_alpha(0.0)
    fig.text(0.5, 0.5, latex, ha="center", va="center", fontsize=fontsize, color=color)
    fig.savefig(out_path, dpi=400, transparent=True, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def generate_equations() -> None:
    """Compile all presentation display formulas at ONE uniform 18.5 pt size into 400-DPI transparent PNGs."""
    eq_fs = 18.5
    render_equation(
        r"$y_t = L_t V_t^{1/2} e_t,\quad e_t \sim \mathrm{iid}\ \mathcal{N}_p(0, I_p),\quad \Sigma_t = L_t V_t L_t^\top$",
        ASSETS_DIR / "eq_chmsv_obs.png",
        fontsize=eq_fs,
        color="#002752",
    )
    render_equation(
        r"$h_{i,t} = \mu_i + \phi_i(h_{i,t-1} - \mu_i) + \eta_{i,t}$"
        "\n"
        r"$q_{ij,t} = \mu_{ij} + \phi_{ij}(q_{ij,t-1} - \mu_{ij}) + \upsilon_{ij,t}$",
        ASSETS_DIR / "eq_chmsv_ar1.png",
        fontsize=eq_fs,
        color="#002752",
    )
    render_equation(
        r"$\sigma_{i,t} = \sqrt{\Sigma_{t,ii}},\qquad \rho_{ij,t} = \frac{\Sigma_{t,ij}}{\sqrt{\Sigma_{t,ii}\,\Sigma_{t,jj}}}$",
        ASSETS_DIR / "eq_chmsv_corr.png",
        fontsize=eq_fs,
        color="#002752",
    )
    render_equation(
        r"$\mathrm{ESS}_t = \left(\sum_{n=1}^{N}(W_t^n)^2\right)^{-1} < \gamma N$",
        ASSETS_DIR / "eq_bpf_ess.png",
        fontsize=eq_fs,
        color="#002752",
    )
    render_equation(
        r"$\eta_t^{n} \sim \mathcal{N}\!\left(\eta_{t-1}^{n},\, \sigma_{m,t}^2 I\right),\qquad \sigma_{m,t} = \sigma_0\,\alpha^{(m + t/T)/50}$",
        ASSETS_DIR / "eq_if2_cool.png",
        fontsize=eq_fs,
        color="#002752",
    )
    render_equation(
        r"$p(\theta \mid y_{1:T}) \propto p(\theta)\,\hat{p}_N(y_{1:T} \mid \theta)$",
        ASSETS_DIR / "eq_bayes_post.png",
        fontsize=eq_fs,
        color="#002752",
    )


def generate_slide5_stats_chart(out_path: Path) -> None:
    """Create crisp 2-panel Calibri bar chart comparing St. Dev. and Kurtosis across 4 assets."""
    assets = ["SPX", "Gold", "BTC", "ETH"]
    stdevs = [1.374, 0.926, 4.302, 5.693]
    kurtosis = [16.221, 6.528, 8.485, 8.553]

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Calibri", "DejaVu Sans"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.75), dpi=300)
    fig.patch.set_facecolor("white")

    x = np.arange(len(assets))
    w = 0.56

    colors_1 = ["#4E7496", "#4E7496", "#002752", "#002752"]
    bars1 = ax1.bar(x, stdevs, width=w, color=colors_1, edgecolor="none", zorder=3)
    ax1.set_title("Daily Return St. Dev. (%)", fontsize=13.1, fontweight="bold", color="#002752", pad=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(assets, fontsize=12.1, fontweight="bold", color="#1E293B")
    ax1.set_ylim(0, 6.9)
    ax1.yaxis.grid(True, linestyle="--", linewidth=0.6, color="#CBD5E1", alpha=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color("#94A3B8")
    ax1.spines["bottom"].set_color("#94A3B8")
    ax1.tick_params(axis="y", labelsize=11.6, colors="#475569")
    for b, val in zip(bars1, stdevs):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            val + 0.16,
            _fmt2(val),
            ha="center",
            va="bottom",
            fontsize=11.6,
            fontweight="bold",
            color="#002752",
        )

    colors_2 = ["#002752", "#4E7496", "#4E7496", "#4E7496"]
    bars2 = ax2.bar(x, kurtosis, width=w, color=colors_2, edgecolor="none", zorder=3)
    ax2.set_title("Return Kurtosis (COVID Tail)", fontsize=13.1, fontweight="bold", color="#002752", pad=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(assets, fontsize=12.1, fontweight="bold", color="#1E293B")
    ax2.set_ylim(0, 19.5)
    ax2.yaxis.grid(True, linestyle="--", linewidth=0.6, color="#CBD5E1", alpha=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#94A3B8")
    ax2.spines["bottom"].set_color("#94A3B8")
    ax2.tick_params(axis="y", labelsize=11.6, colors="#475569")
    for b, val in zip(bars2, kurtosis):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            val + 0.45,
            _fmt2(val),
            ha="center",
            va="bottom",
            fontsize=11.6,
            fontweight="bold",
            color="#002752",
        )

    fig.tight_layout(pad=0.9)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def generate_slide10_clt_chart(out_path: Path) -> None:
    """Create CLT N^{-1/2} scaling bar + theoretical curve chart in Calibri."""
    n_vals = np.array([250, 500, 1000, 2000], dtype=float)
    std_emp = np.array([7.5588, 5.2768, 3.6621, 2.8856])
    std_theory = std_emp[0] * np.sqrt(n_vals[0] / n_vals)

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Calibri", "DejaVu Sans"]

    fig, ax = plt.subplots(figsize=(6.0, 3.05), dpi=300)
    fig.patch.set_facecolor("white")

    x = np.arange(len(n_vals))
    bars = ax.bar(
        x,
        std_emp,
        width=0.48,
        color="#002752",
        label="Empirical Std(log L) (10 runs)",
        zorder=3,
    )
    ax.plot(
        x,
        std_theory,
        color="#D97706",
        linestyle="--",
        marker="o",
        markersize=5,
        linewidth=2.0,
        label=r"Theoretical $\mathcal{O}(N^{-1/2})$ CLT Scaling",
        zorder=4,
    )

    ax.set_title(
        "Simulated 4-Asset CLT Variance Decay",
        fontsize=13.1,
        fontweight="bold",
        color="#002752",
        pad=8,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([f"N = {int(n)}" for n in n_vals], fontsize=12.1, fontweight="bold", color="#1E293B")
    ax.set_ylabel("Std of log L", fontsize=12.1, fontweight="bold", color="#1E293B")
    ax.set_ylim(0, 9.6)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.6, color="#CBD5E1", alpha=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(axis="y", labelsize=11.6, colors="#475569")

    for b, val, th in zip(bars, std_emp, std_theory):
        ax.text(
            b.get_x() + b.get_width() / 2,
            max(val, th) + 0.34,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=11.6,
            fontweight="bold",
            color="#002752",
        )

    ax.legend(loc="upper right", fontsize=11.1, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")
    fig.tight_layout(pad=0.8)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def generate_slide15_if2_chart(out_path: Path) -> None:
    """Create 2-panel Calibri chart summarizing Real 4-Asset IF2 trajectory & 10-run recovery."""
    import json
    import pandas as pd

    results_dir = ASSETS_DIR.parent.parent / "results"
    ll_df = pd.read_csv(results_dir / "if2_real4_loglik_history.csv")
    with open(results_dir / "if2_real4_summary.json", encoding="utf-8") as f:
        summary = json.load(f)

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Calibri", "DejaVu Sans"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.7, 3.25), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.15, 0.95]})
    fig.patch.set_facecolor("white")

    # Left panel: Real 4-Asset IF2 log-likelihood trajectory
    iters = ll_df["iteration"].to_numpy()
    lls = ll_df["log_likelihood"].to_numpy()
    ax1.plot(iters, lls, color="#002752", linewidth=1.7, label="IF2 Pass log L", zorder=3)
    ax1.axhline(
        summary["log_mean_exp"],
        color="#008BD2",
        linestyle=":",
        linewidth=1.6,
        label=f"Fixed-PF ({summary['log_mean_exp']:.1f})",
        zorder=4,
    )
    ax1.axhline(
        summary["paper_log_lik"],
        color="#D97706",
        linestyle="--",
        linewidth=1.6,
        label=f"Paper MLE ({summary['paper_log_lik']:.1f})",
        zorder=2,
    )
    ax1.set_title("Real 4-Asset IF2 Trajectory", fontsize=13.5, fontweight="bold", color="#002752", pad=8)
    ax1.set_xlabel("IF2 Iteration", fontsize=12.0, fontweight="bold", color="#1E293B")
    ax1.set_ylabel("Log-Likelihood", fontsize=12.0, fontweight="bold", color="#1E293B")
    ax1.set_xlim(0, 205)
    ax1.set_ylim(-10080, -9825)
    ax1.yaxis.grid(True, linestyle="--", linewidth=0.6, color="#CBD5E1", alpha=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color("#94A3B8")
    ax1.spines["bottom"].set_color("#94A3B8")
    ax1.tick_params(labelsize=11.0, colors="#475569")
    ax1.legend(loc="lower right", fontsize=9.6, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    # Middle panel: Visual ME Range comparison (Our Repo vs. Paper Table 3)
    g_labels_y = ["Log-Vol mu", "Log-Vol phi", "Log-Vol sig", "Cholesky q"]
    repo_lo = [-0.16, -0.16, -0.02, -0.31]
    repo_hi = [0.16, 0.03, 0.10, 0.31]
    paper_lo = [-0.23, -0.02, -0.05, -0.19]
    paper_hi = [0.17, 0.08, 0.10, 0.16]
    y_pos = np.arange(len(g_labels_y))

    ax2.axvline(0.0, color="#64748B", linestyle="--", linewidth=1.0, zorder=1)
    for yi in y_pos:
        ax2.plot([repo_lo[yi], repo_hi[yi]], [yi - 0.13, yi - 0.13], color="#002752", lw=4.0, solid_capstyle="round",
                 label="Repo ME Range" if yi == 0 else None, zorder=3)
        ax2.plot([paper_lo[yi], paper_hi[yi]], [yi + 0.13, yi + 0.13], color="#D97706", lw=4.0, solid_capstyle="round",
                 label="Paper ME Range" if yi == 0 else None, zorder=3)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(g_labels_y, fontsize=10.5, fontweight="bold", color="#1E293B")
    ax2.invert_yaxis()
    ax2.set_xlim(-0.36, 0.36)
    ax2.set_xlabel("Mean Error (ME) Range", fontsize=12.0, fontweight="bold", color="#1E293B")
    ax2.set_title("Bias Range vs. Paper", fontsize=13.5, fontweight="bold", color="#002752", pad=8)
    ax2.xaxis.grid(True, linestyle="--", linewidth=0.6, color="#CBD5E1", alpha=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#94A3B8")
    ax2.spines["bottom"].set_color("#94A3B8")
    ax2.tick_params(axis="x", labelsize=11.0, colors="#475569")
    ax2.legend(loc="lower right", fontsize=9.4, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    # Right panel: 4-Asset Simulated Recovery (10 runs) grouped Mean RMSE
    groups = summary["recovery_groups"]
    g_keys = ["log_vol_mu", "log_vol_phi", "log_vol_sigma", "cholesky"]
    g_labels = ["Vol mu", "Vol phi", "Vol sig", "Chol q"]
    mean_rmse = [groups[k]["mean_rmse"] for k in g_keys]

    x = np.arange(len(g_keys))
    bars = ax3.bar(x, mean_rmse, width=0.52, color=["#002752", "#008BD2", "#4E7496", "#002752"], zorder=3)
    ax3.set_title("10-Run Mean RMSE", fontsize=13.5, fontweight="bold", color="#002752", pad=8)
    ax3.set_xticks(x)
    ax3.set_xticklabels(g_labels, fontsize=10.5, fontweight="bold", color="#1E293B")
    ax3.set_ylabel("Mean RMSE", fontsize=12.0, fontweight="bold", color="#1E293B")
    ax3.set_ylim(0, 0.335)
    ax3.yaxis.grid(True, linestyle="--", linewidth=0.6, color="#CBD5E1", alpha=0.8, zorder=0)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.spines["left"].set_color("#94A3B8")
    ax3.spines["bottom"].set_color("#94A3B8")
    ax3.tick_params(axis="y", labelsize=11.0, colors="#475569")
    for b in bars:
        val = b.get_height()
        ax3.text(
            b.get_x() + b.get_width() / 2,
            val + 0.008,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color="#002752",
        )

    fig.tight_layout(pad=0.9)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def generate_slide16_pmmh_chart(out_path: Path) -> None:
    """Create multi-panel Calibri diagnostic chart for Slide 16 (9D CIs + 30D PF noise & R-hat)."""
    import pandas as pd

    role4_dir = ASSETS_DIR.parent.parent / "results" / "role4"
    sim_df = pd.read_csv(role4_dir / "sim2" / "summary.csv")
    noise_df = pd.read_csv(role4_dir / "real4" / "likelihood_noise.csv")
    real_df = pd.read_csv(role4_dir / "real4" / "summary.csv")

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Calibri", "DejaVu Sans"]

    fig = plt.figure(figsize=(6.2, 5.15), dpi=300)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.42, wspace=0.34)

    # Top panel: 2-asset PMMH 95% credible intervals vs. truth
    ax_top = fig.add_subplot(gs[0, :])
    params = sim_df["parameter"].tolist()
    y_pos = np.arange(len(params))
    means = sim_df["PMMH_mean"].to_numpy()
    q025 = sim_df["q025"].to_numpy()
    q975 = sim_df["q975"].to_numpy()
    truth = sim_df["reference"].to_numpy()

    ax_top.hlines(y_pos, q025, q975, color="#008BD2", lw=2.4, label="95% Credible Interval", zorder=2)
    ax_top.plot(means, y_pos, "o", color="#002752", ms=5.0, label="PMMH Posterior Mean", zorder=3)
    ax_top.plot(truth, y_pos, "D", color="#D97706", ms=4.5, label="Simulation Truth", zorder=4)
    ax_top.axvline(0.0, color="#94A3B8", linestyle=":", lw=0.8, zorder=1)
    ax_top.set_yticks(y_pos)
    ax_top.set_yticklabels(params, fontsize=12.0, fontweight="bold", color="#1E293B")
    ax_top.invert_yaxis()
    ax_top.set_title("Simulated 2-Asset PMMH (95% CIs vs. Truth, 6 Chains)", fontsize=12.6, fontweight="bold", color="#002752", pad=6)
    ax_top.set_xlabel("Parameter Value", fontsize=11.1, fontweight="bold", color="#1E293B")
    ax_top.xaxis.grid(True, linestyle="--", lw=0.6, color="#CBD5E1", alpha=0.8, zorder=0)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.spines["left"].set_color("#94A3B8")
    ax_top.spines["bottom"].set_color("#94A3B8")
    ax_top.tick_params(axis="x", labelsize=10.6, colors="#475569")
    ax_top.legend(loc="lower left", fontsize=10.0, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    # Bottom-left: 4-asset PF likelihood noise across N
    ax_bl = fig.add_subplot(gs[1, 0])
    x_n = np.arange(len(noise_df))
    sds = noise_df["sd_log_likelihood"].to_numpy()
    bars = ax_bl.bar(x_n, sds, width=0.52, color="#002752", zorder=3)
    ax_bl.axhline(1.5, color="#D97706", linestyle="--", lw=1.4, label="Target Std ~ 1.5", zorder=4)
    for b, val in zip(bars, sds):
        ax_bl.text(b.get_x() + b.get_width() / 2, val + 0.35, f"{val:.1f}", ha="center", va="bottom", fontsize=10.2, fontweight="bold", color="#002752")
    ax_bl.set_xticks(x_n)
    ax_bl.set_xticklabels([f"N={int(n)}" for n in noise_df["N"]], fontsize=10.4, fontweight="bold", color="#1E293B")
    ax_bl.set_ylim(0, max(sds) * 1.18)
    ax_bl.set_title("Real 4-Asset PF Noise", fontsize=12.2, fontweight="bold", color="#002752", pad=6)
    ax_bl.set_ylabel("Std(log L)", fontsize=12.0, fontweight="bold", color="#1E293B")
    ax_bl.yaxis.grid(True, linestyle="--", lw=0.6, color="#CBD5E1", alpha=0.8, zorder=0)
    ax_bl.spines["top"].set_visible(False)
    ax_bl.spines["right"].set_visible(False)
    ax_bl.spines["left"].set_color("#94A3B8")
    ax_bl.spines["bottom"].set_color("#94A3B8")
    ax_bl.tick_params(axis="y", labelsize=10.6, colors="#475569")
    ax_bl.legend(loc="upper right", fontsize=9.6, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    # Bottom-right: Real 4-asset split R-hat distribution (30 params)
    ax_br = fig.add_subplot(gs[1, 1])
    rhats = real_df["split_Rhat"].to_numpy()
    med_rh = float(np.median(rhats))
    ax_br.hist(rhats, bins=10, color="#008BD2", alpha=0.85, edgecolor="white", zorder=3)
    ax_br.axvline(med_rh, color="#002752", linestyle="--", lw=1.5, label=f"Median {med_rh:.2f}", zorder=4)
    ax_br.axvline(1.1, color="#D97706", linestyle=":", lw=1.4, label="Conv. < 1.1", zorder=4)
    ax_br.set_title("30D Split R-hat Spread", fontsize=12.2, fontweight="bold", color="#002752", pad=6)
    ax_br.set_xlabel("Split R-hat", fontsize=12.0, fontweight="bold", color="#1E293B")
    ax_br.set_ylabel("Param Count", fontsize=12.0, fontweight="bold", color="#1E293B")
    ax_br.yaxis.grid(True, linestyle="--", lw=0.6, color="#CBD5E1", alpha=0.8, zorder=0)
    ax_br.spines["top"].set_visible(False)
    ax_br.spines["right"].set_visible(False)
    ax_br.spines["left"].set_color("#94A3B8")
    ax_br.spines["bottom"].set_color("#94A3B8")
    ax_br.tick_params(labelsize=10.6, colors="#475569")
    ax_br.legend(loc="upper right", fontsize=9.6, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    fig.tight_layout(pad=0.7)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def generate_slide17_comparison_chart(out_path: Path) -> None:
    """Create 2-panel Calibri chart comparing IF2 MLE vs. PMMH across 2-asset & 4-asset."""
    import json

    role4_dir = ASSETS_DIR.parent.parent / "results" / "role4"
    with open(role4_dir / "role4_summary.json", encoding="utf-8") as f:
        master = json.load(f)

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Calibri", "DejaVu Sans"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.3, 5.15), dpi=300, gridspec_kw={"height_ratios": [1.18, 1.0], "hspace": 0.44})
    fig.patch.set_facecolor("white")

    # Top panel: 2-asset |Estimate - Truth| across all 9 parameters
    comp = master["sim2"]["parameter_comparison"]
    p_names = [row["parameter"] for row in comp]
    if2_err = [row["if2_abs_err"] for row in comp]
    pmmh_err = [row["pmmh_abs_err"] for row in comp]
    x = np.arange(len(p_names))
    w = 0.36
    ax1.bar(x - w / 2, if2_err, width=w, color="#002752", label=f"IF2 MLE (MAE {master['sim2']['if2_mean_abs_err']:.3f})", zorder=3)
    ax1.bar(x + w / 2, pmmh_err, width=w, color="#008BD2", label=f"PMMH Mean (MAE {master['sim2']['pmmh_mean_abs_err']:.3f})", zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(p_names, fontsize=10.8, fontweight="bold", color="#1E293B")
    ax1.set_ylim(0, max(max(if2_err), max(pmmh_err)) * 1.24)
    ax1.set_title("Simulated 2-Asset Parameter Error: IF2 vs. PMMH", fontsize=12.8, fontweight="bold", color="#002752", pad=6)
    ax1.set_ylabel("|Estimate - Truth|", fontsize=12.0, fontweight="bold", color="#1E293B")
    ax1.yaxis.grid(True, linestyle="--", lw=0.6, color="#CBD5E1", alpha=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color("#94A3B8")
    ax1.spines["bottom"].set_color("#94A3B8")
    ax1.tick_params(axis="y", labelsize=10.6, colors="#475569")
    ax1.legend(loc="upper right", fontsize=10.4, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    # Bottom panel: Real 4-asset fixed-PF logmeanexp (N=2,000, 10 runs)
    ll_rows = master["real4"]["likelihood_comparison"]
    order_map = {"Paper Table 2": 0, "IF2 MLE": 1, "PMMH posterior mean": 2}
    ll_sorted = sorted(ll_rows, key=lambda r: order_map.get(r["method"], 99))
    labels = ["Paper MLE\n(Baseline)", "IF2 MLE\n(Converged 30D)", "PMMH Pooled\n(Exploratory 30D)"]
    vals = [float(r["logmeanexp"]) for r in ll_sorted]
    base_y = -10000.0
    heights = [v - base_y for v in vals]
    colors = ["#D97706", "#002752", "#008BD2"]
    xb = np.arange(len(labels))
    bars2 = ax2.bar(xb, heights, bottom=base_y, width=0.46, color=colors, zorder=3)
    for b, val in zip(bars2, vals):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            val + 4.5,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=11.2,
            fontweight="bold",
            color="#002752",
        )
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels, fontsize=12.0, fontweight="bold", color="#1E293B")
    ax2.set_ylim(base_y, -9795.0)
    ax2.set_title("Real 4-Asset Fixed-PF Log-Likelihood (N = 2,000, 10 Runs)", fontsize=12.8, fontweight="bold", color="#002752", pad=6)
    ax2.set_ylabel("logmeanexp (Higher = Better)", fontsize=12.0, fontweight="bold", color="#1E293B")
    ax2.yaxis.grid(True, linestyle="--", lw=0.6, color="#CBD5E1", alpha=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#94A3B8")
    ax2.spines["bottom"].set_color("#94A3B8")
    ax2.tick_params(axis="y", labelsize=10.6, colors="#475569")

    fig.tight_layout(pad=0.8)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def generate_slide6_resampling_chart(out_path: Path) -> None:
    """Create 2-panel Calibri chart comparing Adaptive vs. Every-Step Resampling & Paper Table 2."""
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Calibri", "DejaVu Sans"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 3.05), dpi=300)
    fig.patch.set_facecolor("white")

    # Left panel: Single-Run Std(log L) in 10D Real Data (N=1,000)
    modes = ["Adaptive\n(gamma=0.5)", "Every-Step\n(gamma=1.0)"]
    stds = [9.11, 4.16]
    bars1 = ax1.bar([0, 1], stds, width=0.50, color=["#4E7496", "#002752"], zorder=3)
    for b, val in zip(bars1, stds):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            val + 0.30,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=12.1,
            fontweight="bold",
            color="#002752",
        )
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(modes, fontsize=12.0, fontweight="bold", color="#1E293B")
    ax1.set_ylim(0, 11.2)
    ax1.set_title("Real 4-Asset Std(log L)", fontsize=13.2, fontweight="bold", color="#002752", pad=7)
    ax1.set_ylabel("Std(log L)", fontsize=12.0, fontweight="bold", color="#1E293B")
    ax1.yaxis.grid(True, linestyle="--", lw=0.6, color="#CBD5E1", alpha=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color("#94A3B8")
    ax1.spines["bottom"].set_color("#94A3B8")
    ax1.tick_params(axis="y", labelsize=11.0, colors="#475569")

    # Right panel: Real 4-Asset logmeanexp vs. Paper Table 2 (with SE error bars)
    labels = ["Adap.\n(0.5)", "Step\n(1.0)", "Paper\nMLE"]
    vals = [-9962.88, -9975.17, -9972.73]
    errs = [6.24, 1.12, 0.65]
    x = np.arange(len(labels))
    cols = ["#4E7496", "#002752", "#D97706"]
    for xi, v, e, c in zip(x, vals, errs, cols):
        ax2.errorbar(
            xi, v, yerr=e, fmt="o", markersize=7.5, color=c, ecolor=c,
            elinewidth=2.0, capsize=5, capthick=1.6, zorder=4
        )
        ax2.text(
            xi, v + e + 1.4, f"{v:.1f}\n(+/-{e:.2f})",
            ha="center", va="bottom", fontsize=10.4, fontweight="bold", color="#002752"
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=12.0, fontweight="bold", color="#1E293B")
    ax2.set_xlim(-0.5, 2.5)
    ax2.set_ylim(-9984, -9948)
    ax2.set_title("Log-Lik. vs. Paper (N=1,000)", fontsize=13.2, fontweight="bold", color="#002752", pad=7)
    ax2.set_ylabel("logmeanexp (pomp)", fontsize=12.0, fontweight="bold", color="#1E293B")
    ax2.yaxis.grid(True, linestyle="--", lw=0.6, color="#CBD5E1", alpha=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#94A3B8")
    ax2.spines["bottom"].set_color("#94A3B8")
    ax2.tick_params(axis="y", labelsize=10.6, colors="#475569")

    fig.tight_layout(pad=0.8)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)



def generate_presentation_empirical_plots() -> None:
    """Generate crisp presentation-scaled (large Calibri fonts) empirical & tracking plots."""
    import sys
    import matplotlib.dates as mdates
    root_dir = Path(__file__).resolve().parent.parent
    if str(root_dir) not in sys.path:
        sys.path.insert(0, str(root_dir))
    from src.base_model import load_real_dataset, load_simulated_chmsv_dataset, ChMSV4Asset
    from src.filtering import run_bootstrap_filter

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Calibri", "DejaVu Sans"]

    # --- 1. Presentation Fig 1: Prices & Log-Returns ---
    real_data = load_real_dataset(p=4)
    dates = real_data["dates"]
    prices = real_data["prices"]
    y_obs = real_data["y_obs"]
    assets = real_data["asset_names"]
    colors = ["#1F4E79", "#B8860B", "#D95F02", "#5E3C99"]

    fig, axes = plt.subplots(4, 2, figsize=(7.8, 5.5), sharex="col", dpi=300)
    fig.patch.set_facecolor("white")
    for i, (asset, col) in enumerate(zip(assets, colors)):
        ax_p, ax_r = axes[i, 0], axes[i, 1]
        ax_p.plot(dates, prices[:, i], color=col, lw=1.2)
        ax_p.set_ylabel(asset, fontsize=14.5, fontweight="bold", color="#002752", labelpad=6)
        ax_p.grid(True, alpha=0.25)
        ax_p.tick_params(labelsize=10.5, colors="#334155")
        ax_p.spines["top"].set_visible(False)
        ax_p.spines["right"].set_visible(False)

        ax_r.plot(dates, y_obs[:, i], color="#1E293B", lw=0.75)
        ax_r.set_ylabel(f"y_{i+1},t", fontsize=12.5, fontweight="bold", color="#334155")
        ax_r.grid(True, alpha=0.25)
        ax_r.tick_params(labelsize=10.5, colors="#334155")
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["right"].set_visible(False)

    axes[0, 0].set_title("Asset Prices (USD / Index)", fontsize=14.0, fontweight="bold", color="#002752", pad=6)
    axes[0, 1].set_title("Daily Log-Returns x 100 (T = 1,258)", fontsize=14.0, fontweight="bold", color="#002752", pad=6)
    for ax in (axes[-1, 0], axes[-1, 1]):
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.tick_params(axis="x", labelsize=10.5)
    fig.tight_layout(pad=0.6)
    fig.savefig(ASSETS_DIR / "pres_fig1.png", dpi=300, facecolor="white")
    plt.close(fig)

    # --- 2. Presentation Simulated Tracking Benchmark (4-Asset BPF) ---
    sim4 = load_simulated_chmsv_dataset(p=4)
    bpf_sim = run_bootstrap_filter(sim4["y_obs"], model=ChMSV4Asset(), p=4, N=1000, ESSrmin=0.5, seed=42)
    t_idx = np.arange(sim4["T"])
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    # SPX Vol
    ax = axes[0, 0]
    ax.fill_between(t_idx, bpf_sim["stdev_q05"][:, 0], bpf_sim["stdev_q95"][:, 0], color="#1F4E79", alpha=0.22, label="90% CI")
    ax.plot(t_idx, bpf_sim["stdev_filtered"][:, 0], color="#1F4E79", lw=1.0, label="Filtered")
    ax.plot(t_idx, sim4["stdev_true"][:, 0], "k--", lw=0.8, alpha=0.8, label="True")
    ax.set_title("SPX Volatility (RMSE 0.180)", fontsize=13.2, fontweight="bold", color="#002752")
    ax.set_ylabel("Stdev", fontsize=12.0, fontweight="bold")
    ax.legend(fontsize=8.8, loc="upper right", frameon=True, framealpha=0.85)
    ax.grid(True, alpha=0.25); ax.tick_params(labelsize=10.5)

    # Gold Vol
    ax = axes[0, 1]
    ax.fill_between(t_idx, bpf_sim["stdev_q05"][:, 1], bpf_sim["stdev_q95"][:, 1], color="#B8860B", alpha=0.22, label="90% CI")
    ax.plot(t_idx, bpf_sim["stdev_filtered"][:, 1], color="#B8860B", lw=1.0, label="Filtered")
    ax.plot(t_idx, sim4["stdev_true"][:, 1], "k--", lw=0.8, alpha=0.8, label="True")
    ax.set_title("Gold Volatility (RMSE 0.379)", fontsize=13.2, fontweight="bold", color="#002752")
    ax.set_ylabel("Stdev", fontsize=12.0, fontweight="bold")
    ax.legend(fontsize=8.8, loc="upper right", frameon=True, framealpha=0.85)
    ax.grid(True, alpha=0.25); ax.tick_params(labelsize=10.5)

    # SPX-Gold Corr
    ax = axes[1, 0]
    ax.fill_between(t_idx, bpf_sim["corr_q05"][:, 0], bpf_sim["corr_q95"][:, 0], color="#5E3C99", alpha=0.22, label="90% CI")
    ax.plot(t_idx, bpf_sim["corr_filtered"][:, 0], color="#5E3C99", lw=1.0, label="Filtered")
    ax.plot(t_idx, sim4["corr_true"][:, 0], "k--", lw=0.8, alpha=0.8, label="True")
    ax.set_title("SPX-Gold Correlation (RMSE 0.026)", fontsize=13.2, fontweight="bold", color="#002752")
    ax.set_ylabel("Correlation", fontsize=12.0, fontweight="bold")
    ax.set_xlabel("Time Step t", fontsize=12.0, fontweight="bold")
    ax.legend(fontsize=8.8, loc="upper right", frameon=True, framealpha=0.85)
    ax.grid(True, alpha=0.25); ax.tick_params(labelsize=10.5)

    # ESS Profile
    ax = axes[1, 1]
    ax.plot(t_idx, bpf_sim["ess"], color="#002752", lw=0.75, label="Daily ESS")
    ax.axhline(500, color="#DC2626", ls="--", lw=1.1, label="Threshold (500)")
    ax.set_title(f"ESS Profile (Mean {bpf_sim['ess'].mean():.1f} / 1000)", fontsize=13.2, fontweight="bold", color="#002752")
    ax.set_ylabel("ESS", fontsize=12.0, fontweight="bold")
    ax.set_xlabel("Time Step t", fontsize=12.0, fontweight="bold")
    ax.legend(fontsize=8.8, loc="upper right", frameon=True, framealpha=0.85)
    ax.grid(True, alpha=0.25); ax.tick_params(labelsize=10.5)

    for ax in axes.flat:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.7)
    fig.savefig(ASSETS_DIR / "pres_sim_tracking.png", dpi=300, facecolor="white")
    plt.close(fig)

    # --- 3. Real 4-Asset BPF for Figs 2, 3, 4 ---
    bpf_real = run_bootstrap_filter(y_obs, model=ChMSV4Asset(), p=4, N=1000, ESSrmin=0.5, seed=42)

    # Pres Fig 2: Volatilities (4x1)
    fig, axes = plt.subplots(4, 1, figsize=(7.6, 5.5), sharex=True, dpi=300)
    fig.patch.set_facecolor("white")
    for i, (asset, col) in enumerate(zip(assets, colors)):
        ax = axes[i]
        ax.fill_between(dates, bpf_real["stdev_q05"][:, i], bpf_real["stdev_q95"][:, i], color=col, alpha=0.22, label="90% Credibility Band")
        ax.plot(dates, bpf_real["stdev_filtered"][:, i], color=col, lw=1.2, label=f"{asset} Filtered Stdev")
        ax.set_ylabel(f"{asset}\nStdev", fontsize=13.5, fontweight="bold", color="#002752", labelpad=6)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", fontsize=9.5, frameon=True, framealpha=0.85)
        ax.tick_params(labelsize=10.8, colors="#334155")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlabel("Date", fontsize=12.5, fontweight="bold", color="#002752")
    fig.tight_layout(pad=0.55)
    fig.savefig(ASSETS_DIR / "pres_fig2.png", dpi=300, facecolor="white")
    plt.close(fig)

    # Pres Fig 3: SPX Correlations (3x1)
    fig, axes = plt.subplots(3, 1, figsize=(7.6, 5.4), sharex=True, dpi=300)
    fig.patch.set_facecolor("white")
    spx_pairs = [(0, "SPX & Gold", "#B8860B"), (1, "SPX & Bitcoin", "#D95F02"), (2, "SPX & Ethereum", "#5E3C99")]
    for idx_a, (pidx, ptitle, col) in enumerate(spx_pairs):
        ax = axes[idx_a]
        ax.fill_between(dates, bpf_real["corr_q05"][:, pidx], bpf_real["corr_q95"][:, pidx], color=col, alpha=0.22, label="90% Credibility Band")
        ax.plot(dates, bpf_real["corr_filtered"][:, pidx], color=col, lw=1.2, label="Estimated Correlation")
        ax.axhline(0.0, color="#64748B", ls="--", lw=0.8)
        ax.set_title(ptitle, fontsize=13.5, fontweight="bold", color="#002752", pad=5)
        ax.set_ylabel("Correlation", fontsize=12.2, fontweight="bold", color="#002752")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", fontsize=9.5, frameon=True, framealpha=0.85)
        ax.tick_params(labelsize=10.8, colors="#334155")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlabel("Date", fontsize=12.5, fontweight="bold", color="#002752")
    fig.tight_layout(pad=0.65)
    fig.savefig(ASSETS_DIR / "pres_fig3.png", dpi=300, facecolor="white")
    plt.close(fig)

    # Pres Fig 4: Cross-Correlations (3x1)
    fig, axes = plt.subplots(3, 1, figsize=(7.6, 5.4), sharex=True, dpi=300)
    fig.patch.set_facecolor("white")
    cross_pairs = [(3, "Gold & Bitcoin", "#15803D"), (4, "Gold & Ethereum", "#0891B2"), (5, "Bitcoin & Ethereum", "#DB2777")]
    for idx_a, (pidx, ptitle, col) in enumerate(cross_pairs):
        ax = axes[idx_a]
        ax.fill_between(dates, bpf_real["corr_q05"][:, pidx], bpf_real["corr_q95"][:, pidx], color=col, alpha=0.22, label="90% Credibility Band")
        ax.plot(dates, bpf_real["corr_filtered"][:, pidx], color=col, lw=1.2, label="Estimated Correlation")
        ax.axhline(0.0, color="#64748B", ls="--", lw=0.8)
        ax.set_title(ptitle, fontsize=13.5, fontweight="bold", color="#002752", pad=5)
        ax.set_ylabel("Correlation", fontsize=12.2, fontweight="bold", color="#002752")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", fontsize=9.5, frameon=True, framealpha=0.85)
        ax.tick_params(labelsize=10.8, colors="#334155")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlabel("Date", fontsize=12.5, fontweight="bold", color="#002752")
    fig.tight_layout(pad=0.65)
    fig.savefig(ASSETS_DIR / "pres_fig4.png", dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    process_ensae_logo(ASSETS_DIR / "ensae_logo.png")
    process_cover_banner(ASSETS_DIR / "cover_banner.png")
    generate_icons()
    generate_equations()
    generate_slide5_stats_chart(ASSETS_DIR / "chart_slide5_stats.png")
    generate_slide10_clt_chart(ASSETS_DIR / "chart_slide10_clt.png")
    generate_slide6_resampling_chart(ASSETS_DIR / "chart_slide6_resampling.png")
    generate_slide15_if2_chart(ASSETS_DIR / "chart_slide15_if2.png")
    generate_slide16_pmmh_chart(ASSETS_DIR / "chart_slide16_pmmh.png")
    generate_slide17_comparison_chart(ASSETS_DIR / "chart_slide17_comparison.png")
    generate_presentation_empirical_plots()
    print(f"Generated ENSAE logo, cover banner, icons, equations, and large-font Calibri charts in: {ASSETS_DIR}")


if __name__ == "__main__":
    main()

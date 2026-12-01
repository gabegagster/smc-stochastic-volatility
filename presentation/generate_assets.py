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
    """Compile all presentation display formulas into crisp 400-DPI transparent PNGs."""
    render_equation(
        r"$\mathbf{y}_t = \mathbf{L}_t \mathbf{V}_t^{1/2}\mathbf{e}_t,\quad \mathbf{e}_t \sim \mathrm{iid}\ \mathcal{N}_p(\mathbf{0}, \mathbf{I}_p),\quad \Sigma_t = \mathbf{L}_t \mathbf{V}_t \mathbf{L}_t^\top$",
        ASSETS_DIR / "eq_chmsv_obs.png",
        fontsize=14.5,
        color="#002752",
    )
    render_equation(
        r"$h_{i,t} = \mu_i + \phi_i(h_{i,t-1} - \mu_i) + \eta_{i,t},\qquad q_{ij,t} = \mu_{ij} + \phi_{ij}(q_{ij,t-1} - \mu_{ij}) + \upsilon_{ij,t}$",
        ASSETS_DIR / "eq_chmsv_ar1.png",
        fontsize=14.0,
        color="#002752",
    )
    render_equation(
        r"$\mathrm{Stdev}(y_{i,t}\mid\mathcal{F}_{t-1}) = \sqrt{\Sigma_{t,ii}},\qquad \mathrm{Cor}(y_{i,t}, y_{j,t}\mid\mathcal{F}_{t-1}) = \frac{\Sigma_{t,ij}}{\sqrt{\Sigma_{t,ii}\,\Sigma_{t,jj}}}$",
        ASSETS_DIR / "eq_chmsv_corr.png",
        fontsize=14.0,
        color="#002752",
    )
    render_equation(
        r"$\mathrm{ESS}_t = \left(\sum_{n=1}^{N}(W_t^n)^2\right)^{-1} < \gamma N$",
        ASSETS_DIR / "eq_bpf_ess.png",
        fontsize=14.5,
        color="#002752",
    )
    render_equation(
        r"$\eta_t^{n} \sim \mathcal{N}\!\left(\eta_{t-1}^{n},\, \sigma_{m,t}^2 \mathbf{I}\right),\qquad \sigma_{m,t} = \sigma_0\,\alpha^{(m + t/T)/50}$",
        ASSETS_DIR / "eq_if2_cool.png",
        fontsize=14.0,
        color="#002752",
    )
    render_equation(
        r"$p(\theta, \mathbf{x}_{0:T}\mid\mathbf{y}_{1:T}) \propto p(\theta)\,p(\mathbf{x}_0\mid\theta)\prod_{t=1}^{T} f_t(\mathbf{x}_t\mid\mathbf{x}_{t-1};\theta)\,g_t(\mathbf{y}_t\mid\mathbf{x}_t;\theta)$",
        ASSETS_DIR / "eq_bayes_post.png",
        fontsize=14.0,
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
    ax1.set_title("Daily Return St. Dev. (%)", fontsize=10.5, fontweight="bold", color="#002752", pad=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(assets, fontsize=9.5, fontweight="bold", color="#1E293B")
    ax1.set_ylim(0, 6.9)
    ax1.yaxis.grid(True, linestyle="--", linewidth=0.6, color="#CBD5E1", alpha=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color("#94A3B8")
    ax1.spines["bottom"].set_color("#94A3B8")
    ax1.tick_params(axis="y", labelsize=9, colors="#475569")
    for b, val in zip(bars1, stdevs):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            val + 0.16,
            _fmt2(val),
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#002752",
        )

    colors_2 = ["#002752", "#4E7496", "#4E7496", "#4E7496"]
    bars2 = ax2.bar(x, kurtosis, width=w, color=colors_2, edgecolor="none", zorder=3)
    ax2.set_title("Return Kurtosis (COVID Tail)", fontsize=10.5, fontweight="bold", color="#002752", pad=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(assets, fontsize=9.5, fontweight="bold", color="#1E293B")
    ax2.set_ylim(0, 19.5)
    ax2.yaxis.grid(True, linestyle="--", linewidth=0.6, color="#CBD5E1", alpha=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#94A3B8")
    ax2.spines["bottom"].set_color("#94A3B8")
    ax2.tick_params(axis="y", labelsize=9, colors="#475569")
    for b, val in zip(bars2, kurtosis):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            val + 0.45,
            _fmt2(val),
            ha="center",
            va="bottom",
            fontsize=9,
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

    fig, ax = plt.subplots(figsize=(5.8, 2.75), dpi=300)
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
        "Simulated 4-Asset SMC Variance Decay Across Particle Count N",
        fontsize=10.5,
        fontweight="bold",
        color="#002752",
        pad=8,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([f"N = {int(n)}" for n in n_vals], fontsize=9.5, fontweight="bold", color="#1E293B")
    ax.set_ylabel("Std of log L", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax.set_ylim(0, 9.6)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.6, color="#CBD5E1", alpha=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(axis="y", labelsize=9, colors="#475569")

    for b, val, th in zip(bars, std_emp, std_theory):
        ax.text(
            b.get_x() + b.get_width() / 2,
            max(val, th) + 0.34,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#002752",
        )

    ax.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 3.35), dpi=300)
    fig.patch.set_facecolor("white")

    # Left panel: Real 4-Asset IF2 log-likelihood trajectory
    iters = ll_df["iteration"].to_numpy()
    lls = ll_df["log_likelihood"].to_numpy()
    ax1.plot(iters, lls, color="#002752", linewidth=1.6, label="IF2 Pass log L", zorder=3)
    ax1.axhline(
        summary["log_mean_exp"],
        color="#008BD2",
        linestyle=":",
        linewidth=1.5,
        label=f"Fixed-PF ({summary['log_mean_exp']:.1f})",
        zorder=4,
    )
    ax1.axhline(
        summary["paper_log_lik"],
        color="#D97706",
        linestyle="--",
        linewidth=1.5,
        label=f"Table 2 ({summary['paper_log_lik']:.1f})",
        zorder=2,
    )
    ax1.set_title("Real 4-Asset IF2 Trajectory", fontsize=10.2, fontweight="bold", color="#002752", pad=8)
    ax1.set_xlabel("IF2 Iteration", fontsize=9.0, fontweight="bold", color="#1E293B")
    ax1.set_ylabel("Log-Likelihood", fontsize=9.0, fontweight="bold", color="#1E293B")
    ax1.set_xlim(0, 205)
    ax1.set_ylim(-10080, -9825)
    ax1.yaxis.grid(True, linestyle="--", linewidth=0.6, color="#CBD5E1", alpha=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color("#94A3B8")
    ax1.spines["bottom"].set_color("#94A3B8")
    ax1.tick_params(labelsize=8.2, colors="#475569")
    ax1.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    # Right panel: 4-Asset Simulated Recovery (10 runs) grouped Mean |ME| & Mean RMSE
    groups = summary["recovery_groups"]
    g_keys = ["log_vol_mu", "log_vol_phi", "log_vol_sigma", "cholesky"]
    g_labels = ["Vol mu", "Vol phi", "Vol sig", "Chol q"]
    mean_abs_me = [groups[k]["mean_abs_me"] for k in g_keys]
    mean_rmse = [groups[k]["mean_rmse"] for k in g_keys]

    x = np.arange(len(g_keys))
    w = 0.35
    b1 = ax2.bar(x - w / 2, mean_abs_me, width=w, color="#008BD2", label="Mean |ME|", zorder=3)
    b2 = ax2.bar(x + w / 2, mean_rmse, width=w, color="#002752", label="Mean RMSE", zorder=3)
    ax2.set_title("Simulated Recovery (10 Runs)", fontsize=10.2, fontweight="bold", color="#002752", pad=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(g_labels, fontsize=8.4, fontweight="bold", color="#1E293B")
    ax2.set_ylabel("Parameter Error", fontsize=9.0, fontweight="bold", color="#1E293B")
    ax2.set_ylim(0, 0.335)
    ax2.yaxis.grid(True, linestyle="--", linewidth=0.6, color="#CBD5E1", alpha=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#94A3B8")
    ax2.spines["bottom"].set_color("#94A3B8")
    ax2.tick_params(axis="y", labelsize=8.2, colors="#475569")
    for bars, col in ((b1, "#0069A1"), (b2, "#002752")):
        for b in bars:
            val = b.get_height()
            ax2.text(
                b.get_x() + b.get_width() / 2,
                val + 0.007,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.4,
                fontweight="bold",
                color=col,
            )
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    fig.tight_layout(pad=0.85)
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
    ax_top.set_yticklabels(params, fontsize=8.4, fontweight="bold", color="#1E293B")
    ax_top.invert_yaxis()
    ax_top.set_title("Simulated 2-Asset PMMH (95% CIs vs. Truth, 6 Chains)", fontsize=10.0, fontweight="bold", color="#002752", pad=6)
    ax_top.set_xlabel("Parameter Value", fontsize=8.5, fontweight="bold", color="#1E293B")
    ax_top.xaxis.grid(True, linestyle="--", lw=0.6, color="#CBD5E1", alpha=0.8, zorder=0)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.spines["left"].set_color("#94A3B8")
    ax_top.spines["bottom"].set_color("#94A3B8")
    ax_top.tick_params(axis="x", labelsize=8.0, colors="#475569")
    ax_top.legend(loc="lower left", fontsize=7.4, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    # Bottom-left: 4-asset PF likelihood noise across N
    ax_bl = fig.add_subplot(gs[1, 0])
    x_n = np.arange(len(noise_df))
    sds = noise_df["sd_log_likelihood"].to_numpy()
    bars = ax_bl.bar(x_n, sds, width=0.52, color="#002752", zorder=3)
    ax_bl.axhline(1.5, color="#D97706", linestyle="--", lw=1.4, label="Target Std ~ 1.5", zorder=4)
    for b, val in zip(bars, sds):
        ax_bl.text(b.get_x() + b.get_width() / 2, val + 0.35, f"{val:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#002752")
    ax_bl.set_xticks(x_n)
    ax_bl.set_xticklabels([f"N={int(n)}" for n in noise_df["N"]], fontsize=7.8, fontweight="bold", color="#1E293B")
    ax_bl.set_ylim(0, max(sds) * 1.18)
    ax_bl.set_title("Real 4-Asset PF Noise", fontsize=9.6, fontweight="bold", color="#002752", pad=6)
    ax_bl.set_ylabel("Std(log L)", fontsize=8.4, fontweight="bold", color="#1E293B")
    ax_bl.yaxis.grid(True, linestyle="--", lw=0.6, color="#CBD5E1", alpha=0.8, zorder=0)
    ax_bl.spines["top"].set_visible(False)
    ax_bl.spines["right"].set_visible(False)
    ax_bl.spines["left"].set_color("#94A3B8")
    ax_bl.spines["bottom"].set_color("#94A3B8")
    ax_bl.tick_params(axis="y", labelsize=8.0, colors="#475569")
    ax_bl.legend(loc="upper right", fontsize=7.0, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    # Bottom-right: Real 4-asset split R-hat distribution (30 params)
    ax_br = fig.add_subplot(gs[1, 1])
    rhats = real_df["split_Rhat"].to_numpy()
    med_rh = float(np.median(rhats))
    ax_br.hist(rhats, bins=10, color="#008BD2", alpha=0.85, edgecolor="white", zorder=3)
    ax_br.axvline(med_rh, color="#002752", linestyle="--", lw=1.5, label=f"Median {med_rh:.2f}", zorder=4)
    ax_br.axvline(1.1, color="#D97706", linestyle=":", lw=1.4, label="Conv. < 1.1", zorder=4)
    ax_br.set_title("30D Split R-hat Spread", fontsize=9.6, fontweight="bold", color="#002752", pad=6)
    ax_br.set_xlabel("Split R-hat", fontsize=8.4, fontweight="bold", color="#1E293B")
    ax_br.set_ylabel("Param Count", fontsize=8.4, fontweight="bold", color="#1E293B")
    ax_br.yaxis.grid(True, linestyle="--", lw=0.6, color="#CBD5E1", alpha=0.8, zorder=0)
    ax_br.spines["top"].set_visible(False)
    ax_br.spines["right"].set_visible(False)
    ax_br.spines["left"].set_color("#94A3B8")
    ax_br.spines["bottom"].set_color("#94A3B8")
    ax_br.tick_params(labelsize=8.0, colors="#475569")
    ax_br.legend(loc="upper right", fontsize=7.0, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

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
    ax1.set_xticklabels(p_names, fontsize=8.2, fontweight="bold", color="#1E293B")
    ax1.set_ylim(0, max(max(if2_err), max(pmmh_err)) * 1.24)
    ax1.set_title("Simulated 2-Asset Parameter Error: IF2 vs. PMMH", fontsize=10.2, fontweight="bold", color="#002752", pad=6)
    ax1.set_ylabel("|Estimate - Truth|", fontsize=8.8, fontweight="bold", color="#1E293B")
    ax1.yaxis.grid(True, linestyle="--", lw=0.6, color="#CBD5E1", alpha=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color("#94A3B8")
    ax1.spines["bottom"].set_color("#94A3B8")
    ax1.tick_params(axis="y", labelsize=8.0, colors="#475569")
    ax1.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    # Bottom panel: Real 4-asset fixed-PF logmeanexp (N=2,000, 10 runs)
    ll_rows = master["real4"]["likelihood_comparison"]
    order_map = {"Paper Table 2": 0, "IF2 MLE": 1, "PMMH posterior mean": 2}
    ll_sorted = sorted(ll_rows, key=lambda r: order_map.get(r["method"], 99))
    labels = ["Paper Table 2\n(Baseline)", "IF2 MLE\n(Converged 30D)", "PMMH Pooled\n(Exploratory 30D)"]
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
            fontsize=8.6,
            fontweight="bold",
            color="#002752",
        )
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels, fontsize=8.4, fontweight="bold", color="#1E293B")
    ax2.set_ylim(base_y, -9795.0)
    ax2.set_title("Real 4-Asset Fixed-PF Log-Likelihood (N = 2,000, 10 Runs)", fontsize=10.2, fontweight="bold", color="#002752", pad=6)
    ax2.set_ylabel("logmeanexp (Higher = Better)", fontsize=8.6, fontweight="bold", color="#1E293B")
    ax2.yaxis.grid(True, linestyle="--", lw=0.6, color="#CBD5E1", alpha=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#94A3B8")
    ax2.spines["bottom"].set_color("#94A3B8")
    ax2.tick_params(axis="y", labelsize=8.0, colors="#475569")

    fig.tight_layout(pad=0.8)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    process_ensae_logo(ASSETS_DIR / "ensae_logo.png")
    process_cover_banner(ASSETS_DIR / "cover_banner.png")
    generate_icons()
    generate_equations()
    generate_slide5_stats_chart(ASSETS_DIR / "chart_slide5_stats.png")
    generate_slide10_clt_chart(ASSETS_DIR / "chart_slide10_clt.png")
    generate_slide15_if2_chart(ASSETS_DIR / "chart_slide15_if2.png")
    generate_slide16_pmmh_chart(ASSETS_DIR / "chart_slide16_pmmh.png")
    generate_slide17_comparison_chart(ASSETS_DIR / "chart_slide17_comparison.png")
    print(f"Generated ENSAE logo, cover banner, icons, equations, and Calibri charts in: {ASSETS_DIR}")


if __name__ == "__main__":
    main()

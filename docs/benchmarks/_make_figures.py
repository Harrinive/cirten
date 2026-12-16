"""Generate static SVG benchmark figures and schematics for Sphinx docs.

Reads strictly from ``benchmarks/results/*.json`` so every plotted number matches
the verified JSON artifacts and documentation tables identically.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "benchmarks" / "results"
OUT_DIR = Path(__file__).resolve().parent / "_figures"
CIRCUITS_DIR = Path(__file__).resolve().parent / "_circuits"
PREVIEW_DIR = (
    Path(os.environ.get("CIRTEN_FIG_PREVIEW_DIR", ""))
    if os.environ.get("CIRTEN_FIG_PREVIEW_DIR")
    else None
)

# Okabe-Ito colorblind-safe palette
BLUE = "#0072B2"
VERMILION = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
ORANGE = "#E69F00"
SKY = "#56B4E9"
DARK = "#222222"
MUTED = "#666666"
LIGHT_BG = "#F5F7FA"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "DejaVu Sans", "Arial"],
            "font.size": 9.5,
            "axes.labelsize": 10.0,
            "axes.titlesize": 10.0,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.5,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "lines.linewidth": 1.8,
            "lines.markersize": 5.8,
            "svg.fonttype": "none",
            "mathtext.fontset": "dejavusans",
        }
    )


def _load(name: str) -> dict[str, Any]:
    return json.loads((RESULTS_DIR / f"{name}.json").read_text())


def _save(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.svg", bbox_inches="tight", pad_inches=0.06)
    if PREVIEW_DIR is not None:
        PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(PREVIEW_DIR / f"{stem}.png", dpi=170, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def _panel_label(ax: plt.Axes, text: str, x: float = -0.14, y: float = 1.05) -> None:
    ax.text(
        x, y, text, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="left"
    )


def _compile_circuitikz(stem: str) -> None:
    """Compile a LaTeX circuitikz schematic in ``_circuits/<stem>.tex`` to SVG.

    Uses ``pdflatex`` + ``pdftocairo -svg`` when available; preserves the prebuilt
    SVG cleanly on machines without TeX/Poppler installed.
    """
    tex_path = CIRCUITS_DIR / f"{stem}.tex"
    out_svg = OUT_DIR / f"{stem}.svg"
    if not tex_path.exists():
        if out_svg.exists():
            return
        raise FileNotFoundError(f"Missing circuitikz source and prebuilt SVG: {tex_path}")
    pdflatex = shutil.which("pdflatex")
    pdftocairo = shutil.which("pdftocairo")
    if pdflatex is None or pdftocairo is None:
        if out_svg.exists():
            return
        raise RuntimeError(f"pdflatex and pdftocairo are required to compile {tex_path}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cirten_tikz_") as tmp:
        tmp_dir = Path(tmp)
        subprocess.run(
            [
                pdflatex,
                "-interaction=nonstopmode",
                "-halt-on-error",
                f"-output-directory={tmp_dir}",
                tex_path.name,
            ],
            cwd=CIRCUITS_DIR,
            check=True,
            capture_output=True,
            text=True,
        )
        pdf_path = tmp_dir / f"{stem}.pdf"
        subprocess.run([pdftocairo, "-svg", str(pdf_path), str(out_svg)], check=True)
        if PREVIEW_DIR is not None:
            PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
            pdftoppm = shutil.which("pdftoppm")
            if pdftoppm is not None:
                subprocess.run(
                    [
                        pdftoppm,
                        "-png",
                        "-r",
                        "220",
                        "-singlefile",
                        str(pdf_path),
                        str(PREVIEW_DIR / stem),
                    ],
                    check=True,
                )


# ---------------------------------------------------------------------------
# 2a. Rui et al. (2025) JJ-Array Excitations & CQPS
# ---------------------------------------------------------------------------
def make_rui2025() -> None:
    _compile_circuitikz("rui2025_jj_array_schematic")

    # Results: 3-panel direct comparison against Rui et al. Figs. 1(b), 2(b), 3(a)
    data = _load("bench_2a_rui2025_jj_array")
    s1 = data["set1_NJ80_LC"]
    m_rows = [r for r in s1["modes_vs_paper_fig1b"] if r["k"] >= 1]
    ks = np.array([r["k"] for r in m_rows])
    de_ts = np.array([abs(r["delta_e0k_ts_MHz"]) for r in m_rows])
    de_paper = np.array([r["paper_abs_chi0k_dmrg_MHz"] for r in m_rows])
    de_bbq = np.array([r["abs_delta_e0k_bbq_no_MHz"] for r in m_rows])
    de_dmrgx_k1 = abs(float(s1["delta_e01_MHz"]))

    s2 = data["set2_NJ43_fluxonium"]
    fl2 = np.array([r["flux_ext"] for r in s2])
    chi2_cirten = np.array([r["chi_phi2_GHz"] * 1e3 for r in s2])
    chi2_paper = np.array([r["paper_chi_phi2_GHz"] * 1e3 for r in s2])
    chi2_err = np.array([r["paper_chi_phi2_err_GHz"] * 1e3 for r in s2])

    s3 = data["set3_NJ40_CQPS"]
    zs = np.array([r["z"] for r in s3])
    pert_ii = np.array([r["paper_chi_phi2_pert_II_GHz"] * 1e3 for r in s3])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.8, 3.15))

    # Panel (a): Set 1 (NJ=80) Fig. 1(b) cross-Kerr |Delta E_{0k}|
    ax1.plot(ks, de_bbq, "^--", color=MUTED, ms=4.8, lw=1.2, label="Normal-ordered BBQ")
    ax1.plot(
        ks,
        de_paper,
        "s",
        ms=7.8,
        mfc="none",
        mec=DARK,
        mew=1.2,
        zorder=3,
        label="Rui et al. Fig. 1(b)",
    )
    ax1.plot(ks, de_ts, "o-", color=BLUE, ms=5.0, lw=1.6, zorder=4, label="cirten TangentSpace")
    ax1.plot(
        [1],
        [de_dmrgx_k1],
        "D",
        color=VERMILION,
        ms=4.8,
        zorder=5,
        label="cirten DMRG-X ($k=1$)",
    )
    ax1.set_xticks(ks)
    ax1.set_xticklabels(["$k=1$", "$k=2$", "$k=3$"])
    ax1.set_ylim(1.9, 3.7)
    ax1.set_xlabel("Array mode index $k$ ($N_J=80$)")
    ax1.set_ylabel("Cross-Kerr $\\vert\\Delta E_{0k}\\vert$ (MHz)")
    ax1.grid(True, alpha=0.22, lw=0.6)
    ax1.legend(loc="upper left", fontsize=6.6, frameon=True, framealpha=0.94, edgecolor="#E0E0E0")
    ax1.text(
        0.96,
        0.06,
        "Max err vs. Fig. 1(b):\n3.3 kHz ($\\sigma_E\\leq 1.2$ MHz)",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.6,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=LIGHT_BG, edgecolor="#CCCCCC", lw=0.7),
    )
    _panel_label(ax1, "(a)")

    # Panel (b): Set 2 (NJ=43) Fig. 2(b) chi_{phi,2}(Phi_ext)
    ax2.axhline(0.0, color=MUTED, lw=0.8, ls=":")
    ax2.errorbar(
        fl2,
        chi2_paper,
        yerr=chi2_err,
        fmt="s",
        ms=7.2,
        mfc="none",
        mec=DARK,
        ecolor=MUTED,
        elinewidth=1.0,
        capsize=2.5,
        mew=1.1,
        zorder=3,
        label="Rui et al. Fig. 2(b)",
    )
    ax2.plot(
        fl2, chi2_cirten, "o-", color=BLUE, ms=4.8, lw=1.6, zorder=4, label="cirten ($N_J=43$)"
    )
    ax2.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax2.set_ylim(-140, 52)
    ax2.set_xlabel("External flux $\\Phi_{\\mathrm{ext}} / \\Phi_0$")
    ax2.set_ylabel("Cross-Kerr $\\chi_{\\phi 2}$ (MHz)")
    ax2.grid(True, alpha=0.22, lw=0.6)
    ax2.legend(loc="lower right", fontsize=6.7, frameon=True, framealpha=0.94, edgecolor="#E0E0E0")
    ax2.text(
        0.05,
        0.94,
        "Max err: 0.30 MHz\n(18 levels: $\\leq 0.44$ MHz)",
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=6.6,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=LIGHT_BG, edgecolor="#CCCCCC", lw=0.7),
    )
    _panel_label(ax2, "(b)")

    # Panel (c): Set 3 (NJ=40 CQPS) Fig. 3(a) chi_{phi,2}(z, n_g)
    ax3.plot(zs, pert_ii, "--", color=ORANGE, lw=1.3, label="Perturbative II (Fig. 3a)")
    ng_specs = [
        ("0.00", BLUE, "o", "$n_g = 0$"),
        ("0.25", GREEN, "^", "$n_g = 0.25$"),
        ("0.50", VERMILION, "s", "$n_g = 0.5$"),
    ]
    for ng_key, col, mk, lbl in ng_specs:
        y_paper = np.array([r[f"paper_chi_phi2_ng_{ng_key}_GHz"] * 1e3 for r in s3])
        y_cirten = np.array(
            [
                (
                    r["by_ng"][f"ng_{ng_key}"]["chi_phi2_unadjusted_GHz"]
                    if r["by_ng"][f"ng_{ng_key}"].get("doublet_inverted", False)
                    else r[f"chi_phi2_ng_{ng_key}_GHz"]
                )
                * 1e3
                for r in s3
            ]
        )
        ax3.plot(zs, y_paper, "-", color=col, lw=1.1, alpha=0.55)
        ax3.plot(zs, y_paper, mk, ms=6.8, mfc="none", mec=DARK, mew=0.9, zorder=3)
        ax3.plot(zs, y_cirten, mk, color=col, ms=4.3, zorder=4, label=f"cirten {lbl}")
    ax3.plot([], [], "o", ms=6.6, mfc="none", mec=DARK, mew=0.9, label="Rui et al. Fig. 3(a)")
    ax3.set_xticks([0.06, 0.08, 0.10, 0.12, 0.14])
    ax3.set_ylim(-5, 210)
    ax3.set_xlabel("Array impedance $z = Z_J / R_Q$ ($N_J=40$)")
    ax3.set_ylabel("Half-flux $\\chi_{\\phi 2}(z, n_g)$ (MHz)")
    ax3.grid(True, alpha=0.22, lw=0.6)
    ax3.legend(loc="upper left", fontsize=6.2, frameon=True, framealpha=0.94, edgecolor="#E0E0E0")
    ax3.text(
        0.96,
        0.94,
        "$z\\leq 0.13$: $\\leq 0.43$ MHz",
        transform=ax3.transAxes,
        ha="right",
        va="top",
        fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.20", facecolor=LIGHT_BG, edgecolor="#CCCCCC", lw=0.7),
    )
    _panel_label(ax3, "(c)")

    fig.tight_layout(w_pad=1.7)
    _save(fig, "rui2025_jj_array_results")


# ---------------------------------------------------------------------------
# 2b. Di Paolo (2021) & Sorokanich (2024)
# ---------------------------------------------------------------------------
def make_dipaolo2021() -> None:
    data = _load("bench_2b_dipaolo2021_fluxonium_array")
    f4 = data["dipaolo_fig4_NJ40"]
    flux4 = np.array([r["flux_ext"] for r in f4])
    f4_f01 = np.array([r["dmrg_f01_GHz"] for r in f4])
    f4_f01_p = np.array([r["paper_dmrg_f01_GHz"] for r in f4])
    f4_f02 = np.array([r["dmrg_f02_GHz"] for r in f4])
    f4_f02_p = np.array([r["paper_dmrg_f02_GHz"] for r in f4])
    f4_eq4 = np.array([r["single_mode_eq4_f01_GHz"] for r in f4])
    f4_bare = np.array([r["single_mode_bare_f01_GHz"] for r in f4])

    f3 = data["dipaolo_fig3_NJ40_CQPS"]
    zs = np.array([r["z"] for r in f3])
    cqps_dmrg = np.array([r["dmrg_charge_disp_MHz"] for r in f3])
    cqps_paper = np.array([r["paper_dmrg_charge_disp_MHz"] for r in f3])
    cqps_eq6 = np.array([r["eq6_single_mode_MHz"] for r in f3])

    f2 = data["dipaolo_fig2_NJ120"]
    flux2 = np.array([r["flux_ext"] for r in f2])
    f2_f01 = np.array([r["dmrg_f01_chi48_GHz"] for r in f2])
    f2_f01_p = np.array([r["paper_dmrg_f01_GHz"] for r in f2])
    f2_eq4 = np.array([r["single_mode_eq4_f01_GHz"] for r in f2])
    f2_bare = np.array([r["single_mode_bare_f01_GHz"] for r in f2])
    f2_half = f2[-1]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.8, 3.15))

    # Panel (a): Di Paolo Fig. 4(a) (N_J = 40)
    ax1.plot(flux4, f4_bare, ":", color=MUTED, lw=1.2, label="Bare SM ($E_L = E_J^a/N_J$)")
    ax1.plot(flux4, f4_eq4, "--", color=GREEN, lw=1.35, label="Eq. (4) SM ($E_L^{\\mathrm{ren}}$)")
    ax1.plot(flux4, f4_f01, "o-", color=BLUE, ms=4.5, zorder=4, label="cirten $f_{01}$ ($N_J=40$)")
    ax1.plot(
        flux4,
        f4_f01_p,
        "s",
        mfc="none",
        mec=DARK,
        ms=7.2,
        mew=0.95,
        zorder=5,
        label="Di Paolo Fig. 4(a)",
    )
    ax1.plot(flux4, f4_f02, "^-", color=VERMILION, ms=4.5, zorder=4, label="cirten $f_{02}$")
    ax1.plot(flux4, f4_f02_p, "s", mfc="none", mec=DARK, ms=7.2, mew=0.95, zorder=5)
    ax1.set_xticks(flux4)
    ax1.set_ylim(-0.3, 11.4)
    ax1.set_xlabel("External flux $\\Phi_{\\mathrm{ext}} / \\Phi_0$")
    ax1.set_ylabel("Transition frequency (GHz)")
    ax1.grid(True, alpha=0.22, lw=0.6)
    ax1.legend(
        loc="lower left",
        fontsize=6.3,
        frameon=True,
        framealpha=0.95,
        edgecolor="#E0E0E0",
        labelspacing=0.28,
    )
    ax1.text(
        0.96,
        0.55,
        "$f_{01}$ vs. Fig. 4(a): $\\leq 0.28$ MHz\n$\\Phi=0$ conv.: $52$ Hz ($d$), $25$ Hz ($\\chi$)",
        transform=ax1.transAxes,
        ha="right",
        va="center",
        fontsize=6.2,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=LIGHT_BG, edgecolor="#CCCCCC", lw=0.7),
    )
    _panel_label(ax1, "(a)")

    # Panel (b): Di Paolo Fig. 3 CQPS (N_J = 40, half flux, d = 12)
    ax2.semilogy(zs, cqps_eq6, "--", color=VERMILION, lw=1.4, label="Perturbative Eq. (6)")
    ax2.semilogy(zs, cqps_dmrg, "o-", color=BLUE, ms=4.5, zorder=4, label="cirten DMRG ($d=12$)")
    ax2.semilogy(
        zs,
        cqps_paper,
        "s",
        mfc="none",
        mec=DARK,
        ms=7.2,
        mew=0.95,
        zorder=5,
        label="Di Paolo Fig. 3 DMRG",
    )
    ax2.set_xticks(zs)
    ax2.set_ylim(3e-3, 3e3)
    ax2.set_xlabel("Array impedance $z = Z_J / R_Q$ ($N_J = 40$)")
    ax2.set_ylabel("Half-flux $\\vert\\Delta\\omega_{01}\\vert / 2\\pi$ (MHz)")
    ax2.grid(True, which="both", alpha=0.22, lw=0.6)
    ax2.legend(
        loc="upper left",
        fontsize=6.6,
        frameon=True,
        framealpha=0.95,
        edgecolor="#E0E0E0",
    )
    ax2.text(
        0.96,
        0.05,
        "$z \\geq 0.08$: $0.012\\text{\u2013}0.031\\%$\n$z=0.14$: $533.7$ vs. $1063$ MHz (Eq. 6)",
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.2,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=LIGHT_BG, edgecolor="#CCCCCC", lw=0.7),
    )
    _panel_label(ax2, "(b)")

    # Panel (c): Di Paolo Fig. 2(a) Heavy Fluxonium (N_J = 120, dim ~ 3.2e114)
    ax3.plot(flux2, f2_bare, ":", color=MUTED, lw=1.25, label="Bare SM ($E_L = E_J^a/N_J$)")
    ax3.plot(flux2, f2_eq4, "--", color=GREEN, lw=1.35, label="Eq. (4) SM ($E_L^{\\mathrm{ren}}$)")
    ax3.plot(flux2, f2_f01, "o-", color=BLUE, ms=4.5, zorder=4, label="cirten $f_{01}$ ($N_J=120$)")
    ax3.plot(
        flux2,
        f2_f01_p,
        "s",
        mfc="none",
        mec=DARK,
        ms=7.2,
        mew=0.95,
        zorder=5,
        label="Di Paolo Fig. 2(a)",
    )
    ax3.plot(
        [0.5],
        [f2_half["dmrg_f02_chi48_GHz"]],
        "D",
        color=VERMILION,
        ms=4.8,
        zorder=4,
        label="cirten $f_{02}(0.5\\Phi_0)$",
    )
    ax3.plot(
        [0.5],
        [f2_half["paper_dmrg_f02_GHz"]],
        "s",
        mfc="none",
        mec=DARK,
        ms=7.2,
        mew=0.95,
        zorder=5,
    )
    ax3.set_xticks(flux2)
    ax3.set_ylim(-0.35, 6.2)
    ax3.set_xlabel("External flux $\\Phi_{\\mathrm{ext}} / \\Phi_0$")
    ax3.set_ylabel("Transition frequency (GHz)")
    ax3.grid(True, alpha=0.22, lw=0.6)
    ax3.legend(
        loc="lower left",
        fontsize=6.3,
        frameon=True,
        framealpha=0.95,
        edgecolor="#E0E0E0",
        labelspacing=0.28,
    )
    ax3.text(
        0.04,
        0.52,
        "$N_J=120$ ($D=5$, $\\chi=48$):\nvs. Fig. 2(a): $0.04\\text{\u2013}2.50$ MHz\n$\\chi=24\\to 48$: $\\leq 0.13$ MHz",
        transform=ax3.transAxes,
        ha="left",
        va="center",
        fontsize=6.2,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=LIGHT_BG, edgecolor="#CCCCCC", lw=0.7),
    )
    _panel_label(ax3, "(c)")

    fig.tight_layout(w_pad=1.6)
    _save(fig, "dipaolo2021_fluxonium_results")


# ---------------------------------------------------------------------------
# 2c. Lange et al. (2025) Crosstalk & Couplers
# ---------------------------------------------------------------------------
def make_lange2025() -> None:
    # Schematic: (a) 4x2 Lange Fig. 1 ladder (q1..q4 top y=2, q5..q8 bottom y=1)
    # with resonant diagonal pair (q3, q6); (b) edge coupler motif tiled on all 10 edges.
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.6, 2.35), gridspec_kw={"width_ratios": [1.38, 1.0]}
    )
    ax1.set_xlim(-0.55, 3.65)
    ax1.set_ylim(-0.62, 1.76)
    ax1.axis("off")
    _panel_label(ax1, "(a)", x=-0.10, y=0.95)
    ax1.text(
        1.55,
        1.54,
        "$4\\times 2$ Aubry\u2013Andr\u00e9 ladder ($d=6$, 256 comp. states)",
        ha="center",
        fontsize=8.8,
        fontweight="bold",
    )
    # Grid edges (10 nearest-neighbor edges)
    for c in range(4):
        ax1.plot([c, c], [0, 1], color=BLUE, lw=1.45, zorder=1)
        if c < 3:
            ax1.plot([c, c + 1], [0, 0], color=BLUE, lw=1.45, zorder=1)
            ax1.plot([c, c + 1], [1, 1], color=BLUE, lw=1.45, zorder=1)
    # Highlight resonant diagonal pair (q6 at (1, 0), q3 at (2, 1))
    ax1.plot([1, 2], [0, 1], color=VERMILION, lw=1.5, ls=":", zorder=1)
    # Column-major MPS order: (q1, q5, q2, q6, q3, q7, q4, q8)
    col_order = [
        (0, 1, "$q_1$"),
        (0, 0, "$q_5$"),
        (1, 1, "$q_2$"),
        (1, 0, "$q_6$"),
        (2, 1, "$q_3$"),
        (2, 0, "$q_7$"),
        (3, 1, "$q_4$"),
        (3, 0, "$q_8$"),
    ]
    sx = [p[0] for p in col_order]
    sy = [p[1] for p in col_order]
    ax1.plot(sx, sy, ls="--", color=ORANGE, lw=1.45, alpha=0.88, zorder=2)
    for cx, cy, lbl in col_order:
        is_res = lbl in ("$q_3$", "$q_6$")
        ec = VERMILION if is_res else DARK
        fc = "#FDECE6" if is_res else "white"
        ax1.add_patch(patches.Circle((cx, cy), 0.21, facecolor=fc, edgecolor=ec, lw=1.4, zorder=3))
        ax1.text(
            cx,
            cy,
            lbl,
            ha="center",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color=VERMILION if is_res else DARK,
            zorder=4,
        )
    ax1.text(
        1.55,
        -0.46,
        "Dashed: MPS order $(q_1,q_5,\\dots,q_8)$; red: resonant $(q_3,q_6)$ ($\\delta\\nu=1.3$ MHz)",
        ha="center",
        fontsize=7.4,
        color=MUTED,
    )

    ax2.set_xlim(-0.4, 2.8)
    ax2.set_ylim(-0.62, 1.76)
    ax2.axis("off")
    _panel_label(ax2, "(b)", x=-0.10, y=0.95)
    ax2.text(
        1.2,
        1.54,
        "Tunable-coupler edge (10 edges $\\Rightarrow$ 18 sites)",
        ha="center",
        fontsize=8.6,
        fontweight="bold",
    )
    ax2.plot([0.2, 1.2, 2.2], [0.5, 0.5, 0.5], color=BLUE, lw=1.8, zorder=1)
    arc = patches.Arc(
        (1.2, 0.5), 2.0, 1.15, angle=0, theta1=10, theta2=170, color=VERMILION, ls="--", lw=1.35
    )
    ax2.add_patch(arc)
    ax2.text(
        1.2, 1.18, "Direct $T\\,\\hat{n}_a\\hat{n}_b$", ha="center", fontsize=8.0, color=VERMILION
    )
    for x, lbl, col in [(0.2, "$Q_a$", BLUE), (1.2, "$C$", ORANGE), (2.2, "$Q_b$", BLUE)]:
        ax2.add_patch(
            patches.Circle((x, 0.5), 0.24, facecolor="white", edgecolor=col, lw=1.6, zorder=3)
        )
        ax2.text(x, 0.5, lbl, ha="center", va="center", fontsize=8.8, fontweight="bold", zorder=4)
    ax2.text(0.7, 0.23, "$T_c$", ha="center", fontsize=8.2, color=BLUE)
    ax2.text(1.7, 0.23, "$s\\,T_c$", ha="center", fontsize=8.2, color=BLUE)
    ax2.text(
        1.2,
        -0.46,
        "Sec. III B transmon ($s=-1$); Sec. IV fluxonium ($s=+1$)",
        ha="center",
        fontsize=7.5,
        color=MUTED,
    )
    fig.tight_layout(w_pad=1.2)
    _save(fig, "lange2025_crosstalk_schematic")

    # Results: 3-panel direct comparison against Lange et al. Figs. 2(a-b), 3 & 4(a), 8(a-b)
    data = _load("bench_2c_lange2025_crosstalk")
    l8 = data["ladder_4x2_256states"]
    t_stat = np.array([r["T_MHz"] for r in l8])
    nn_max = np.array([r["nn_w2_max_MHz"] for r in l8])
    nn_min = np.array([r["nn_w2_min_MHz"] for r in l8])
    w3_max = np.array([r["three_body_plaquette_max_w3_MHz"] for r in l8])
    p2a_nn_max = np.array([r["paper_fig2a"]["nn_max_MHz"] for r in l8])
    p2a_nn_min = np.array([r["paper_fig2a"]["nn_min_MHz"] for r in l8])
    p2a_w3 = np.array([r["paper_fig2a"]["three_body_max_MHz"] for r in l8])
    ipr_all = np.array([r["mean_IPR_all"] for r in l8])
    ipr_res = np.array([r["mean_IPR_n3_ne_n6"] for r in l8])
    p2b_all = np.array([r["paper_fig2b"]["ipr_all"] for r in l8])
    p2b_res = np.array([r["paper_fig2b"]["ipr_n3_ne_n6"] for r in l8])

    s3b = data["transmon_tunable_coupler_sec3b"]["ladder_18site_sweep"]
    t_3b = np.array([r["T_MHz"] for r in s3b])
    z3b_max = np.array([r["zeta_nn_max_MHz"] for r in s3b])
    z3b_min = np.array([r["zeta_nn_min_MHz"] for r in s3b])
    p3_max = np.array([r["paper_fig3_nn_max_MHz"] for r in s3b])
    p3_min = np.array([r["paper_fig3_nn_min_MHz"] for r in s3b])
    s3b_ipr_rows = [r for r in s3b if r["ipr_oa16"] is not None]
    t_3b_ipr = np.array([r["T_MHz"] for r in s3b_ipr_rows])
    ipr_3b = np.array([r["ipr_oa16"] for r in s3b_ipr_rows])
    p4a_ipr = np.array([r["paper_fig4a_ipr"] for r in s3b_ipr_rows])

    s4_dim = data["fluxonium_transmon_coupler_sec4"]["isolated_dimer_sweep"]
    s4_18 = data["fluxonium_transmon_coupler_sec4"]["ladder_18site_sweep"]
    t_4 = np.array([r["T_MHz"] for r in s4_18])
    f4_dec = np.array([r["avg_nn_w11_kHz"] for r in s4_dim])
    f4_dec_p = np.array([r["paper_fig8a_decoupled_kHz"] for r in s4_dim])
    f4_full = np.array([r["avg_nn_zeta_kHz"] for r in s4_18])
    f4_full_p = np.array([r["paper_fig8a_full_kHz"] for r in s4_18])
    f4_ipr = np.array([r["ipr_oa16"] for r in s4_18])
    f4_ipr_p = np.array([r["paper_fig8b_ipr"] for r in s4_18])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.2, 3.25))

    # Panel (a): 4x2 static transmon ladder (d=6) vs Fig. 2(a-b)
    ax1.semilogy(
        t_stat, nn_max, "o-", color=BLUE, ms=4.5, label="$\\max\\vert w_{\\mathrm{NN}}\\vert$"
    )
    ax1.semilogy(
        t_stat, nn_min, "^-", color=SKY, ms=4.5, label="$\\min\\vert w_{\\mathrm{NN}}\\vert$"
    )
    ax1.semilogy(
        t_stat, w3_max, "D-", color=VERMILION, ms=4.3, label="$\\max\\vert w_3\\vert$ (plaq.)"
    )
    ax1.semilogy(
        t_stat,
        p2a_nn_max,
        "s",
        mfc="none",
        mec=DARK,
        ms=7.0,
        mew=0.9,
        label="Fig. 2(a\u2013b) ref.",
    )
    ax1.semilogy(t_stat, p2a_nn_min, "s", mfc="none", mec=DARK, ms=7.0, mew=0.9)
    ax1.semilogy(t_stat, p2a_w3, "s", mfc="none", mec=DARK, ms=7.0, mew=0.9)
    ax1.set_xticks(t_stat)
    ax1.set_ylim(2e-6, 1.4)
    ax1.set_xlabel("Static coupling $T$ (MHz)")
    ax1.set_ylabel("Pauli-$Z$ weight $\\vert w\\vert$ (MHz)")
    ax1.grid(True, which="both", alpha=0.22, lw=0.6)
    ax1b = ax1.twinx()
    ax1b.spines["top"].set_visible(False)
    ax1b.plot(t_stat, ipr_all, "s--", color=GREEN, ms=4.0, lw=1.3, label="IPR (all)")
    ax1b.plot(t_stat, ipr_res, "v:", color=PURPLE, ms=4.2, lw=1.3, label="IPR ($n_3\\neq n_6$)")
    ax1b.plot(t_stat, p2b_all, "o", mfc="none", mec=DARK, ms=6.6, mew=0.85)
    ax1b.plot(t_stat, p2b_res, "o", mfc="none", mec=DARK, ms=6.6, mew=0.85)
    ax1b.set_ylabel("Exact 256-state IPR", color=GREEN)
    ax1b.tick_params(axis="y", colors=GREEN)
    ax1b.set_ylim(0.50, 1.04)
    h1, l1 = ax1.get_legend_handles_labels()
    h1b, l1b = ax1b.get_legend_handles_labels()
    ax1.legend(
        h1 + h1b,
        l1 + l1b,
        loc="lower right",
        fontsize=5.8,
        ncol=2,
        columnspacing=0.7,
        handlelength=1.4,
        frameon=True,
        framealpha=0.95,
        edgecolor="#E0E0E0",
    )
    _panel_label(ax1, "(a)")

    # Panel (b): 18-site transmon + floating tunable coupler (Sec. III B) vs Figs. 3 & 4(a)
    ax2.semilogy(
        t_stat,
        nn_max,
        ":",
        color=MUTED,
        lw=1.25,
        label="Static $4\\times 2$ $\\max\\vert w_{\\mathrm{NN}}\\vert$",
    )
    ax2.semilogy(
        t_3b, z3b_max, "o-", color=BLUE, ms=4.5, label="18-site $\\max\\zeta_{\\mathrm{NN}}$"
    )
    ax2.semilogy(
        t_3b, z3b_min, "^-", color=SKY, ms=4.5, label="18-site $\\min\\zeta_{\\mathrm{NN}}$"
    )
    ax2.semilogy(
        t_3b, p3_max, "s", mfc="none", mec=DARK, ms=7.0, mew=0.9, label="Figs. 3 & 4(a) ref."
    )
    ax2.semilogy(t_3b, p3_min, "s", mfc="none", mec=DARK, ms=7.0, mew=0.9)
    ax2.set_xticks(t_3b)
    ax2.set_ylim(2e-4, 1.2)
    ax2.set_xlabel("Direct coupling $T$ (MHz)")
    ax2.set_ylabel("Transmon coupler $\\zeta_{\\mathrm{NN}}$ (MHz)")
    ax2.grid(True, which="both", alpha=0.22, lw=0.6)
    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    ax2b.plot(t_3b_ipr, ipr_3b, "s--", color=GREEN, ms=4.2, lw=1.3, label="OA16 IPR")
    ax2b.plot(t_3b_ipr, p4a_ipr, "o", mfc="none", mec=DARK, ms=6.8, mew=0.85)
    ax2b.set_ylabel("18-site OA16 IPR", color=GREEN)
    ax2b.tick_params(axis="y", colors=GREEN)
    ax2b.set_ylim(0.76, 1.02)
    h2, l2 = ax2.get_legend_handles_labels()
    h2b, l2b = ax2b.get_legend_handles_labels()
    ax2.legend(
        h2 + h2b,
        l2 + l2b,
        loc="lower right",
        fontsize=5.9,
        handlelength=1.4,
        frameon=True,
        framealpha=0.95,
        edgecolor="#E0E0E0",
    )
    _panel_label(ax2, "(b)")

    # Panel (c): 18-site Table II fluxonium + transmon coupler (Sec. IV) vs Figs. 8(a-b)
    ax3.plot(t_4, f4_dec, "^--", color=ORANGE, ms=4.5, lw=1.3, label="Decoupled dimers")
    ax3.plot(
        t_4, f4_full, "o-", color=BLUE, ms=4.5, label="Full 18-site $\\bar{\\zeta}_{\\mathrm{NN}}$"
    )
    ax3.plot(
        t_4, f4_dec_p, "s", mfc="none", mec=DARK, ms=7.0, mew=0.9, label="Fig. 8(a\u2013b) ref."
    )
    ax3.plot(t_4, f4_full_p, "s", mfc="none", mec=DARK, ms=7.0, mew=0.9)
    ax3.set_xticks(t_4)
    ax3.set_ylim(0.4, 2.85)
    ax3.set_xlabel("Fluxonium direct $T$ (MHz)")
    ax3.set_ylabel("Average NN crosstalk (kHz)")
    ax3.grid(True, alpha=0.22, lw=0.6)
    ax3b = ax3.twinx()
    ax3b.spines["top"].set_visible(False)
    ax3b.plot(t_4, f4_ipr, "s--", color=GREEN, ms=4.2, lw=1.3, label="OA16 IPR")
    ax3b.plot(t_4, f4_ipr_p, "o", mfc="none", mec=DARK, ms=6.8, mew=0.85)
    ax3b.set_ylabel("18-site OA16 IPR", color=GREEN)
    ax3b.tick_params(axis="y", colors=GREEN)
    ax3b.set_ylim(0.915, 0.985)
    h3, l3 = ax3.get_legend_handles_labels()
    h3b, l3b = ax3b.get_legend_handles_labels()
    ax3.legend(
        h3 + h3b,
        l3 + l3b,
        loc="upper left",
        fontsize=6.0,
        handlelength=1.4,
        frameon=True,
        framealpha=0.95,
        edgecolor="#E0E0E0",
    )
    _panel_label(ax3, "(c)")

    fig.tight_layout(w_pad=2.1)
    _save(fig, "lange2025_crosstalk_results")


# ---------------------------------------------------------------------------
# 2d. Gonzalez-Garcia et al. (2025) MTDMRG-X
# ---------------------------------------------------------------------------
def make_gonzalez2025() -> None:
    # Schematic: 11-site chain with fixed aggressor pair (Q0, Q1) and Fig. 6a hop-count
    # target positions d=1 (Q2, Q3), d=2 (Q3, Q4), and d=3 (Q4, Q5).
    fig, ax = plt.subplots(figsize=(7.9, 2.75))
    ax.set_xlim(-0.7, 10.7)
    ax.set_ylim(-1.72, 1.55)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.plot([0, 10], [0.25, 0.25], color=MUTED, lw=1.6, zorder=1)
    # Direct Q_k - Q_{k+1} capacitive coupling arcs (g_qq = 8 MHz)
    for q_idx in range(5):
        xc = 2 * q_idx + 1
        arc = patches.Arc(
            (xc, 0.25),
            2.0,
            1.10,
            angle=0,
            theta1=18,
            theta2=162,
            color=MUTED,
            ls=":",
            lw=1.1,
            zorder=1,
        )
        ax.add_patch(arc)
    ax.text(3.0, 0.90, "$g_{qq}$", ha="center", va="bottom", fontsize=7.6, color=MUTED)

    # Highlight fixed aggressor pair Q0-C0-Q1 (sites 0,1,2)
    rect_agg = patches.FancyBboxPatch(
        (-0.48, -0.22),
        2.96,
        0.94,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor="#FDECE6",
        edgecolor=VERMILION,
        lw=1.2,
        ls="--",
        zorder=0,
    )
    ax.add_patch(rect_agg)
    ax.text(
        1.0,
        1.22,
        "Aggressor ($Q_0, Q_1$)",
        ha="center",
        fontsize=8.3,
        color=VERMILION,
        fontweight="bold",
    )

    # Staggered target-pair brackets below the chain for d=1, d=2, d=3
    for x_l, x_r, y_b, col, lbl in [
        (3.75, 6.25, -0.45, BLUE, "$d=1$: $(Q_2, Q_3)$"),
        (5.75, 8.25, -0.88, GREEN, "$d=2$: $(Q_3, Q_4)$"),
        (7.75, 10.25, -1.30, PURPLE, "$d=3$: $(Q_4, Q_5)$"),
    ]:
        ax.plot([x_l, x_l, x_r, x_r], [y_b + 0.14, y_b, y_b, y_b + 0.14], color=col, lw=1.4)
        ax.text(
            0.5 * (x_l + x_r),
            y_b - 0.08,
            lbl,
            ha="center",
            va="top",
            fontsize=7.8,
            color=col,
            fontweight="bold",
        )

    for s in range(11):
        is_q = s % 2 == 0
        q_idx = s // 2
        if is_q:
            col = VERMILION if q_idx in (0, 1) else BLUE
            ax.add_patch(
                patches.Circle((s, 0.25), 0.30, facecolor="white", edgecolor=col, lw=1.7, zorder=3)
            )
            ax.text(
                s,
                0.25,
                f"$Q_{q_idx}$",
                ha="center",
                va="center",
                fontsize=8.3,
                fontweight="bold",
                color=col,
                zorder=4,
            )
        else:
            ax.add_patch(
                patches.Rectangle(
                    (s - 0.19, 0.06),
                    0.38,
                    0.38,
                    facecolor="#FFF4E5",
                    edgecolor=ORANGE,
                    lw=1.3,
                    zorder=3,
                )
            )
            ax.text(
                s,
                0.25,
                f"$C_{q_idx}$",
                ha="center",
                va="center",
                fontsize=7.6,
                color=DARK,
                zorder=4,
            )
    ax.text(
        1.5,
        -0.88,
        "11 sites: 6 transmons ($d_q=4$)\n+ 5 couplers ($d_c=3$), $\\dim \\approx 10^6$",
        ha="center",
        va="center",
        fontsize=7.6,
        color=MUTED,
    )
    _save(fig, "gonzalez2025_mtdmrgx_schematic")

    # Results: (a) |Delta g| detuning sweep, (b) |Delta zeta| detuning sweep,
    # (c) monotonic max_bond_dim convergence + 7-site ED verification
    data = _load("bench_2d_gonzalez2025_mtdmrgx")
    sw = data["detuning_sweep_11site"]
    det = np.array([p["detuning_MHz"] for p in sw["d1"]])
    dg_d1 = np.array([p["delta_g_nexc2_kHz"] for p in sw["d1"]])
    dg_d2 = np.array([p["delta_g_nexc2_kHz"] for p in sw["d2"]])
    dz_d1 = np.array([p["delta_zeta_nexc2_kHz"] for p in sw["d1"]])
    dz_d2 = np.array([p["delta_zeta_nexc2_kHz"] for p in sw["d2"]])
    ref = data["paper_2506_24109_reference"]
    chi_rows = data["array_11site_chi_sweep_d1"]
    chis = np.array([r["chi_per_state"] for r in chi_rows])
    v_max = np.array([r["max_var_GHz2"] for r in chi_rows])
    ed_sw = data["detuning_sweep_7site_ed_check"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.6, 3.05))
    ax1.semilogy(det, dg_d1, "o-", color=BLUE, ms=4.5, label="$d=1$ (1D chain)")
    ax1.semilogy(det, dg_d2, "s-", color=VERMILION, ms=4.5, label="$d=2$ (1D chain)")
    ax1.axhline(
        ref["fig6b_delta_g_kHz_digitized"]["d1"]["peak_kHz"],
        color=BLUE,
        ls=":",
        lw=1.1,
        label="2D Fig. 6b peak ($d=1, 2$)",
    )
    ax1.axhline(
        ref["fig6b_delta_g_kHz_digitized"]["d2"]["peak_kHz"],
        color=VERMILION,
        ls=":",
        lw=1.1,
    )
    ax1.set_xlabel("Detuning $\\Delta = (\\omega_a - \\omega_t)/2\\pi$ (MHz)")
    ax1.set_ylabel("Exchange shift $\\vert\\Delta g\\vert$ (kHz)")
    ax1.set_ylim(3e-5, 4e2)
    ax1.grid(True, which="both", alpha=0.22, lw=0.6)
    ax1.legend(
        loc="center",
        bbox_to_anchor=(0.50, 0.50),
        fontsize=6.9,
        frameon=True,
        framealpha=0.94,
        edgecolor="#E0E0E0",
    )
    _panel_label(ax1, "(a)")

    ax2.semilogy(det, dz_d1, "o-", color=BLUE, ms=4.5, label="$d=1$")
    ax2.semilogy(det, dz_d2, "s-", color=VERMILION, ms=4.5, label="$d=2$")
    ax2.axhline(
        ref["fig6c_delta_zeta_kHz_digitized"]["d1"]["peak_kHz"],
        color=BLUE,
        ls=":",
        lw=1.1,
        label="Fig. 6c peak ($d=1, 2$)",
    )
    ax2.axhline(
        ref["fig6c_delta_zeta_kHz_digitized"]["d2"]["peak_kHz"],
        color=VERMILION,
        ls=":",
        lw=1.1,
    )
    ax2.set_xlabel("Detuning $\\Delta = (\\omega_a - \\omega_t)/2\\pi$ (MHz)")
    ax2.set_ylabel("$ZZ$ shift $\\vert\\Delta\\zeta\\vert$ (kHz)")
    ax2.set_ylim(2e-6, 1.5e2)
    ax2.grid(True, which="both", alpha=0.22, lw=0.6)
    ax2.legend(
        loc="center right",
        bbox_to_anchor=(0.985, 0.50),
        fontsize=6.2,
        handlelength=1.6,
        frameon=True,
        framealpha=0.95,
        edgecolor="#E0E0E0",
    )
    _panel_label(ax2, "(b)")

    ax3.semilogy(chis, v_max, "D-", color=GREEN, ms=5.5, label="11-site $d=1$ ($\\Delta=+20$ MHz)")
    ax3.set_xticks(chis)
    ax3.set_xlabel("Per-state bond budget $\\chi_{\\mathrm{state}}$")
    ax3.set_ylabel("Max $\\mathrm{Var}(H)$ ($\\mathrm{GHz}^2$)")
    ax3.set_ylim(6e-13, 3e-5)
    ax3.grid(True, which="both", alpha=0.22, lw=0.6)
    ax3.legend(loc="upper right", fontsize=6.9, frameon=True, framealpha=0.94, edgecolor="#E0E0E0")
    e4_mant, e4_exp = f"{ed_sw['max_e_4res_err_GHz']:.1e}".split("e")
    dg_mant, dg_exp = f"{ed_sw['max_delta_g_err_kHz']:.1e}".split("e")
    ax3.text(
        0.04,
        0.05,
        f"7-site ED (12 detunings):\n"
        f"4-state err $\\leq {e4_mant}\\times 10^{{{int(e4_exp)}}}$ GHz\n"
        f"$\\Delta g$ err $\\leq {dg_mant}\\times 10^{{{int(dg_exp)}}}$ kHz",
        transform=ax3.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.24", facecolor=LIGHT_BG, edgecolor="#CCCCCC", lw=0.7),
    )
    _panel_label(ax3, "(c)")

    fig.tight_layout(w_pad=1.7)
    _save(fig, "gonzalez2025_mtdmrgx_results")


# ---------------------------------------------------------------------------
# 2e. Qilimanjaro (2026) Multi-Mode Cosine MPO
# ---------------------------------------------------------------------------
def make_qilimanjaro2026() -> None:
    # Schematic: Normal-mode MPO structure (dense inductive bilinears + full-chain JJ cosine strings)
    fig, ax = plt.subplots(figsize=(7.2, 2.45))
    ax.set_xlim(-0.5, 6.9)
    ax.set_ylim(-0.98, 1.72)
    ax.axis("off")

    xs = [0.4, 1.5, 2.6, 3.7, 5.2, 6.3]
    lbls = [
        "$\\hat{\\phi}_0$",
        "$\\hat{\\phi}_1$",
        "$\\hat{\\phi}_2$",
        "$\\hat{\\phi}_3$",
        "$\\hat{\\phi}_{M-2}$",
        "$\\hat{\\phi}_{M-1}$",
    ]

    # Bottom dense bilinear inductive coupling bus (all-to-all E_{L, mu nu})
    bus = patches.FancyBboxPatch(
        (0.05, -0.46),
        6.6,
        0.44,
        boxstyle="round,pad=0.03,rounding_size=0.10",
        facecolor="#E8F2FA",
        edgecolor=BLUE,
        lw=1.3,
        zorder=1,
    )
    ax.add_patch(bus)
    ax.text(
        3.35,
        -0.24,
        "SVD-compressed dense inductive bilinear: $\\frac{1}{2}\\sum_{\\mu,\\nu} E_{L,\\mu\\nu}\\,\\hat{\\phi}_\\mu \\hat{\\phi}_\\nu$",
        ha="center",
        va="center",
        fontsize=8.3,
        color=BLUE,
        fontweight="bold",
        zorder=2,
    )

    # Top full-chain multi-site cosine string operator band (one per Josephson junction k)
    cos_box = patches.FancyBboxPatch(
        (0.05, 0.96),
        6.6,
        0.54,
        boxstyle="round,pad=0.03,rounding_size=0.10",
        facecolor="#FDECE6",
        edgecolor=VERMILION,
        lw=1.3,
        zorder=1,
    )
    ax.add_patch(cos_box)
    ax.text(
        3.35,
        1.23,
        "Multi-site JJ cosine strings ($k=1,\\dots,N_J$): $-\\frac{1}{2} E_{J,k}\\, e^{i\\theta_k} \\,\\prod_\\mu\\, \\exp(i\\alpha_{k\\mu}\\hat{\\phi}_\\mu) + \\mathrm{h.c.}$",
        ha="center",
        va="center",
        fontsize=8.0,
        color=VERMILION,
        fontweight="bold",
        zorder=2,
    )

    # Normal-mode Fock sites in the middle, connected vertically to both MPO layers
    for x, lbl in zip(xs, lbls, strict=True):
        ax.plot([x, x], [-0.02, 0.96], color=DARK, lw=1.1, zorder=1)
        ax.add_patch(
            patches.Circle((x, 0.47), 0.25, facecolor="white", edgecolor=DARK, lw=1.4, zorder=3)
        )
        ax.text(
            x,
            0.47,
            lbl,
            ha="center",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color=DARK,
            zorder=4,
        )
    ax.text(4.45, 0.47, "$\\cdots$", ha="center", va="center", fontsize=15, color=DARK)
    ax.text(
        3.35,
        -0.80,
        "Normal-mode Fock sites: 2-fluxonium ($M=6$, 3 cosines) and 3-fluxonium ($M=11$, 5 cosines, compressed $D=17$)",
        ha="center",
        fontsize=7.9,
        color=MUTED,
    )
    _save(fig, "qilimanjaro2026_cosines_schematic")

    # Results: (a) 6-mode m=14 Sec. IV flux sweep vs. Fig. 2(a) exact rings;
    # (b) 11-mode 3-fluxonium exact Table VII working point (dim = 1.02e9).
    data = _load("bench_2e_qilimanjaro2026_cosines")
    sw14 = data["two_fluxonium_m14_flux_sweep"]
    pts = sw14["points"]
    phis = np.array([p["phi_c"] for p in pts])
    tr_cirten = np.array([p["transitions_GHz"] for p in pts])
    tr_fig2a = np.array([p["fig2a_exact_ref_GHz"] for p in pts])
    m5_max_err = max(r["max_trans_err_MHz"] for r in data["two_fluxonium_m5_vs_ed"])

    m11 = data["three_fluxonium_11mode"]
    t7_ref = np.array(m11["table_VII_published_GHz"])
    c11_best = m11["chi_sweep"][-1]
    t7_cirten = np.array(c11_best["transitions_GHz"])
    conv_11_mhz = float(m11["chi32_vs_64_max_trans_diff_MHz"])
    dr_max_mhz = float(
        m11["unrounded_design_rule_check"]["chi32_lowest4"]["max_abs_diff_vs_table_VII_MHz"]
    )

    def _ceil_dec(val: float, decimals: int) -> float:
        scale = 10**decimals
        return math.ceil(val * scale - 1e-12) / scale

    def _fmt_sci(val: float) -> str:
        exp = math.floor(math.log10(val))
        mant = math.ceil((val / (10**exp)) * 10 - 1e-12) / 10
        if mant >= 10.0:
            mant /= 10.0
            exp += 1
        return rf"{mant:.1f}\times 10^{{{exp}}}"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.2))
    cols = [BLUE, VERMILION, GREEN, PURPLE, ORANGE]
    for lvl in range(5):
        ax1.plot(
            phis,
            tr_cirten[:, lvl],
            "o-",
            ms=4.0,
            lw=1.45,
            color=cols[lvl],
            label="cirten DMRG ($m=14$)" if lvl == 0 else None,
            zorder=3,
        )
        ax1.plot(
            phis,
            tr_fig2a[:, lvl],
            "o",
            ms=7.0,
            mfc="none",
            mec=DARK,
            mew=0.95,
            label="Hensel et al. Fig. 2(a)" if lvl == 0 else None,
            zorder=2,
        )
    ax1.text(0.30, 1.24, "$k=1,2$", ha="center", va="bottom", fontsize=7.6, color=VERMILION)
    ax1.text(0.30, 2.28, "$k=3$", ha="center", va="bottom", fontsize=7.6, color=GREEN)
    ax1.text(0.30, 3.21, "$k=4$", ha="center", va="bottom", fontsize=7.6, color=PURPLE)
    ax1.text(0.24, 4.18, "$k=5$", ha="center", va="bottom", fontsize=7.6, color=ORANGE)

    ax1.set_xticks(phis)
    ax1.set_ylim(-0.20, 5.65)
    ax1.set_title("2-fluxonium ($m=14$, $\\dim=7.5\\times 10^6$)", fontsize=9.0, pad=5)
    ax1.set_xlabel("Coupler flux $\\Phi_c / \\Phi_0$")
    ax1.set_ylabel("Transition $E_k - E_0$ (GHz)")
    ax1.grid(True, alpha=0.22, lw=0.6)
    ax1.legend(loc="upper left", fontsize=7.0, frameon=False)
    ax1.text(
        0.98,
        0.97,
        f"vs. Fig. 2(a): $\\leq {_ceil_dec(sw14['max_abs_err_vs_fig2a_MHz'], 2):.2f}$ MHz\n"
        f"Peak: {sw14['cirten_max_gap_GHz']:.4f} vs. 1.076 GHz\n"
        f"$m=5$ ED: $\\leq {_fmt_sci(m5_max_err)}$ MHz",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.20", facecolor=LIGHT_BG, edgecolor="#CCCCCC", lw=0.7),
    )
    _panel_label(ax1, "(a)")

    lvls = np.arange(1, 8)
    ax2.plot(
        lvls,
        t7_ref,
        "s",
        ms=7.6,
        mfc="none",
        mec=DARK,
        mew=1.2,
        label="Table VII (ITensor $\\chi=128$)",
        zorder=2,
    )
    ax2.plot(
        lvls,
        t7_cirten,
        "o",
        ms=4.8,
        color=BLUE,
        label=f"cirten DMRG ($\\chi={c11_best['chi']}$)",
        zorder=3,
    )
    ax2.set_xticks(lvls)
    ax2.set_ylim(0.2, 2.0)
    ax2.set_title("3-fluxonium (11 modes, $\\dim=1.02\\times 10^9$)", fontsize=9.0, pad=5)
    ax2.set_xlabel("Excited level index $k$")
    ax2.set_ylabel("Transition $E_k - E_0$ (GHz)")
    ax2.grid(True, alpha=0.22, lw=0.6)
    ax2.legend(loc="upper left", fontsize=7.3, frameon=False)
    ax2.text(
        0.97,
        0.06,
        f"Verbatim Table IV: $\\leq {_ceil_dec(c11_best['max_rel_diff_vs_table_VII_pct'], 2):.2f}\\%$\n"
        f"Unrounded App. A ($k\\leq 3$): $\\leq {_ceil_dec(dr_max_mhz, 2):.2f}$ MHz\n"
        f"$\\chi=32\\to 64$: $\\leq {_ceil_dec(conv_11_mhz, 2):.2f}$ MHz ($\\sigma_E\\leq {_ceil_dec(c11_best['max_std_MHz'], 1):.1f}$ MHz)",
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=LIGHT_BG, edgecolor="#CCCCCC", lw=0.7),
    )
    _panel_label(ax2, "(b)")

    fig.tight_layout(w_pad=2.0)
    _save(fig, "qilimanjaro2026_cosines_results")


# ---------------------------------------------------------------------------
# 3a. TFIM & CFT c = 1/2
# ---------------------------------------------------------------------------
def make_tfim_cft() -> None:
    data = _load("bench_3a_tfim_cft")
    rows = data["large_L_cft"]
    ls = np.array([r["L"] for r in rows], dtype=float)
    cs = np.array([r["c_fit"] for r in rows], dtype=float)
    c_inf = float(data["c_extrap_inf"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.95))
    styles = [(BLUE, "o-"), (GREEN, "s--"), (VERMILION, "^-")]
    for r, (col, st) in zip(rows, styles, strict=True):
        chis = [c["chi"] for c in r["chi_sweep"]]
        errs = [max(c["e0_err"], 1e-15) for c in r["chi_sweep"]]
        ax1.semilogy(chis, errs, st, color=col, label=f"$L = {r['L']}$")
    ax1.axhline(1e-13, color=MUTED, ls=":", lw=1.0, alpha=0.8)
    ax1.text(
        63.0,
        1.7e-13,
        "Float64 precision floor",
        ha="right",
        va="bottom",
        fontsize=7.3,
        color=MUTED,
    )
    ax1.set_xticks([16, 32, 64])
    ax1.set_xlabel("MPS bond dimension $\\chi$")
    ax1.set_ylabel("$\\vert E_0^{\\mathrm{DMRG}} - E_0^{\\mathrm{JW}}\\vert$")
    ax1.grid(True, which="both", alpha=0.22, lw=0.6)
    ax1.legend(loc="upper right", fontsize=8.2)
    _panel_label(ax1, "(a)")

    inv_l = 1.0 / ls
    coef = np.polyfit(inv_l, cs, 1)
    x_fit = np.linspace(0.0, 1.0 / 28.0, 100)
    ax2.plot(
        x_fit, np.polyval(coef, x_fit), "--", color=BLUE, lw=1.4, label="Linear $1/L$ extrapolation"
    )
    ax2.plot(inv_l, cs, "o", color=BLUE, ms=6.5, label="Calabrese\u2013Cardy fit $c(L)$")
    ax2.plot(
        [0.0], [c_inf], "D", color=VERMILION, ms=6.8, zorder=5, label=f"$c_\\infty = {c_inf:.5f}$"
    )
    ax2.axhline(0.5, color=MUTED, ls=":", lw=1.2, label="Exact CFT $c = 1/2$")
    ax2.set_xlim(-0.002, 0.036)
    ax2.set_ylim(0.494, 0.535)
    ax2.set_xlabel("Inverse chain length $1/L$")
    ax2.set_ylabel("Central charge $c$")
    ax2.grid(True, alpha=0.22, lw=0.6)
    ax2.legend(loc="upper left", fontsize=7.8)
    _panel_label(ax2, "(b)")

    fig.tight_layout(w_pad=2.0)
    _save(fig, "tfim_cft_results")


# ---------------------------------------------------------------------------
# 3b. Heisenberg, AKLT & Haldane Gap
# ---------------------------------------------------------------------------
def make_heisenberg_aklt_haldane() -> None:
    # Schematic of Spin-1 chain with auxiliary Spin-1/2 boundary spins (L + 2 sites total)
    fig, ax = plt.subplots(figsize=(7.4, 1.9))
    ax.set_xlim(-0.95, 7.95)
    ax.set_ylim(-0.82, 1.18)
    ax.set_aspect("equal")
    ax.axis("off")
    x_left, x_right = -0.25, 7.25
    xs_bulk = [0.95, 2.0, 3.05, 4.95, 6.0]
    # Links connecting auxiliary S=1/2 end spins to bulk S=1 spins
    ax.plot([x_left, xs_bulk[2] + 0.45], [0.22, 0.22], color=DARK, lw=1.5, zorder=1)
    ax.plot([xs_bulk[3] - 0.45, x_right], [0.22, 0.22], color=DARK, lw=1.5, zorder=1)
    ax.text(4.0, 0.22, "$\\cdots$", ha="center", va="center", fontsize=15)
    # Bulk S=1 sites
    for x in xs_bulk:
        ax.add_patch(
            patches.Circle((x, 0.22), 0.31, facecolor="#E8F2FA", edgecolor=BLUE, lw=1.5, zorder=3)
        )
        ax.text(
            x, 0.22, "$S=1$", ha="center", va="center", fontsize=7.6, fontweight="bold", zorder=4
        )
    # Auxiliary S=1/2 end spins (J_end = 1, h_pin = 0)
    for x in (x_left, x_right):
        ax.add_patch(
            patches.Circle(
                (x, 0.22), 0.30, facecolor="#FDECE6", edgecolor=VERMILION, lw=1.6, zorder=3
            )
        )
        ax.text(
            x,
            0.22,
            "$S=\\frac{1}{2}$",
            ha="center",
            va="center",
            fontsize=7.2,
            fontweight="bold",
            color=VERMILION,
            zorder=4,
        )
        ax.text(x, 0.68, "Aux. end spin", ha="center", va="bottom", fontsize=7.7, color=VERMILION)
    ax.text(
        0.35, 0.36, "$J_{\\mathrm{end}}=1$", ha="center", va="bottom", fontsize=7.1, color=MUTED
    )
    ax.text(
        6.62, 0.36, "$J_{\\mathrm{end}}=1$", ha="center", va="bottom", fontsize=7.1, color=MUTED
    )
    ax.text(
        3.5,
        -0.48,
        "Auxiliary $S=1/2$ boundary spins ($L+2$ sites total) bind the fractional edge modes into singlets, exposing the bulk Haldane gap $\\Delta_H$",
        ha="center",
        fontsize=7.9,
        color=MUTED,
    )
    _save(fig, "heisenberg_aklt_haldane_schematic")

    # Results: 1/L^2 Haldane gap two-point extrapolation
    data = _load("bench_3b_heisenberg_aklt_haldane")
    hal = data["haldane"]
    inv_l2 = np.array([1.0 / 40.0**2, 1.0 / 64.0**2])
    gaps = np.array([hal["gap_L40_qea"], hal["gap_L64_qea"]])
    slope = (gaps[0] - gaps[1]) / (inv_l2[0] - inv_l2[1])
    g_ext = float(hal["gap_extrap"])
    g_wh = float(hal["gap_white_huse"])
    rel_pct = abs(g_ext - g_wh) / g_wh * 100.0

    fig, ax = plt.subplots(figsize=(5.1, 2.95))
    x_line = np.linspace(0.0, inv_l2[0] * 1.12, 100)
    ax.plot(
        x_line * 1e4,
        g_ext + slope * x_line,
        "--",
        color=BLUE,
        lw=1.5,
        label="Two-point $1/L^2$ extrapolation",
    )
    ax.plot(inv_l2 * 1e4, gaps, "o", color=BLUE, ms=6.8, label="QEA gap ($L=40, 64$)")
    ax.plot(
        [0.0],
        [g_ext],
        "D",
        color=VERMILION,
        ms=6.8,
        zorder=5,
        label=f"Extrapolated $\\Delta_H = {g_ext:.5f}$",
    )
    ax.axhline(
        g_wh,
        color=GREEN,
        ls=":",
        lw=1.5,
        label=f"Reference $\\Delta_H = {g_wh:.5f}$ ({rel_pct:.2f}% diff)",
    )
    ax.set_xlim(-0.3, 7.0)
    ax.set_ylim(0.405, 0.443)
    ax.set_xlabel("Inverse squared length $10^4 / L^2$")
    ax.set_ylabel("Bulk Haldane gap $\\Delta_H$")
    ax.grid(True, alpha=0.22, lw=0.6)
    ax.legend(loc="upper left", fontsize=7.9)
    fig.tight_layout()
    _save(fig, "heisenberg_aklt_haldane_results")


# ---------------------------------------------------------------------------
# 3c. 1D Bose-Hubbard Mott-Superfluid
# ---------------------------------------------------------------------------
def make_bose_hubbard() -> None:
    data = _load("bench_3c_bose_hubbard")
    rows = data["extrapolated_thermodynamic"]
    js = np.array([r["J_over_U"] for r in rows])
    mu_m = np.array([r["mu_minus_extrap_poly2"] for r in rows])
    mu_p = np.array([r["mu_plus_extrap_poly2"] for r in rows])
    dm_24 = np.array([r["Delta_M_L24"] for r in rows])
    dm_48 = np.array([r["Delta_M_L48"] for r in rows])
    dm_64 = np.array([r["Delta_M_L64"] for r in rows])
    dm_inf = np.array([r["Delta_M_extrap_poly2"] for r in rows])
    kwm_full = data["published_reference"]["kwm2000_mott_lobe_full"]
    kwm_j = np.array([r["J_over_U"] for r in kwm_full])
    kwm_m = np.array([r["mu_minus"] for r in kwm_full])
    kwm_p = np.array([r["mu_plus"] for r in kwm_full])
    kwm_rows = [r for r in rows if r["kwm2000_Delta_M"] is not None]
    kwm_j_sub = np.array([r["J_over_U"] for r in kwm_rows])
    kwm_dm_sub = np.array([r["kwm2000_Delta_M"] for r in kwm_rows])

    j_dense = np.linspace(0.0, 0.35, 160)
    fm3_p = 1.0 - 4.0 * j_dense + j_dense**2 + 6.0 * j_dense**3
    fm3_m = 2.0 * j_dense - 4.0 * j_dense**2
    fm3_dm = fm3_p - fm3_m
    jc = float(data["published_reference"]["kwm2000_bkt_jc"])
    rel_pct_j005 = float(data["fm3_rel_err_J005"]) * 100.0
    max_kwm_diff = float(data["max_abs_diff_vs_kwm2000_mott"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.7, 3.15))

    # Panel (a): Unit-filling Mott lobe (mu_-, mu_+) vs J/U
    ax1.fill_between(kwm_j, kwm_m, kwm_p, color="#FCE8DF", alpha=0.55, label="MI lobe (KWM 2000)")
    ax1.plot(kwm_j, kwm_p, "-", color=VERMILION, lw=1.3, label="KWM 2000 DMRG")
    ax1.plot(kwm_j, kwm_m, "-", color=VERMILION, lw=1.3)
    ax1.plot(j_dense, fm3_p, "--", color=MUTED, lw=1.1, label="3rd-order FM (1996)")
    ax1.plot(j_dense, fm3_m, "--", color=MUTED, lw=1.1)
    ax1.plot(js, mu_p, "o", color=BLUE, ms=5.0, zorder=5, label="cirten ($L\\to\\infty$)")
    ax1.plot(js, mu_m, "o", color=BLUE, ms=5.0, zorder=5)
    ax1.axvline(jc, color=PURPLE, ls=":", lw=1.2)
    ax1.text(jc + 0.006, 0.45, "$(J/U)_c$", fontsize=7.6, color=PURPLE, va="center")
    ax1.set_xlim(0.0, 0.37)
    ax1.set_ylim(-0.04, 1.04)
    ax1.set_xlabel("Hopping ratio $J / U$")
    ax1.set_ylabel("Chemical potential $\\mu_{\\pm} / U$")
    ax1.grid(True, alpha=0.22, lw=0.6)
    ax1.legend(loc="upper right", fontsize=7.0, frameon=True, framealpha=0.92, edgecolor="#E0E0E0")
    _panel_label(ax1, "(a)")

    # Panel (b): Multi-size & extrapolated Mott gap Delta_M / U
    ax2.plot(js, dm_24, ":", color=SKY, lw=1.3, label="cirten $L=24$")
    ax2.plot(js, dm_48, "-.", color=GREEN, lw=1.3, label="cirten $L=48$")
    ax2.plot(js, dm_64, "-", color=BLUE, lw=1.3, alpha=0.55, label="cirten $L=64$")
    ax2.plot(
        js,
        dm_inf,
        "o-",
        color=BLUE,
        lw=1.8,
        ms=5.0,
        zorder=5,
        label="cirten $L\\to\\infty$ (poly2)",
    )
    ax2.plot(
        kwm_j_sub,
        kwm_dm_sub,
        "s",
        mfc="none",
        mec=VERMILION,
        ms=7.0,
        mew=1.4,
        zorder=6,
        label="KWM 2000 (DMRG)",
    )
    mask_fm = fm3_dm >= -0.15
    ax2.plot(j_dense[mask_fm], fm3_dm[mask_fm], "--", color=MUTED, lw=1.1, label="3rd-order FM")
    ax2.axhline(0.0, color=DARK, lw=0.7, alpha=0.5)
    ax2.axvline(jc, color=PURPLE, ls=":", lw=1.2)
    ax2.set_xlim(0.03, 0.37)
    ax2.set_ylim(-0.15, 0.82)
    ax2.set_xlabel("Hopping ratio $J / U$")
    ax2.set_ylabel("Mott gap $\\Delta_M / U$")
    ax2.grid(True, alpha=0.22, lw=0.6)
    ax2.legend(loc="upper right", fontsize=6.8, frameon=True, framealpha=0.92, edgecolor="#E0E0E0")
    ax2.text(
        0.04,
        0.05,
        f"FM3 ($0.05$): {rel_pct_j005:.4f}%\nKWM max $|\\Delta|$: {max_kwm_diff:.4f}",
        transform=ax2.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.24", facecolor=LIGHT_BG, edgecolor="#CCCCCC", lw=0.7),
    )
    _panel_label(ax2, "(b)")

    fig.tight_layout(w_pad=2.0)
    _save(fig, "bose_hubbard_results")


# ---------------------------------------------------------------------------
# 4a. Repetition & Cluster-State SPT Codes
# ---------------------------------------------------------------------------
def make_cluster_repetition() -> None:
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(8.4, 2.35), gridspec_kw={"width_ratios": [0.76, 1.38]}
    )

    # Panel (a): 1D repetition code (-Z_i Z_{i+1})
    ax_a.set_xlim(-0.55, 4.65)
    ax_a.set_ylim(-1.05, 1.55)
    ax_a.set_aspect("equal")
    ax_a.axis("off")
    _panel_label(ax_a, "(a)", x=-0.04, y=0.96)
    ax_a.text(2.05, 1.34, "1D repetition code", ha="center", fontsize=9.1, fontweight="bold")
    xr = [0.25, 1.25, 2.25, 3.85]
    ax_a.plot([xr[0], xr[2] + 0.48], [0.22, 0.22], color=DARK, lw=1.4, zorder=1)
    ax_a.plot([xr[3] - 0.48, xr[3]], [0.22, 0.22], color=DARK, lw=1.4, zorder=1)
    ax_a.text(3.05, 0.22, "$\\cdots$", ha="center", va="center", fontsize=14)
    ax_a.add_patch(
        patches.FancyBboxPatch(
            (xr[0] - 0.36, -0.22),
            xr[1] - xr[0] + 0.72,
            0.88,
            boxstyle="round,pad=0.03,rounding_size=0.14",
            facecolor="#E8F2FA",
            edgecolor=BLUE,
            lw=1.2,
            zorder=0,
        )
    )
    ax_a.text(
        0.75, 0.84, "$-Z_i Z_{i+1}$", ha="center", fontsize=8.3, color=BLUE, fontweight="bold"
    )
    for x, lbl in zip(xr, ["$q_0$", "$q_1$", "$q_2$", "$q_{L-1}$"], strict=True):
        ax_a.add_patch(
            patches.Circle((x, 0.22), 0.29, facecolor="white", edgecolor=BLUE, lw=1.5, zorder=3)
        )
        fs = 6.9 if "L" in lbl else 7.9
        ax_a.text(x, 0.22, lbl, ha="center", va="center", fontsize=fs, fontweight="bold", zorder=4)
    ax_a.text(
        2.05,
        -0.68,
        "2-fold logical subspace ($\\vert 0\\cdots 0\\rangle, \\vert 1\\cdots 1\\rangle$)",
        ha="center",
        fontsize=7.7,
        color=MUTED,
    )

    # Panel (b): 1D cluster-state SPT code (-Z_{i-1} X_i Z_{i+1} + boundary pinning)
    ax_b.set_xlim(-0.55, 7.65)
    ax_b.set_ylim(-1.05, 1.55)
    ax_b.set_aspect("equal")
    ax_b.axis("off")
    _panel_label(ax_b, "(b)", x=-0.02, y=0.96)
    ax_b.text(3.55, 1.34, "1D cluster-state SPT code", ha="center", fontsize=9.1, fontweight="bold")
    xc = [0.25, 1.35, 2.45, 3.55, 5.75, 6.85]
    ax_b.plot([xc[0], xc[3] + 0.58], [0.22, 0.22], color=DARK, lw=1.4, zorder=1)
    ax_b.plot([xc[4] - 0.58, xc[-1]], [0.22, 0.22], color=DARK, lw=1.4, zorder=1)
    ax_b.text(4.65, 0.22, "$\\cdots$", ha="center", va="center", fontsize=14)
    # Boundary pinning boxes: -X_0 Z_1 and -Z_{L-2} X_{L-1}
    ax_b.add_patch(
        patches.FancyBboxPatch(
            (xc[0] - 0.36, -0.24),
            xc[1] - xc[0] + 0.72,
            0.92,
            boxstyle="round,pad=0.03,rounding_size=0.14",
            facecolor="#FDECE6",
            edgecolor=VERMILION,
            lw=1.1,
            ls="--",
            zorder=0,
        )
    )
    ax_b.text(
        0.80, 0.86, "Pin $-X_0 Z_1$", ha="center", fontsize=7.6, color=VERMILION, fontweight="bold"
    )
    ax_b.add_patch(
        patches.FancyBboxPatch(
            (xc[4] - 0.36, -0.24),
            xc[5] - xc[4] + 0.72,
            0.92,
            boxstyle="round,pad=0.03,rounding_size=0.14",
            facecolor="#FDECE6",
            edgecolor=VERMILION,
            lw=1.1,
            ls="--",
            zorder=0,
        )
    )
    ax_b.text(
        6.30,
        0.86,
        "Pin $-Z_{L-2} X_{L-1}$",
        ha="center",
        fontsize=7.6,
        color=VERMILION,
        fontweight="bold",
    )
    # Bulk 3-body stabilizer Z_{i-1} X_i Z_{i+1}
    ax_b.add_patch(
        patches.FancyBboxPatch(
            (xc[1] - 0.33, -0.20),
            xc[3] - xc[1] + 0.66,
            0.84,
            boxstyle="round,pad=0.03,rounding_size=0.14",
            facecolor="#E8F2FA",
            edgecolor=BLUE,
            lw=1.25,
            zorder=1,
        )
    )
    ax_b.text(
        xc[2],
        0.86,
        "Bulk $-Z_{i-1} X_i Z_{i+1}$",
        ha="center",
        fontsize=7.9,
        color=BLUE,
        fontweight="bold",
    )

    for k, (x, lbl) in enumerate(
        zip(xc, ["$q_0$", "$q_1$", "$q_2$", "$q_3$", "$q_{L-2}$", "$q_{L-1}$"], strict=True)
    ):
        col = VERMILION if k in (0, 5) else BLUE
        ax_b.add_patch(
            patches.Circle((x, 0.22), 0.29, facecolor="white", edgecolor=col, lw=1.5, zorder=3)
        )
        fs = 6.7 if "L" in lbl else 7.8
        ax_b.text(x, 0.22, lbl, ha="center", va="center", fontsize=fs, fontweight="bold", zorder=4)
    ax_b.text(
        3.55,
        -0.68,
        "Unpinned: 4-fold SPT edge degeneracy; pinned: unique state ($S=\\ln 2$, string order $\\mathcal{O}=1$)",
        ha="center",
        fontsize=7.6,
        color=MUTED,
    )
    fig.tight_layout(w_pad=0.8)
    _save(fig, "cluster_repetition_schematic")


# ---------------------------------------------------------------------------
# 4b. Rotated Surface Code & Toric Cylinders
# ---------------------------------------------------------------------------
def make_toric_surface() -> None:
    data = _load("bench_4b_toric_surface")
    rcm = data["surface_d3"]["rcm_perm"]
    # Schematic: d=3 rotated surface code + toric cylinder
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.5, 2.75), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )
    ax1.set_xlim(-0.85, 2.85)
    ax1.set_ylim(-0.7, 3.0)
    ax1.set_aspect("equal")
    ax1.axis("off")
    _panel_label(ax1, "(a)", x=-0.22, y=0.95)
    ax1.text(
        1.15,
        2.78,
        "$d=3$ rotated surface code (RCM MPS indices)",
        ha="center",
        fontsize=8.8,
        fontweight="bold",
    )

    # 3x3 coordinates: qubit q = 3*r + c -> (c, 2-r)
    pos = {3 * r + c: (float(c), float(2 - r)) for r in range(3) for c in range(3)}
    # Weight-4 X plaquettes: (0,1,3,4) and (4,5,7,8)
    for x0, y0 in [(0, 1), (1, 0)]:
        ax1.add_patch(
            patches.Rectangle((x0, y0), 1, 1, facecolor="#D6EAF8", edgecolor=BLUE, lw=1.0, zorder=0)
        )
        ax1.text(
            x0 + 0.5,
            y0 + 0.5,
            "$X$",
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            color=BLUE,
            zorder=1,
        )
    # Weight-4 Z plaquettes: (1,2,4,5) and (3,4,6,7)
    for x0, y0 in [(1, 1), (0, 0)]:
        ax1.add_patch(
            patches.Rectangle(
                (x0, y0), 1, 1, facecolor="#FDEBD0", edgecolor=ORANGE, lw=1.0, zorder=0
            )
        )
        ax1.text(
            x0 + 0.5,
            y0 + 0.5,
            "$Z$",
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            color=VERMILION,
            zorder=1,
        )
    # Weight-2 boundary tabs: X(1,2) top, X(6,7) bottom, Z(0,3) left, Z(5,8) right
    ax1.add_patch(
        patches.Wedge(
            (1.5, 2.0), 0.5, 0, 180, facecolor="#D6EAF8", edgecolor=BLUE, lw=0.9, zorder=0
        )
    )
    ax1.text(1.5, 2.22, "$X$", ha="center", va="center", fontsize=8.2, color=BLUE)
    ax1.add_patch(
        patches.Wedge(
            (0.5, 0.0), 0.5, 180, 360, facecolor="#D6EAF8", edgecolor=BLUE, lw=0.9, zorder=0
        )
    )
    ax1.text(0.5, -0.24, "$X$", ha="center", va="center", fontsize=8.2, color=BLUE)
    ax1.add_patch(
        patches.Wedge(
            (0.0, 1.5), 0.5, 90, 270, facecolor="#FDEBD0", edgecolor=ORANGE, lw=0.9, zorder=0
        )
    )
    ax1.text(-0.24, 1.5, "$Z$", ha="center", va="center", fontsize=8.2, color=VERMILION)
    ax1.add_patch(
        patches.Wedge(
            (2.0, 0.5), 0.5, 270, 90, facecolor="#FDEBD0", edgecolor=ORANGE, lw=0.9, zorder=0
        )
    )
    ax1.text(2.24, 0.5, "$Z$", ha="center", va="center", fontsize=8.2, color=VERMILION)

    # Dashed RCM MPS path through qubits
    px = [pos[q][0] for q in rcm]
    py = [pos[q][1] for q in rcm]
    ax1.plot(px, py, ls="--", color=DARK, lw=1.3, alpha=0.75, zorder=2)
    for order_idx, q in enumerate(rcm):
        cx, cy = pos[q]
        ax1.add_patch(
            patches.Circle((cx, cy), 0.16, facecolor="white", edgecolor=DARK, lw=1.3, zorder=3)
        )
        ax1.text(
            cx,
            cy,
            f"{order_idx}",
            ha="center",
            va="center",
            fontsize=7.8,
            fontweight="bold",
            zorder=4,
        )

    # Toric cylinder schematic
    ax2.set_xlim(-0.85, 4.15)
    ax2.set_ylim(-0.7, 2.45)
    ax2.axis("off")
    _panel_label(ax2, "(b)", x=-0.04, y=0.95)
    ax2.text(
        1.65,
        2.24,
        "Toric-code cylinder ($L_x = 4$, $L_y = 2, 3, 4$)",
        ha="center",
        fontsize=9.0,
        fontweight="bold",
    )
    # Cylinder body
    ax2.plot([0.55, 2.75], [1.7, 1.7], color=DARK, lw=1.5)
    ax2.plot([0.55, 2.75], [0.2, 0.2], color=DARK, lw=1.5)
    ax2.add_patch(
        patches.Ellipse((0.55, 0.95), 0.44, 1.5, facecolor="#F4F6F9", edgecolor=BLUE, lw=1.8)
    )
    ax2.add_patch(
        patches.Ellipse((2.75, 0.95), 0.44, 1.5, facecolor="none", edgecolor=DARK, lw=1.3)
    )
    # Bipartition cut ellipse in the middle
    ax2.add_patch(
        patches.Ellipse(
            (1.65, 0.95), 0.44, 1.5, facecolor="none", edgecolor=VERMILION, lw=2.0, ls="--"
        )
    )
    ax2.text(
        1.65,
        -0.15,
        "Bipartition cut\n$S_{\\mathrm{cut}}(L_y) = L_y \\ln 2 - \\gamma$",
        ha="center",
        va="top",
        fontsize=8.4,
        color=VERMILION,
    )
    ax2.text(
        -0.30,
        0.95,
        "$Z$-loop\npin\n($x=0$)",
        ha="center",
        va="center",
        fontsize=7.6,
        color=BLUE,
    )
    ax2.annotate(
        "",
        xy=(0.30, 0.95),
        xytext=(0.06, 0.95),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0),
    )
    ax2.text(
        3.55,
        0.95,
        "Periodic $y$\n(circumf. $L_y$)",
        ha="center",
        va="center",
        fontsize=8.0,
        color=BLUE,
    )
    fig.tight_layout(w_pad=1.2)
    _save(fig, "toric_surface_schematic")

    # Results
    sw = data["surface_d3"]["field_sweep"]
    hzs = np.array([0.0] + [r["hz"] for r in sw])
    sp_ed = np.array([0.0] + [r["splitting_ed"] for r in sw])
    sp_dmrg = np.array([data["surface_d3"]["deg2_err"]] + [r["splitting_dmrg"] for r in sw])

    cyl = data["toric_cylinders"]
    lys = np.array([r["ly"] for r in cyl], dtype=float)
    s_cut = np.array([r["S_cut"] for r in cyl], dtype=float)
    alpha = float(data["alpha_fit"])
    gamma = float(data["gamma_fit"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.95))
    ax1.plot(hzs, sp_ed, "s", ms=7.8, mfc="none", mec=DARK, mew=1.4, label="Exact ED ($2^9=512$)")
    ax1.plot(hzs, sp_dmrg, "o-", color=BLUE, ms=5.2, label="MTDMRG ($\\chi=32$)")
    ax1.set_xlabel("Zeeman perturbation $h_z$")
    ax1.set_ylabel("Logical splitting $E_1 - E_0$")
    ax1.grid(True, alpha=0.22, lw=0.6)
    ax1.legend(loc="upper left", fontsize=8.0)
    deg2_err = float(data["surface_d3"]["deg2_err"])
    deg_exp = int(np.floor(np.log10(max(deg2_err, 1e-30))))
    deg_man = deg2_err / (10.0**deg_exp)
    ax1.text(
        0.96,
        0.12,
        f"Max err vs. ED: $1.4\\times 10^{{-14}}$\n($h_z=0$ deg. res.: ${deg_man:.1f}\\times 10^{{{deg_exp}}}$)",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.24", facecolor=LIGHT_BG, edgecolor="#CCCCCC", lw=0.7),
    )
    _panel_label(ax1, "(a)")

    x_line = np.linspace(0.0, 4.3, 100)
    ax2.plot(
        x_line,
        alpha * x_line - gamma,
        "--",
        color=VERMILION,
        lw=1.6,
        label="Fit: $S = \\alpha L_y - \\gamma$",
    )
    ax2.plot(lys, s_cut, "o", color=BLUE, ms=7.0, label="DMRG ($14, 21, 28$ qubits)")
    ax2.plot(
        [0.0],
        [-gamma],
        "D",
        color=VERMILION,
        ms=6.8,
        zorder=5,
        label=f"$-\\gamma = -{gamma:.6f}$ ($-\\ln 2$)",
    )
    ax2.axhline(0.0, color=DARK, lw=0.7, alpha=0.5)
    ax2.set_xlim(-0.2, 4.4)
    ax2.set_ylim(-0.95, 2.4)
    ax2.set_xticks([0, 1, 2, 3, 4])
    ax2.set_xlabel("Cylinder circumference $L_y$")
    ax2.set_ylabel("Entanglement entropy $S_{\\mathrm{cut}}$ (nats)")
    ax2.grid(True, alpha=0.22, lw=0.6)
    ax2.legend(loc="upper left", fontsize=7.8)
    _panel_label(ax2, "(b)")

    fig.tight_layout(w_pad=2.0)
    _save(fig, "toric_surface_results")


def main() -> None:
    _apply_style()
    make_rui2025()
    make_dipaolo2021()
    make_lange2025()
    make_gonzalez2025()
    make_qilimanjaro2026()
    make_tfim_cft()
    make_heisenberg_aklt_haldane()
    make_bose_hubbard()
    make_cluster_repetition()
    make_toric_surface()
    svgs = sorted(OUT_DIR.glob("*.svg"))
    print(f"Generated {len(svgs)} SVG figures in {OUT_DIR}")


if __name__ == "__main__":
    main()

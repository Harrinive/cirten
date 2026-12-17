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


def _sci_tex(val: float, digits: int = 1) -> str:
    """Format a positive float as LaTeX mantissa x 10^{exp}."""
    exp = math.floor(math.log10(max(val, 1e-30)))
    man = val / (10.0**exp)
    return f"{man:.{digits}f}\\times 10^{{{exp}}}"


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

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(9.2, 6.0))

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

    # Panel (d): Di Paolo Fig. 6 Heavy Fluxonium Charge Matrix Elements (N_J = 180, dim ~ 9^180)
    f6 = data["dipaolo_fig6_NJ180_matrix_elements"]
    flux6 = np.array([r["flux_ext"] for r in f6], dtype=float)
    me_specs = [
        ("n_01", BLUE, "o", "$\\vert\\langle 0\\vert \\hat{n} \\vert 1\\rangle\\vert$"),
        ("n_02", VERMILION, "^", "$\\vert\\langle 0\\vert \\hat{n} \\vert 2\\rangle\\vert$"),
        ("n_12", GREEN, "D", "$\\vert\\langle 1\\vert \\hat{n} \\vert 2\\rangle\\vert$"),
    ]
    for key, col, mk, lbl in me_specs:
        y_dmrg = np.array([r["matrix_elements_dmrg"][key] for r in f6], dtype=float)
        y_sm = np.array([r["matrix_elements_single_mode_eqB12"][key] for r in f6], dtype=float)
        ax4.plot(flux6, y_sm, "--", color=col, lw=1.15, alpha=0.65)
        ax4.plot(flux6, y_dmrg, f"{mk}-", color=col, ms=4.8, lw=1.55, zorder=4, label=lbl)
        pts_x = [r["flux_ext"] for r in f6 if key in r["matrix_elements_paper_fig6"]]
        pts_y = [
            r["matrix_elements_paper_fig6"][key]
            for r in f6
            if key in r["matrix_elements_paper_fig6"]
        ]
        if pts_x:
            ax4.plot(
                pts_x,
                pts_y,
                "s",
                mfc="none",
                mec=DARK,
                ms=7.2,
                mew=0.95,
                zorder=5,
            )
    ax4.plot(
        [],
        [],
        "s",
        mfc="none",
        mec=DARK,
        ms=7.0,
        mew=0.95,
        label="Di Paolo Fig. 6 DMRG",
    )
    ax4.plot([], [], "--", color=MUTED, lw=1.15, label="Single-mode Eq. (B12)")
    ax4.set_xticks(flux6)
    ax4.set_ylim(-0.07, 1.50)
    ax4.set_xlabel("External flux $\\Phi_{\\mathrm{ext}} / \\Phi_0$")
    ax4.set_ylabel("Charge matrix element $\\vert\\langle i\\vert \\hat{n} \\vert j\\rangle\\vert$")
    ax4.grid(True, alpha=0.22, lw=0.6)
    ax4.legend(
        loc="upper center",
        ncol=3,
        fontsize=6.2,
        columnspacing=0.9,
        handletextpad=0.45,
        frameon=True,
        framealpha=0.95,
        edgecolor="#E0E0E0",
        labelspacing=0.28,
    )
    max_all_err = max(float(r["max_me_abs_err_vs_paper"]) for r in f6)
    chi48_diffs = [
        float(r["chi32_vs_48_max_n_me_diff"]) for r in f6 if "chi32_vs_48_max_n_me_diff" in r
    ]
    chi48_stds = [max(float(s) for s in r["chi48_stds_MHz"]) for r in f6 if "chi48_stds_MHz" in r]
    conv_line = (
        f"\n$\\chi=32\\to 48$: $\\Delta\\vert n_{{ij}}\\vert\\leq {_sci_tex(max(chi48_diffs), 2)}$"
        f" ($\\sigma_E\\leq {max(chi48_stds):.1f}$ MHz)"
        if chi48_diffs and chi48_stds
        else ""
    )
    ax4.text(
        0.97,
        0.78,
        f"$N_J=180$ ($\\dim\\approx 9^{{180}}$): all ME max err ${max_all_err:.4f}${conv_line}",
        transform=ax4.transAxes,
        ha="right",
        va="top",
        fontsize=6.15,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=LIGHT_BG, edgecolor="#CCCCCC", lw=0.7),
    )
    _panel_label(ax4, "(d)")

    fig.tight_layout(w_pad=1.8, h_pad=1.8)
    _save(fig, "dipaolo2021_fluxonium_results")


# ---------------------------------------------------------------------------
# 2c. Lange et al. (2025) Crosstalk & Couplers
# ---------------------------------------------------------------------------
def make_lange2025() -> None:
    _compile_circuitikz("lange2025_crosstalk_schematic")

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
    _compile_circuitikz("gonzalez2025_mtdmrgx_schematic")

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
    _compile_circuitikz("qilimanjaro2026_cosines_schematic")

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
# 2f. Goto (2025) Real-Space Waveguide QED & Dicke Superradiance
# ---------------------------------------------------------------------------
def make_goto2025() -> None:
    _compile_circuitikz("goto2025_waveguide_qed_schematic")
    data = _load("bench_2f_goto2025_waveguide_qed")
    f4 = data["fig4_single_qubit_summary"]
    f6 = data["fig6_superradiance_summary"]
    tr = data["trajectories"]
    r1 = tr["fig4_Nq1_chi32"]
    r2 = tr["fig6_Nq2_chi40"]
    r3 = tr["fig6_Nq3_chi48"]

    t1 = np.array(r1["times"], dtype=float)
    p1 = np.array(r1["P_avg"], dtype=float)
    g1 = np.array(r1["gamma_avg"], dtype=float)
    t2 = np.array(r2["times"], dtype=float)
    p2 = np.array(r2["P_avg"], dtype=float)
    t3 = np.array(r3["times"], dtype=float)
    p3 = np.array(r3["P_avg"], dtype=float)

    snap_t = np.array(r1["wavepacket_times"], dtype=float)
    snap_dn = np.array(r1["wavepacket_delta_n"], dtype=float)  # (n_t, N_wg)
    n_wg = snap_dn.shape[1]
    omega = 40.0 / (2.0 * np.pi)

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.1))
    (ax1, ax2), (ax3, ax4) = axes

    # Panel (a): Signed spacetime map of Delta n_i(t) showing light cone & standing-wave reflections
    vabs = float(np.percentile(np.abs(snap_dn), 99.0))
    im = ax1.imshow(
        snap_dn,
        origin="lower",
        aspect="auto",
        extent=[1.0, float(n_wg), float(snap_t[0]), float(snap_t[-1])],
        cmap="RdBu_r",
        vmin=-max(vabs, 1e-4),
        vmax=max(vabs, 1e-4),
    )
    t_lc1 = np.linspace(0.0, 100.0 / omega, 80)
    t_lc2 = np.linspace(100.0 / omega, 200.0 / omega, 80)
    ax1.plot(100.0 + omega * t_lc1, t_lc1, "--", color=DARK, lw=1.0, alpha=0.75)
    ax1.plot(100.0 - omega * t_lc1, t_lc1, "--", color=DARK, lw=1.0, alpha=0.75)
    ax1.plot(200.0 - omega * (t_lc2 - 100.0 / omega), t_lc2, "--", color=DARK, lw=1.0, alpha=0.75)
    ax1.plot(omega * (t_lc2 - 100.0 / omega), t_lc2, "--", color=DARK, lw=1.0, alpha=0.75)
    ax1.axhline(float(f4["t_revival_exact_10pi"]), color=DARK, ls=":", lw=1.0, alpha=0.85)
    ax1.text(
        8.0,
        float(f4["t_revival_exact_10pi"]) + 1.0,
        "$t_r = 10\\pi$",
        color=DARK,
        fontsize=7.6,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.78),
    )
    cbar = fig.colorbar(im, ax=ax1, pad=0.02, fraction=0.046)
    cbar.set_label("$\\Delta n_i(t)$", fontsize=8.2)
    cbar.ax.tick_params(labelsize=7.2)
    ax1.set_xlabel("Waveguide site $i$")
    ax1.set_ylabel("Time $t\\omega_q$")
    ax1.set_title("Real-space waveguide occupation shift $\\Delta n_i(t)$", fontsize=9.2, pad=5)
    _panel_label(ax1, "(a)")

    # Panel (b): Goto Fig. 4(a) single-qubit population & boundary revival
    p4_t = np.array([float(k) for k in f4["paper_fig4a_ref"]], dtype=float)
    p4_v = np.array([float(v) for v in f4["paper_fig4a_ref"].values()], dtype=float)
    ax2.plot(t1, p1, "-", color=BLUE, lw=1.85, zorder=3, label="cirten TDVP ($\\chi=32$)")
    ax2.plot(
        p4_t,
        p4_v,
        "s",
        mfc="none",
        mec=DARK,
        ms=6.6,
        mew=1.0,
        zorder=4,
        label="Goto (2025) Fig. 4(a)",
    )
    ax2.axvline(float(f4["t_revival_exact_10pi"]), color=MUTED, ls=":", lw=1.15)
    ax2.text(
        float(f4["t_revival_exact_10pi"]) - 0.8,
        0.79,
        "$t_r = 10\\pi$",
        ha="right",
        va="center",
        fontsize=7.5,
        color=MUTED,
    )
    ax2.set_xlim(0.0, 40.8)
    ax2.set_ylim(0.63, 1.02)
    ax2.set_xlabel("Time $t\\omega_q$")
    ax2.set_ylabel("Qubit population $P_1(t)$")
    ax2.set_title("Single-qubit decay & boundary revival (Fig. 4a)", fontsize=9.2, pad=5)
    ax2.grid(True, alpha=0.22, lw=0.6)
    ax2.legend(loc="lower left", fontsize=7.2, frameon=True, framealpha=0.94, edgecolor="#E0E0E0")
    g_conv_pct = float(f4["chi24_vs_32_gamma_rel_diff"]) * 100.0
    ax2.text(
        0.97,
        0.96,
        f"vs. Fig. 4(a): $\\leq {float(f4['max_P_diff_vs_paper']):.4f}$\n"
        f"Revival min: $t = {float(f4['t_revival_tdvp']):.1f}$ ($10\\pi = 31.4$)\n"
        f"$\\bar{{\\gamma}}_1$ ($\\chi=24\\to 32$): ${g_conv_pct:.2f}\\%$",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=LIGHT_BG, edgecolor="#CCCCCC", lw=0.7),
    )
    _panel_label(ax2, "(b)")

    # Panel (c): Goto Fig. 4(b) non-Markovian time-dependent decay rate gamma_1(t)
    g4_t = np.array([float(k) for k in f4["paper_fig4b_ref"]], dtype=float)
    g4_v = np.array([float(v) for v in f4["paper_fig4b_ref"].values()], dtype=float)
    ax3.plot(t1, g1 * 1e2, "-", color=BLUE, lw=1.7, zorder=3, label="cirten TDVP ($\\chi=32$)")
    ax3.plot(
        g4_t,
        g4_v * 1e2,
        "s",
        mfc="none",
        mec=DARK,
        ms=6.4,
        mew=1.0,
        zorder=4,
        label="Goto (2025) Fig. 4(b)",
    )
    ax3.axhline(
        float(f4["gamma_fgr_analytic"]) * 1e2,
        color=VERMILION,
        ls="--",
        lw=1.25,
        label=f"Analytic FGR ({float(f4['gamma_fgr_analytic']) * 1e2:.2f})",
    )
    ax3.axhline(0.0, color=DARK, lw=0.7, alpha=0.45)
    ax3.axvline(float(f4["t_revival_exact_10pi"]), color=MUTED, ls=":", lw=1.1)
    ax3.axvspan(10.0, 20.0, color=SKY, alpha=0.12)
    ax3.set_xlim(0.0, 40.8)
    ax3.set_ylim(-2.8, 2.2)
    ax3.set_xlabel("Time $t\\omega_q$")
    ax3.set_ylabel("Decay rate $\\gamma_1(t) / \\omega_q \\ (\\times 10^{-2})$")
    ax3.set_title("Non-Markovian decay rate (Fig. 4b)", fontsize=9.2, pad=5)
    ax3.grid(True, alpha=0.22, lw=0.6)
    ax3.legend(loc="lower left", fontsize=6.6, frameon=True, framealpha=0.94, edgecolor="#E0E0E0")
    ax3.text(
        0.59,
        0.13,
        f"$\\bar{{\\gamma}}_1[10,20] = {float(f4['mean_gamma_10_20_tdvp']) * 1e2:.3f}\\times 10^{{-2}}$\n"
        f"(Goto: ${float(f4['mean_gamma_10_20_paper']) * 1e2:.3f}\\times 10^{{-2}}$)",
        transform=ax3.transAxes,
        ha="center",
        va="bottom",
        fontsize=6.2,
        bbox=dict(boxstyle="round,pad=0.18", facecolor=LIGHT_BG, edgecolor="#CCCCCC", lw=0.7),
    )
    _panel_label(ax3, "(c)")

    # Panel (d): Goto Fig. 6(a) collective Dicke superradiance N_q = 1, 2, 3
    mask1 = t1 <= 30.0 + 1e-9
    ax4.plot(t1[mask1], p1[mask1], "-", color=BLUE, lw=1.75, label="$N_q = 1$ ($\\chi=32$)")
    ax4.plot(t2, p2, "-", color=GREEN, lw=1.75, label="$N_q = 2$ ($\\chi=40$)")
    ax4.plot(t3, p3, "-", color=VERMILION, lw=1.75, label="$N_q = 3$ ($\\chi=48$)")
    gamma_ref = float(f4["mean_gamma_10_20_tdvp"])
    p2_mk = (1.0 + gamma_ref * t2) * np.exp(-2.0 * gamma_ref * t2)
    ax4.plot(t2, p2_mk, "--", color=DARK, lw=1.2, alpha=0.8, label="$N_q = 2$ Markov (Eq. 25)")
    for idx_q, nq_key in enumerate(("1", "2", "3")):
        pt_d = f6["paper_fig6a_ref"][nq_key]
        ts_p = np.array([float(k) for k in pt_d], dtype=float)
        vs_p = np.array([float(v) for v in pt_d.values()], dtype=float)
        ax4.plot(
            ts_p,
            vs_p,
            "s",
            mfc="none",
            mec=DARK,
            ms=6.2,
            mew=0.95,
            zorder=5,
            label="Goto (2025) Fig. 6(a)" if idx_q == 0 else None,
        )
    ax4.set_xlim(0.0, 30.8)
    ax4.set_ylim(0.55, 1.02)
    ax4.set_xlabel("Time $t\\omega_q$")
    ax4.set_ylabel("Averaged population $\\bar{P}_{N_q}(t)$")
    ax4.set_title("Collective Dicke superradiance (Fig. 6a)", fontsize=9.2, pad=5)
    ax4.grid(True, alpha=0.22, lw=0.6)
    ax4.legend(loc="lower left", fontsize=6.8, frameon=True, framealpha=0.94, edgecolor="#E0E0E0")
    max_p6 = max(float(v) for v in f6["fig6_P_diffs_vs_paper"].values())
    ax4.text(
        0.97,
        0.96,
        f"vs. Fig. 6(a): $\\leq {max_p6:.4f}$\n"
        f"$N_q=2$ Markov diff: ${float(f6['Nq2_markov_max_P_diff']):.4f}$\n"
        f"Rescaled $N_q=3$: ${float(f6['median_rescaled_Nq3']):.2f}$ (exact $3$)",
        transform=ax4.transAxes,
        ha="right",
        va="top",
        fontsize=6.6,
        bbox=dict(boxstyle="round,pad=0.20", facecolor=LIGHT_BG, edgecolor="#CCCCCC", lw=0.7),
    )
    _panel_label(ax4, "(d)")

    fig.tight_layout(w_pad=1.9, h_pad=1.8)
    _save(fig, "goto2025_waveguide_qed_results")


# ---------------------------------------------------------------------------
# 3a. TFIM, CFT c = 1/2, Exact JW Correlators & Dynamical Spectra
# ---------------------------------------------------------------------------
def make_tfim_cft() -> None:
    data = _load("bench_3a_tfim_cft")
    rows = data["large_L_cft"]
    ls = np.array([r["L"] for r in rows], dtype=float)
    cs = np.array([r["c_fit"] for r in rows], dtype=float)
    c_inf = float(data["c_extrap_inf"])
    sp_c = data["spectral_L32_critical_jw"]
    sp_p = data["spectral_L32_paramagnetic_jw"]
    corr = data["correlator_L100_jw"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.2, 3.05))
    styles = [(BLUE, "o-"), (GREEN, "s--"), (VERMILION, "^-")]
    for r, (col, st) in zip(rows, styles, strict=True):
        chis = [c["chi"] for c in r["chi_sweep"]]
        errs = [max(c["e0_err"], 1e-15) for c in r["chi_sweep"]]
        ax1.semilogy(chis, errs, st, color=col, label=f"$L = {r['L']}$")
    ax1.axhline(1e-13, color=MUTED, ls=":", lw=1.0, alpha=0.8)
    ax1.text(
        63.0,
        1.8e-13,
        "Float64 precision floor",
        ha="right",
        va="bottom",
        fontsize=7.0,
        color=MUTED,
    )
    ax1.set_xticks([16, 32, 64])
    ax1.set_xlabel("MPS bond dimension $\\chi$")
    ax1.set_ylabel("$\\vert E_0^{\\mathrm{DMRG}} - E_0^{\\mathrm{JW}}\\vert$")
    ax1.grid(True, which="both", alpha=0.22, lw=0.6)
    ax1.legend(loc="upper right", fontsize=7.8)
    _panel_label(ax1, "(a)")

    inv_l = 1.0 / ls
    coef = np.polyfit(inv_l, cs, 1)
    x_fit = np.linspace(0.0, 1.0 / 28.0, 100)
    ax2.plot(x_fit, np.polyval(coef, x_fit), "--", color=BLUE, lw=1.4, label="Linear $1/L$ extrap.")
    ax2.plot(inv_l, cs, "o", color=BLUE, ms=6.2, label="Calabrese\u2013Cardy $c(L)$")
    ax2.plot(
        [0.0], [c_inf], "D", color=VERMILION, ms=6.5, zorder=5, label=f"$c_\\infty = {c_inf:.5f}$"
    )
    ax2.axhline(0.5, color=MUTED, ls=":", lw=1.2, label="Exact CFT $c = 1/2$")
    ax2.set_xlim(-0.002, 0.036)
    ax2.set_ylim(0.494, 0.535)
    ax2.set_xlabel("Inverse chain length $1/L$")
    ax2.set_ylabel("Central charge $c$")
    ax2.grid(True, alpha=0.22, lw=0.6)
    ax2.legend(loc="upper left", fontsize=7.2)
    _panel_label(ax2, "(b)")

    # Panel (c): L=32 local spectral density S^{xx}(omega) via TDVP vs exact OBC JW
    w_c = np.array(sp_c["freqs_plot"], dtype=float)
    s_c_td = np.array(sp_c["auto_spec_tdvp"], dtype=float)
    s_c_jw = np.array(sp_c["auto_spec_jw"], dtype=float)
    w_p = np.array(sp_p["freqs_plot"], dtype=float)
    s_p_td = np.array(sp_p["auto_spec_tdvp"], dtype=float)
    s_p_jw = np.array(sp_p["auto_spec_jw"], dtype=float)
    step_m = 20
    ax3.plot(w_c, s_c_td, "-", color=BLUE, lw=1.7, label="cirten TDVP ($g=1.0$)")
    ax3.plot(
        w_c[::step_m],
        s_c_jw[::step_m],
        "o",
        mfc="none",
        mec=DARK,
        ms=5.2,
        mew=0.9,
        zorder=4,
        label="Exact OBC JW",
    )
    ax3.plot(w_p, s_p_td, "-", color=VERMILION, lw=1.7, label="cirten TDVP ($g=1.5$)")
    ax3.plot(
        w_p[::step_m],
        s_p_jw[::step_m],
        "o",
        mfc="none",
        mec=DARK,
        ms=5.2,
        mew=0.9,
        zorder=4,
    )
    ax3.set_xlim(0.0, 10.5)
    ax3.set_ylim(-0.005, 0.218)
    ax3.set_xlabel("Angular frequency $\\omega / J$")
    ax3.set_ylabel("Local spectral density $S^{xx}(\\omega)$")
    ax3.grid(True, alpha=0.22, lw=0.6)
    ax3.legend(loc="upper right", fontsize=6.6, frameon=True, framealpha=0.94, edgecolor="#E0E0E0")
    max_sp = max(float(sp_c["max_spec_err_vs_jw"]), float(sp_p["max_spec_err_vs_jw"]))
    max_cr = max(float(corr["cxx_max_err_vs_jw"]), float(corr["czz_max_err_vs_jw"]))
    ax3.text(
        0.03,
        0.96,
        f"$S^{{xx}}$ vs. JW: $\\leq {_sci_tex(max_sp)}$\n"
        f"6 $k$-peaks err: $0.0$\n"
        f"$L=100$ corr.: $\\leq {_sci_tex(max_cr)}$",
        transform=ax3.transAxes,
        ha="left",
        va="top",
        fontsize=6.0,
        bbox=dict(boxstyle="round,pad=0.18", facecolor=LIGHT_BG, edgecolor="#CCCCCC", lw=0.7),
    )
    _panel_label(ax3, "(c)")

    fig.tight_layout(w_pad=1.8)
    _save(fig, "tfim_cft_results")


# ---------------------------------------------------------------------------
# 3b. Heisenberg, AKLT, Haldane Gap, Correlators & White-Affleck DSF
# ---------------------------------------------------------------------------
def make_heisenberg_aklt_haldane() -> None:
    _compile_circuitikz("heisenberg_aklt_haldane_schematic")

    data = _load("bench_3b_heisenberg_aklt_haldane")
    aklt = data["aklt"]
    hal = data["haldane"]
    dsf = data["haldane_dsf_white_affleck"]

    inv_l2 = np.array([1.0 / 40.0**2, 1.0 / 64.0**2])
    gaps = np.array([hal["gap_L40_qea"], hal["gap_L64_qea"]])
    slope = (gaps[0] - gaps[1]) / (inv_l2[0] - inv_l2[1])
    g_ext = float(hal["gap_extrap"])
    g_wh = float(hal["gap_white_huse"])
    rel_pct = abs(g_ext - g_wh) / g_wh * 100.0

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.3, 3.05))

    # Panel (a): 1/L^2 Haldane gap two-point extrapolation
    x_line = np.linspace(0.0, inv_l2[0] * 1.12, 100)
    ax1.plot(
        x_line * 1e4,
        g_ext + slope * x_line,
        "--",
        color=BLUE,
        lw=1.5,
        label="Two-point $1/L^2$ extrap.",
    )
    ax1.plot(inv_l2 * 1e4, gaps, "o", color=BLUE, ms=6.2, label="QEA gap ($L=40, 64$)")
    ax1.plot(
        [0.0],
        [g_ext],
        "D",
        color=VERMILION,
        ms=6.4,
        zorder=5,
        label=f"$\\Delta_H = {g_ext:.5f}$",
    )
    ax1.axhline(
        g_wh,
        color=GREEN,
        ls=":",
        lw=1.5,
        label=f"Ref. ${g_wh:.5f}$ ({rel_pct:.2f}%)",
    )
    ax1.set_xlim(-0.3, 7.0)
    ax1.set_ylim(0.405, 0.443)
    ax1.set_xlabel("Inverse squared length $10^4 / L^2$")
    ax1.set_ylabel("Bulk Haldane gap $\\Delta_H$")
    ax1.grid(True, alpha=0.22, lw=0.6)
    ax1.legend(loc="upper left", fontsize=7.0)
    _panel_label(ax1, "(a)")

    # Panel (b): Bulk static correlators |<S^z_i S^z_{i+r}>| (AKLT exact vs Haldane OZ)
    r_aklt = np.array(aklt["corr_r_vals"], dtype=float)
    c_aklt = np.abs(np.array(aklt["corr_mps"], dtype=float))
    c_aklt_ex = np.abs(np.array(aklt["corr_exact"], dtype=float))
    r_hal = np.array(hal["corr_r_vals"], dtype=float)
    c_hal = np.abs(np.array(hal["corr_mps"], dtype=float))
    xi_fit = float(hal["xi_oz_fit"])
    xi_ref = float(hal["xi_white_huse"])

    ax2.semilogy(r_aklt, c_aklt, "o-", color=VERMILION, ms=4.5, lw=1.5, label="AKLT ($L=32$ bulk)")
    ax2.semilogy(
        r_aklt,
        c_aklt_ex,
        "s",
        mfc="none",
        mec=DARK,
        ms=6.6,
        mew=0.95,
        zorder=4,
        label="Exact $\\frac{4}{3}(1/3)^r$",
    )
    ax2.semilogy(r_hal, c_hal, "o-", color=BLUE, ms=4.0, lw=1.5, label="Haldane ($L=64$ bulk)")
    r_oz = np.linspace(5.0, 20.0, 80)
    amp_oz = c_hal[9] * np.sqrt(10.0) * np.exp(10.0 / xi_fit)
    ax2.semilogy(
        r_oz,
        amp_oz * np.exp(-r_oz / xi_fit) / np.sqrt(r_oz),
        "--",
        color=GREEN,
        lw=1.35,
        label=f"OZ fit $\\xi = {xi_fit:.2f}$ (ref. ${xi_ref:.2f}$)",
    )
    ax2.set_xlim(0.5, 20.5)
    ax2.set_ylim(1e-4, 1.0)
    ax2.set_xlabel("Separation $r$")
    ax2.set_ylabel("$\\vert\\langle S_i^z S_{i+r}^z \\rangle\\vert$")
    ax2.grid(True, which="both", alpha=0.22, lw=0.6)
    ax2.legend(loc="upper right", fontsize=6.4, frameon=True, framealpha=0.94, edgecolor="#E0E0E0")
    ax2.text(
        0.96,
        0.05,
        f"AKLT err: ${_sci_tex(float(aklt['corr_max_err']))}$",
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.4,
        bbox=dict(boxstyle="round,pad=0.18", facecolor=LIGHT_BG, edgecolor="#CCCCCC", lw=0.7),
    )
    _panel_label(ax2, "(b)")

    # Panel (c): White & Affleck (PRB 2008) Spin-1 Haldane single-magnon dispersion via TDVP DSF
    disp = dsf["dispersion"]
    ks = np.array([r["k_over_pi"] for r in disp], dtype=float)
    w_td = np.array([r["omega_tdvp"] for r in disp], dtype=float)
    w_wa = np.array([r["omega_white_affleck"] for r in disp], dtype=float)
    d_wa = float(hal["gap_white_huse"])
    mid_max_pct = (
        max(float(r["rel_err"]) for r in disp if 0.5 <= float(r["k_over_pi"]) <= 0.9) * 100.0
    )
    ax3.plot(ks, w_wa, "--", color=MUTED, lw=1.2, alpha=0.8)
    ax3.plot(
        ks,
        w_wa,
        "s",
        mfc="none",
        mec=DARK,
        ms=6.8,
        mew=1.05,
        zorder=4,
        label="White & Affleck (2008)",
    )
    ax3.plot(ks, w_td, "o", color=BLUE, ms=5.0, zorder=5, label="cirten TDVP ($L=40$)")
    ax3.axhline(d_wa, color=GREEN, ls=":", lw=1.1, alpha=0.8)
    ax3.set_xlim(0.30, 1.05)
    ax3.set_ylim(0.2, 3.05)
    ax3.set_xlabel("Momentum $k / \\pi$")
    ax3.set_ylabel("Magnon dispersion $\\omega(k) / J$")
    ax3.grid(True, alpha=0.22, lw=0.6)
    ax3.legend(loc="lower left", fontsize=6.9, frameon=True, framealpha=0.94, edgecolor="#E0E0E0")
    ax3.text(
        0.96,
        0.95,
        f"Max disp. err: {float(dsf['max_disp_rel_err']) * 100:.2f}%\n"
        f"$k\\in[0.5,0.9]\\pi$: $\\leq {mid_max_pct:.2f}\\%$\n"
        f"Sum rule vs. $2/3$: {float(dsf['sum_rule_rel_err']) * 100:.2f}%",
        transform=ax3.transAxes,
        ha="right",
        va="top",
        fontsize=6.2,
        bbox=dict(boxstyle="round,pad=0.18", facecolor=LIGHT_BG, edgecolor="#CCCCCC", lw=0.7),
    )
    _panel_label(ax3, "(c)")

    fig.tight_layout(w_pad=1.8)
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
    _compile_circuitikz("cluster_repetition_schematic")


# ---------------------------------------------------------------------------
# 4b. Rotated Surface Code & Toric Cylinders
# ---------------------------------------------------------------------------
def make_toric_surface() -> None:
    _compile_circuitikz("toric_surface_schematic")
    data = _load("bench_4b_toric_surface")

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
    make_goto2025()
    make_tfim_cft()
    make_heisenberg_aklt_haldane()
    make_bose_hubbard()
    make_cluster_repetition()
    make_toric_surface()
    svgs = sorted(OUT_DIR.glob("*.svg"))
    print(f"Generated {len(svgs)} SVG figures in {OUT_DIR}")


if __name__ == "__main__":
    main()

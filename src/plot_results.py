"""
Generate all publication figures for the CMAC manuscript from real logged data.

Reads src/results_all.json (and src/results_llm.json if present) and outputs
vector EPS files (paper/Fig1.eps..Fig6.eps / Fig7.eps) and 300-DPI PNG previews
(paper/graphs/Fig1.png..) conforming to Springer JAAMAS artwork guidelines:
no internal plot titles, sans-serif lettering, >= 9 pt labels, colorblind-safe
Okabe-Ito colors paired with distinct hatches/markers, proper error bars, and
explicit environment step axes.
"""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "ps.fonttype": 42,
    "pdf.fonttype": 42,
})

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_GREEN = "#009E73"
C_VERMILION = "#D55E00"
C_ORANGE = "#E69F00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GREY = "#666666"


def clipped_yerr(means, stds, lo: float = 0.0, hi: float = 10.0):
    """Clip symmetric SD error bars to the valid cohesion domain [lo, hi]."""
    m = np.asarray(means, dtype=float)
    s = np.asarray(stds, dtype=float)
    return [np.minimum(s, np.maximum(0.0, m - lo)), np.minimum(s, np.maximum(0.0, hi - m))]


def save_fig(fig, paper_dir: str, graphs_dir: str, name: str) -> None:
    """Save figure as vector EPS in paper/ and 300-DPI PNG in paper/graphs/."""
    eps_path = os.path.join(paper_dir, f"{name}.eps")
    png_path = os.path.join(graphs_dir, f"{name}.png")
    fig.tight_layout()
    fig.savefig(eps_path, format="eps", bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated {eps_path} and {png_path}")


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    paper_dir = os.path.abspath(os.path.join(here, "..", "paper"))
    graphs_dir = os.path.join(paper_dir, "graphs")
    os.makedirs(graphs_dir, exist_ok=True)

    with open(os.path.join(here, "results_all.json"), "r") as f:
        data = json.load(f)

    summary = data["summary"]
    runs = data["runs"]

    # ------------------------------------------------------------------
    # Fig. 1: Factorial Architecture Performance (20 Seeds, Held-Out DAGs)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    ordered = [
        ("CMAC\n(Full HRL)", "CMAC_Full", C_BLUE, ""),
        ("Monolithic\n+ Gate", "Monolithic_Gate", C_VERMILION, "//"),
        ("Flat\n+ Gate", "Flat_Gate", C_GREEN, "\\\\"),
        ("CMAC\n(Penalty Only)", "CMAC_PenaltyOnly", C_SKY, ".."),
        ("Flat\n(No Gate)", "Flat", C_ORANGE, "xx"),
        ("Monolithic\n(No Gate)", "Monolithic", C_PURPLE, "++"),
        ("CMAC\n(Verifier Only)", "CMAC_VerifierOnly", "#888888", "--"),
        ("CMAC\n(Dir. Only)", "CMAC_DirectorOnly", "#AAAAAA", "oo"),
        ("Static\nHeuristic", "Static_Heuristic", "#444444", "||"),
    ]
    x = np.arange(len(ordered))
    means = [summary[k]["mean_score"] for _, k, _, _ in ordered]
    stds = [summary[k]["std_score"] for _, k, _, _ in ordered]
    colors = [c for _, _, c, _ in ordered]
    hatches = [h for _, _, _, h in ordered]

    bars = ax.bar(x, means, yerr=clipped_yerr(means, stds), capsize=4, width=0.62, color=colors, edgecolor="black", linewidth=0.8, zorder=3)
    for bar, h in zip(bars, hatches):
        bar.set_hatch(h)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _, _, _ in ordered])
    ax.set_ylabel("Held-Out Cohesion Score (0-10)")
    ax.set_ylim(0, 11.4)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for idx, (m, s) in enumerate(zip(means, stds)):
        ax.text(idx, min(10.0, m + s) + 0.2, f"{m:.2f}", ha="center", va="bottom", fontweight="bold", fontsize=8.5)
    save_fig(fig, paper_dir, graphs_dir, "Fig1")

    # ------------------------------------------------------------------
    # Fig. 2: Cross-Seed Distribution (20 Independent Seeds, Categorical Strip + Mean/CI)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.0, 4.1))
    dist_arms = [
        ("CMAC (Full HRL)", "CMAC_Full", C_BLUE, "o"),
        ("Monolithic + Gate", "Monolithic_Gate", C_VERMILION, "^"),
        ("Flat + Gate", "Flat_Gate", C_GREEN, "s"),
        ("CMAC (Penalty Only)", "CMAC_PenaltyOnly", C_SKY, "D"),
        ("Flat (No Gate)", "Flat", C_ORANGE, "v"),
        ("Monolithic (No Gate)", "Monolithic", C_PURPLE, "P"),
    ]
    rng = np.random.default_rng(42)
    y_pos = np.arange(len(dist_arms))
    for i, (lbl, key, col, marker) in enumerate(dist_arms):
        pts = np.array(summary[key]["scores_per_seed"])
        jitter = rng.uniform(-0.16, 0.16, size=len(pts))
        ax.scatter(pts, np.full_like(pts, i) + jitter, color=col, marker=marker, s=28, zorder=2)
        m = summary[key]["mean_score"]
        lo = m - summary[key]["ci95_low"]
        hi = summary[key]["ci95_high"] - m
        ax.errorbar(m, i, xerr=[[lo], [hi]], fmt="none", ecolor="black", elinewidth=1.8, capsize=5, zorder=4)
        ax.scatter([m], [i], color="black", marker="|", s=140, linewidths=2.2, zorder=5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for lbl, _, _, _ in dist_arms])
    ax.invert_yaxis()
    ax.set_xlabel("Held-Out Cohesion Score (0-10; 20 Seeds with 95% Bootstrap CI)")
    ax.set_xlim(3.5, 10.4)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    save_fig(fig, paper_dir, graphs_dir, "Fig2")

    # ------------------------------------------------------------------
    # Fig. 3: Processed Context Tokens per Episode (Mean +/- SD)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    tok_arms = [
        ("Monolithic\n(No Gate)", "Monolithic"),
        ("Monolithic\n+ Gate", "Monolithic_Gate"),
        ("Flat\n(No Gate)", "Flat"),
        ("Flat\n+ Gate", "Flat_Gate"),
        ("CMAC\n(Full HRL)", "CMAC_Full"),
    ]
    t_keys = [k for _, k in tok_arms]
    wrk = np.array([summary[k]["mean_worker_tokens"] for k in t_keys])
    dr = np.array([summary[k]["mean_director_tokens"] for k in t_keys])
    tot = wrk + dr
    tot_std = np.array([summary[k]["std_total_tokens"] for k in t_keys])

    x = np.arange(len(tok_arms))
    ax.bar(x, wrk, width=0.52, label="Worker / Execution Tokens", color=C_BLUE, edgecolor="black", linewidth=0.8, zorder=3)
    ax.bar(
        x, dr, width=0.52, bottom=wrk, yerr=tot_std, capsize=4,
        label="Director / Planning Tokens", color=C_ORANGE, edgecolor="black", linewidth=0.8, hatch="///", zorder=3,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in tok_arms])
    ax.set_ylabel("Est. Serialization Tokens per Episode")
    ax.set_ylim(0, max(tot + tot_std) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True)
    for idx, (tv, sv) in enumerate(zip(tot, tot_std)):
        ax.text(idx, tv + sv + 45, f"{tv:.0f}", ha="center", va="bottom", fontweight="bold", fontsize=9)
    save_fig(fig, paper_dir, graphs_dir, "Fig3")

    # ------------------------------------------------------------------
    # Fig. 4: Held-Out Convergence & Rejection Dynamics (20 Seeds, 15,000 Steps)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    steps = np.array(runs["CMAC_Full"][0]["epoch_points"])
    conv_series = [
        ("CMAC (Full HRL)", "CMAC_Full", C_BLUE, "#D2E6F4", "-", 2.2),
        ("Monolithic + Gate", "Monolithic_Gate", C_VERMILION, "#F7D9C9", "--", 1.8),
        ("Flat + Gate", "Flat_Gate", C_GREEN, "#D1EFE6", "-.", 1.8),
        ("CMAC (Penalty Only)", "CMAC_PenaltyOnly", C_SKY, "#DCF0FA", ":", 1.8),
        ("CMAC (Dir. Only)", "CMAC_DirectorOnly", C_ORANGE, "#FAECD0", (0, (3, 1, 1, 1)), 1.6),
        ("Monolithic (No Gate)", "Monolithic", C_PURPLE, "#F1DFEA", (0, (1, 1)), 1.5),
    ]
    for lbl, key, col, fill_col, ls, lw in conv_series:
        mat = np.array([r["cohesion_curve"] for r in runs[key]])
        m_c = mat.mean(axis=0)
        s_c = mat.std(axis=0, ddof=1)
        ax1.fill_between(steps, np.clip(m_c - s_c, 0, 1), np.clip(m_c + s_c, 0, 1), color=fill_col, zorder=1)
        ax1.plot(steps, m_c, label=lbl, color=col, linestyle=ls, linewidth=lw, zorder=3)

    ax1.set_xlabel("Environment Training Steps")
    ax1.set_ylabel("Held-Out Normalized Cohesion")
    ax1.set_ylim(0.26, 1.06)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True, fontsize=7.5)

    rej_mat = np.array([r["rejection_curve"] for r in runs["CMAC_Full"]])
    rej_m = rej_mat.mean(axis=0)
    rej_s = rej_mat.std(axis=0, ddof=1)
    ax2.fill_between(steps, np.clip(rej_m - rej_s, 0, 0.35), np.clip(rej_m + rej_s, 0, 0.35), color="#F7D9C9", zorder=1)
    ax2.plot(steps, rej_m, color=C_VERMILION, linewidth=2.0, marker="o", markersize=4, label="CMAC Rejection Rate", zorder=3)
    ax2.axhline(0.10, color=C_GREY, linestyle="--", linewidth=1.3, label="Irreducible Slip Floor (10%)")
    ax2.set_xlabel("Environment Training Steps")
    ax2.set_ylabel("Held-Out Rejected Action Rate")
    ax2.set_ylim(0.0, 0.25)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", frameon=True, fontsize=8)
    save_fig(fig, paper_dir, graphs_dir, "Fig4")

    # ------------------------------------------------------------------
    # Fig. 5: Component Scaling (K in {6, 12, 18}, 8 Seeds)
    # ------------------------------------------------------------------
    ext_path = os.path.join(here, "results_extensions.json")
    ext_data = None
    if os.path.exists(ext_path):
        with open(ext_path, "r") as f:
            ext_data = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    ks = [6, 12, 18]
    scaling = data["scaling"]
    scale_arms = [
        ("CMAC (Full HRL)", "CMAC_Full", C_BLUE, "o", "-"),
        ("Monolithic + Gate", "Monolithic_Gate", C_VERMILION, "^", "--"),
        ("Flat + Gate", "Flat_Gate", C_GREEN, "s", "-."),
        ("CMAC (Dir. Only)", "CMAC_DirectorOnly", C_ORANGE, "D", ":"),
    ]
    for lbl, key, col, marker, ls in scale_arms:
        ys = [scaling[str(k)][key]["mean_score"] for k in ks]
        ye = [scaling[str(k)][key]["std_score"] for k in ks]
        ax1.errorbar(ks, ys, yerr=clipped_yerr(ys, ye), label=lbl, color=col, marker=marker, linestyle=ls, linewidth=2.0, capsize=4)

        yt = [scaling[str(k)][key]["mean_total_tokens"] for k in ks]
        ax2.plot(ks, yt, label=lbl, color=col, marker=marker, linestyle=ls, linewidth=2.0)

    if ext_data and "scripted_dir_scaling" in ext_data:
        sd_sc = ext_data["scripted_dir_scaling"]
        ys_sd = [sd_sc[str(k)]["mean_score"] for k in ks]
        ye_sd = [sd_sc[str(k)]["std_score"] for k in ks]
        yt_sd = [sd_sc[str(k)]["mean_total_tokens"] for k in ks]
        ax1.errorbar(ks, ys_sd, yerr=clipped_yerr(ys_sd, ye_sd), label="CMAC (Scripted Dir.)", color=C_SKY, marker="P", linestyle=(0, (5, 2)), linewidth=1.8, capsize=4)
        ax2.plot(ks, yt_sd, label="CMAC (Scripted Dir.)", color=C_SKY, marker="P", linestyle=(0, (5, 2)), linewidth=1.8)

    ax1.set_xticks(ks)
    ax1.set_xlabel("Component Count K")
    ax1.set_ylabel("Held-Out Cohesion Score (0-10)")
    ax1.set_ylim(2.2, 10.8)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True, fontsize=8)

    ax2.set_xticks(ks)
    ax2.set_xlabel("Component Count K")
    ax2.set_ylabel("Est. Serialization Tokens per Episode")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True, fontsize=8)
    save_fig(fig, paper_dir, graphs_dir, "Fig5")

    # ------------------------------------------------------------------
    # Fig. 6: Hyperparameter & Noise Sensitivity (Lambda & Slip Rate, 8 Seeds)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    lam_sw = data["lambda_sweep"]
    lams = [float(k) for k in lam_sw.keys()]
    lam_m = [lam_sw[str(lv)]["mean_score"] for lv in lams]
    lam_s = [lam_sw[str(lv)]["std_score"] for lv in lams]
    ax1.errorbar(lams, lam_m, yerr=clipped_yerr(lam_m, lam_s), color=C_BLUE, marker="o", linewidth=2.0, capsize=4, label="CMAC (Full HRL)")
    ax1.axvline(1.875, color=C_VERMILION, linestyle="--", linewidth=1.4, label=r"Analytical Threshold $\lambda^* = 1.875$")
    ax1.set_xlabel(r"Destruction Penalty Weight $\lambda$")
    ax1.set_ylabel("Held-Out Cohesion Score (0-10)")
    ax1.set_ylim(3.5, 10.6)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", frameon=True, fontsize=8)

    slip_sw = data["slip_sweep"]
    slips = [float(k) for k in slip_sw.keys()]
    for lbl, key, col, marker, ls in [
        ("CMAC (Full HRL)", "CMAC_Full", C_BLUE, "o", "-"),
        ("Monolithic + Gate", "Monolithic_Gate", C_VERMILION, "^", "--"),
        ("Flat + Gate", "Flat_Gate", C_GREEN, "s", "-."),
    ]:
        sm = [slip_sw[str(sr)][key]["mean_score"] for sr in slips]
        ss = [slip_sw[str(sr)][key]["std_score"] for sr in slips]
        ax2.errorbar([s * 100 for s in slips], sm, yerr=clipped_yerr(sm, ss), label=lbl, color=col, marker=marker, linestyle=ls, linewidth=2.0, capsize=4)
    ax2.set_xlabel("Stochastic Execution Slip Rate (%)")
    ax2.set_ylabel("Held-Out Cohesion Score (0-10)")
    ax2.set_ylim(3.5, 10.6)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower left", frameon=True, fontsize=8)
    save_fig(fig, paper_dir, graphs_dir, "Fig6")

    # ------------------------------------------------------------------
    # Fig. 7 (optional if results_extensions.json exists): Director Necessity & 100k K=12 Check
    # ------------------------------------------------------------------
    if ext_data:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
        p_keys = ["0.0", "0.25", "1.0"]
        p_labels = ["0% Obs.\n(Latent)", "25% Obs.\n(Partial)", "100% Obs.\n(Explicit)"]
        p_ab = ext_data["partial_dep_ablation"]
        xp = np.arange(len(p_keys))
        w = 0.34
        full_m = [p_ab[k]["CMAC_Full"]["mean_score"] for k in p_keys]
        full_s = [p_ab[k]["CMAC_Full"]["std_score"] for k in p_keys]
        scr_m = [p_ab[k]["CMAC_ScriptedDir"]["mean_score"] for k in p_keys]
        scr_s = [p_ab[k]["CMAC_ScriptedDir"]["std_score"] for k in p_keys]

        b_full = ax1.bar(xp - w / 2, full_m, yerr=clipped_yerr(full_m, full_s), width=w, capsize=4, label="CMAC (Learned SMDP Dir.)", color=C_BLUE, edgecolor="black", linewidth=0.8, zorder=3)
        b_scr = ax1.bar(xp + w / 2, scr_m, yerr=clipped_yerr(scr_m, scr_s), width=w, capsize=4, label="CMAC (Scripted Topo. Dir.)", color=C_VERMILION, hatch="//", edgecolor="black", linewidth=0.8, zorder=3)
        ax1.set_xticks(xp)
        ax1.set_xticklabels(p_labels)
        ax1.set_ylabel("Held-Out Cohesion Score (0-10)")
        ax1.set_ylim(0, 11.4)
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True, fontsize=8)
        for idx, (mf, ms) in enumerate(zip(full_m, scr_m)):
            ax1.text(idx - w / 2, min(10.0, mf + full_s[idx]) + 0.2, f"{mf:.2f}", ha="center", va="bottom", fontweight="bold", fontsize=8.5)
            ax1.text(idx + w / 2, min(10.0, ms + scr_s[idx]) + 0.2, f"{ms:.2f}", ha="center", va="bottom", fontweight="bold", fontsize=8.5)

        fg_ext = ext_data["flat_gate_100k_k12"]
        ep_pts = np.array(fg_ext["epoch_points"]) / 1000.0
        fg_curve = np.array(fg_ext["mean_curve"]) * 10.0
        ax2.plot(ep_pts, fg_curve, color=C_GREEN, marker="s", markersize=4, linewidth=2.0, label="Flat + Gate (K=12, 100k steps)")
        ax2.axhline(9.99, color=C_BLUE, linestyle="--", linewidth=1.8, label="CMAC_Full (K=12 @ 20k: 9.99)")
        ax2.axhline(8.50, color=C_GREY, linestyle=":", linewidth=1.4, label="Success Threshold (8.50)")
        ax2.set_xlabel("Environment Training Steps (Thousands)")
        ax2.set_ylabel("Held-Out Cohesion Score (0-10)")
        ax2.set_ylim(2.5, 10.8)
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.legend(loc="center right", frameon=True, fontsize=8)
        save_fig(fig, paper_dir, graphs_dir, "Fig7")

    # ------------------------------------------------------------------
    # Fig. 8 (optional if results_llm.json exists): Real Ollama LLM Benchmark
    # ------------------------------------------------------------------
    llm_path = os.path.join(here, "results_llm.json")
    if os.path.exists(llm_path):
        with open(llm_path, "r") as f:
            llm_data = json.load(f)
        lsum = llm_data["summary"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.0))
        a_list = [
            ("Monolithic", "Monolithic", C_PURPLE, "++"),
            ("Sliding\nWindow", "SlidingWindow", C_ORANGE, "xx"),
            ("Flat\n+ Gate", "Flat_Gate", C_GREEN, "//"),
            ("CMAC\n(Ours)", "CMAC", C_BLUE, ""),
        ]
        if "CMAC_Sig" in lsum:
            a_list.append(("CMAC\n+ Sig.", "CMAC_Sig", C_SKY, ".."))
        x = np.arange(len(a_list))
        pass_pct = [lsum[k]["mean_pass_rate"] * 100 for _, k, _, _ in a_list]
        toks = [lsum[k]["mean_total_tokens"] for _, k, _, _ in a_list]
        cols = [c for _, _, c, _ in a_list]
        hats = [h for _, _, _, h in a_list]

        b1 = ax1.bar(x, pass_pct, width=0.55, color=cols, edgecolor="black", linewidth=0.8)
        for b, h in zip(b1, hats):
            b.set_hatch(h)
        ax1.set_xticks(x)
        ax1.set_xticklabels([l for l, _, _, _ in a_list])
        ax1.set_ylabel("Functional Unit-Test Pass Rate (%)")
        ax1.set_ylim(0, 115)
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        for i, v in enumerate(pass_pct):
            ax1.text(i, v + 2.5, f"{v:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=8.5)

        b2 = ax2.bar(x, toks, width=0.55, color=cols, edgecolor="black", linewidth=0.8)
        for b, h in zip(b2, hats):
            b.set_hatch(h)
        ax2.set_xticks(x)
        ax2.set_xticklabels([l for l, _, _, _ in a_list])
        ax2.set_ylabel("Mean Real LLM Tokens per Module")
        ax2.set_ylim(0, max(toks) * 1.18)
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        for i, v in enumerate(toks):
            ax2.text(i, v + max(toks) * 0.025, f"{int(v + 0.5)}", ha="center", va="bottom", fontweight="bold", fontsize=8.5)
        save_fig(fig, paper_dir, graphs_dir, "Fig8")


if __name__ == "__main__":
    main()

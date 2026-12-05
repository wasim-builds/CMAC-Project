# Collaborative Multi-Agent Canvas (CMAC)

![License](https://img.shields.io/badge/license-MIT-blue)
![Python](https://img.shields.io/badge/python-3.10%2B-green)

This repository contains the reproducible PyTorch HRL benchmark, local LLM unit-tested Python synthesis evaluation, figure generation pipeline, and Springer Nature (*Autonomous Agents and Multi-Agent Systems*, JAAMAS) journal manuscript for **"Collaborative Multi-Agent Canvas (CMAC): Hierarchical Reinforcement Learning with Verified Rollback for Long-Horizon Generative Synthesis"**.

## Research Overview
Monolithic generative pipelines retain expanding prompt histories, causing quadratic attention/KV overhead and positional attention decay ("Lost in the Middle"), while unguided flat multi-agent search risks destructive overwrites of completed work. CMAC addresses both by combining:
- **Learned SMDP Director Policy ($\pi_d$):** A slot-equivariant pointer policy trained under Semi-Markov Decision Process (SMDP) discounting to route active sub-goals $g_i$ over dependency DAGs.
- **Stateless Worker Policy ($\pi_w$):** Strictly on-policy PPO-Clip actors observing only the deterministically serialized Shared Canvas $\mathcal{M}(C_t)$ and active sub-goal $g_i$.
- **Syntactic Verifier ($\mathcal{V}_{\mathrm{syn}}$) & Dual Cohesion Gate ($\Phi - \lambda\Psi$):** Checks schema/AST validity and penalizes structural or semantic regression above analytical threshold $\lambda^* = 1.875$, rolling back invalid or slipped transitions under an equal step budget.

## Summary of Results (from `src/results_all.json` & `src/results_llm.json`)
- **20-Seed Held-Out Factorial ($K{=}6$, $60$ unseen DOM/AST DAGs/seed, $10\%$ shared slip):**
  - **CMAC_Full (Ours):** `10.00 ± 0.00` cohesion (`100.0%` success), `315.3` estimated serialization tokens/episode (`80.0%` fewer than `Monolithic+Gate`, `49.9%` fewer than `Flat+Gate`).
  - **Monolithic+Gate / Flat+Gate:** Verification gating lifts scores from `4.18` / `4.19` (`0.0%–0.1%`) to `9.47 ± 1.13` (`88.2%`, `1,577.0` est. tokens) and `9.12 ± 1.03` (`80.0%`, `629.1` est. tokens).
  - **Ablations:** `CMAC_DirectorOnly` (`4.17 ± 0.00`), `CMAC_VerifierOnly` (`4.17 ± 0.00`), `CMAC_PenaltyOnly` (`8.54 ± 2.59`, `75.0%`), proving both verification and dual regression penalties are required.
- **Component Scaling ($K \in \{6, 12, 18\}$, 8 seeds):** Under `12` and `18` components, `Monolithic+Gate` (`3.18`, `3.07`) and `Flat+Gate` (`3.15`, `3.07`) collapse to `0.0%` success, whereas `CMAC_Full` sustains `9.99 ± 0.01` (`100.0%`) at $K{=}12$ and `9.15 ± 2.33` (`87.5%`) at $K{=}18$.
- **Real Local LLM Synthesis (`llama3.2:3b`, 8 Python modules, 40 unit tests, deterministic sub-goal routing):** Stateless gated execution eliminates all syntax errors (`0` vs. `14`) and raises macro-averaged module pass rates from `18.8%` (`15.0%` pooled; `Monolithic`, `13,524.6` real tokens; `SlidingWindow`, `9,897.4` real tokens) to `65.6%` (`60.0%` pooled; `Flat+Gate`, `4,174.5` tokens, `25.0%` full-module success) and `62.5%` (`55.0%` pooled; `CMAC`, `1,454.1` tokens, `37.5%` full-module success; `89.2%` token reduction vs. `Monolithic`, `65.2%` vs. `Flat+Gate`), while signature-only serialization (`CMAC+Sig`) drops to `37.5%` macro (`35.0%` pooled) with `36` regressions.
- **Targeted Controls (`src/run_extensions.py` & `src/results_extensions.json`):** Extending `Flat+Gate` fivefold to `100,000` steps at $K{=}12$ still plateaus at `3.70 ± 0.13` (`0.0%` success, `92.5%` gate rejections), and leakage-free partial-dependency ablations ($p_{\mathrm{obs}} \in \{0.0, 0.25, 1.0\}$ with unordered categorical role IDs) show `CMAC_ScriptedDir` collapses (`3.18`–`3.30`) when edges are latent/partial while `CMAC_Full` achieves `9.71 ± 1.30` (`95.0%`) at $p_{\mathrm{obs}}{=}0.0$ and `10.00 ± 0.00` (`100.0%`) at $p_{\mathrm{obs}}{=}0.25$.

---

## How to Reproduce Locally

### 1. Clone and Install Dependencies
```bash
git clone https://github.com/wasim-builds/CMAC-Project.git
cd CMAC-Project
python3 -m venv env
source env/bin/activate
pip install torch numpy scipy matplotlib
```

### 2. Run the 20-Seed HRL Factorial, Scaling, and Sensitivity Benchmarks
```bash
python3 src/simulation.py
```
*Writes `src/results_all.json`, `src/results_variance.json`, and `src/training_logs.txt`.*

### 3. Run Targeted Extension Controls (100k Budget Check & Partial-Dependency Ablation)
```bash
python3 src/run_extensions.py
```
*Writes `src/results_extensions.json`.*

### 4. Run the Local LLM Python Module Synthesis Benchmark (Requires Ollama + `llama3.2:3b`)
```bash
ollama pull llama3.2:3b
python3 src/llm_eval.py
```
*Writes `src/results_llm.json` (checkpointed in `src/results_llm_ckpt.json`).*

### 5. Regenerate All Publication Figures (`Fig1`–`Fig8`)
```bash
python3 src/plot_results.py
```
*Writes vector EPS files `paper/Fig1.eps`–`paper/Fig8.eps` and 300-DPI PNG previews `paper/graphs/Fig1.png`–`paper/graphs/Fig8.png`.*

---

## Manuscript & Overleaf Submission Files
- [paper/main.tex](paper/main.tex) — Full 21-page Springer Nature (`sn-jnl.cls`, `sn-mathphys-num`) JAAMAS manuscript.
- [paper/information_sheet.tex](paper/information_sheet.tex) — Mandatory 2-page JAAMAS submission Information Sheet.
- [CMAC_Overleaf_Springer.zip](CMAC_Overleaf_Springer.zip) — Ready-to-upload Overleaf archive (`New Project -> Upload Project`, Compiler: `pdfLaTeX`).
- `paper/Fig1.eps`–`paper/Fig8.eps` — Vector EPS figures formatted to JAAMAS artwork guidelines.

---

**Authors:**
- Koduru Hajarathaiah (School of Computer Science and Engineering, VIT-AP University)
- Rolla Subrahmanyam (School of Computer Science and Engineering, VIT Chennai)
- Mohammed Wasim Khan (School of Computer Science and Engineering, VIT-AP University)
- Venkata Bhikshapathi Chenam* (School of Computer Science and Engineering, VIT-AP University)

**Corresponding Author:** `venkatab.chenam@vitap.ac.in`  
**Contact:** `wasim.21mis7125@vitapstudent.ac.in`

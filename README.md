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
  - **CMAC_Full (Ours):** `10.00 ± 0.00` cohesion (`100.0%` success), `315.3` tokens/episode (`80.0%` fewer tokens than `Monolithic+Gate`, `49.9%` fewer than `Flat+Gate`).
  - **Monolithic+Gate / Flat+Gate:** Verification gating lifts scores from `4.18` / `4.19` (`0.0%–0.1%`) to `9.47 ± 1.13` (`88.2%`, `1,577.0` tokens) and `9.12 ± 1.03` (`80.0%`, `629.1` tokens).
  - **Ablations:** `CMAC_DirectorOnly` (`4.17 ± 0.00`), `CMAC_VerifierOnly` (`4.17 ± 0.00`), `CMAC_PenaltyOnly` (`8.54 ± 2.59`, `75.0%`), proving both verification and dual regression penalties are required.
- **Component Scaling ($K \in \{6, 12, 18\}$, 8 seeds):** Under `12` and `18` components, `Monolithic+Gate` (`3.18`, `3.07`) and `Flat+Gate` (`3.15`, `3.07`) collapse to `0.0%` success, whereas `CMAC_Full` sustains `9.99 ± 0.01` (`100.0%`) at $K{=}12$ and `9.15 ± 2.33` (`87.5%`) at $K{=}18$.
- **Real Local LLM Synthesis (`llama3.2:3b`, 3 Python modules, 12 unit tests):** Stateless gated execution raises unit-test pass rates from `33.3%` (`Monolithic`, `6,318.3` tokens; `SlidingWindow`, `5,075.0` tokens) to `83.3%` (`Flat+Gate`, `1,892.3` tokens) and `66.7%` (`CMAC`, `1,295.7` tokens; `79.5%` token reduction vs. `Monolithic`, `0` syntax errors).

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

### 3. Run the Local LLM Python Module Synthesis Benchmark (Requires Ollama + `llama3.2:3b`)
```bash
ollama pull llama3.2:3b
python3 src/llm_eval.py
```
*Writes `src/results_llm.json`.*

### 4. Regenerate All Publication Figures (`Fig1`–`Fig7`)
```bash
python3 src/plot_results.py
```
*Writes vector EPS files `paper/Fig1.eps`–`paper/Fig7.eps` and 300-DPI PNG previews `paper/graphs/Fig1.png`–`paper/graphs/Fig7.png`.*

---

## Manuscript & Overleaf Submission Files
- [paper/main.tex](paper/main.tex) — Full 18-page Springer Nature (`sn-jnl.cls`, `sn-mathphys-num`) JAAMAS manuscript.
- [paper/information_sheet.tex](paper/information_sheet.tex) — Mandatory 2-page JAAMAS submission Information Sheet.
- [CMAC_Overleaf_Springer.zip](CMAC_Overleaf_Springer.zip) — Ready-to-upload Overleaf archive (`New Project -> Upload Project`, Compiler: `pdfLaTeX`).
- `paper/Fig1.eps`–`Fig7.eps` — Vector EPS figures formatted to JAAMAS artwork guidelines.

---

**Authors:**
- Koduru Hajarathaiah (School of Computer Science and Engineering, VIT-AP University)
- Rolla Subrahmanyam (School of Computer Science and Engineering, VIT Chennai)
- Mohammed Wasim Khan (School of Computer Science and Engineering, VIT-AP University)
- Venkata Bhikshapathi Chenam* (School of Computer Science and Engineering, VIT-AP University)

**Corresponding Author:** `venkatab.chenam@vitap.ac.in`  
**Contact:** `wasim.21mis7125@vitapstudent.ac.in`

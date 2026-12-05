"""
Targeted Q1 reviewer extension experiments for CMAC:
  1. Add CMAC_ScriptedDir to scaling (K in {6, 12, 18}, 8 seeds).
  2. Extended 100,000-step budget check for Flat_Gate at K=12 (8 seeds) to verify
     whether Flat_Gate collapse is under-training or sparse-exploration wall.
  3. Partial/implicit dependency regime (role-correlated latent DAGs with
     partially observed prerequisite annotations, p_obs in {0.0, 0.25, 1.0})
     comparing learned CMAC_Full Director vs CMAC_ScriptedDir across 20 seeds.
"""

import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List

import numpy as np
import torch
import torch.optim as optim

import simulation as sim


def run_partial_dep_task(args):
    mode, seed, p_obs, num_slots, total_env_steps = args
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train_rng = np.random.default_rng(seed)
    eval_rng = np.random.default_rng(seed + 100000)

    max_steps = num_slots + 4
    num_episodes = total_env_steps // max_steps

    def sample_role_dag(domain: str, rng: np.random.Generator) -> sim.TaskSpec:
        pool = sim.DOM_POOL if domain == "dom" else sim.AST_POOL
        # Slots appear in shuffled slot positions 0..K-1, while true dependency
        # follows semantic role hierarchy (earlier pool index -> later pool index).
        role_indices = np.arange(num_slots)
        slot_positions = rng.permutation(num_slots)
        chosen = [pool[role_indices[slot_positions[i]]] for i in range(num_slots)]
        # Semantic order in slot coordinates: sort slots by their pool tier
        tier_order = sorted(range(num_slots), key=lambda i: int(slot_positions[i]))
        parents: Dict[int, List[int]] = {i: [] for i in range(num_slots)}
        for pos, node_idx in enumerate(tier_order):
            if pos == 0:
                continue
            max_p = min(2, pos)
            n_p = int(rng.integers(1, max_p + 1))
            chosen_p = rng.choice(tier_order[:pos], size=n_p, replace=False)
            parents[node_idx] = [int(p) for p in chosen_p]
        return sim.TaskSpec(
            domain=domain,
            num_slots=num_slots,
            slots=chosen,
            parents=parents,
            topo_order=[int(x) for x in tier_order],
        )

    # Fixed non-monotonic permutation so one-hot role columns carry zero ordinal rank cues
    _UNORDERED_PERM = [3, 0, 5, 1, 4, 2]

    def role_onehot_mat(task: sim.TaskSpec) -> np.ndarray:
        pool = sim.DOM_POOL if task.domain == "dom" else sim.AST_POOL
        idx_map = {name: i for i, name in enumerate(pool)}
        k = task.num_slots
        mat = np.zeros((k, k), dtype=np.float32)
        for slot_i, role_name in enumerate(task.slots):
            raw_idx = idx_map[role_name]
            perm_idx = _UNORDERED_PERM[raw_idx] if k == len(_UNORDERED_PERM) else raw_idx
            mat[slot_i, perm_idx] = 1.0
        return mat

    def build_partial_dir_obs(canvas: sim.CanvasState, obs_parents: Dict[int, List[int]], step_idx: int) -> np.ndarray:
        k = canvas.task.num_slots
        out_deg = np.zeros(k, dtype=np.float32)
        for u in range(k):
            for p in obs_parents[u]:
                out_deg[p] += 1.0
        out_deg /= max(1.0, float(k))
        dom_f = 1.0 if canvas.task.domain == "dom" else 0.0
        step_f = step_idx / float(max_steps)
        role_oh = role_onehot_mat(canvas.task)
        feats = np.zeros((k, 6 + k), dtype=np.float32)
        for i in range(k):
            aligned = 1.0 if canvas.nodes.get(i, {}).get("aligned", False) else 0.0
            draft = 1.0 if (i in canvas.nodes and not canvas.nodes[i].get("aligned", False)) else 0.0
            ready = 1.0 if (aligned == 0.0 and all(canvas.nodes.get(p, {}).get("aligned", False) for p in obs_parents[i])) else 0.0
            feats[i, :6] = [aligned, draft, ready, out_deg[i], dom_f, step_f]
            feats[i, 6:] = role_oh[i]
        return feats

    def build_partial_worker_obs(
        canvas: sim.CanvasState,
        obs_parents: Dict[int, List[int]],
        goal_idx: int,
        step_idx: int,
    ) -> np.ndarray:
        k = canvas.task.num_slots
        state_vec = sim.slot_feature_vector(canvas)
        ready_vec = np.zeros(k, dtype=np.float32)
        for idx in range(k):
            already = canvas.nodes.get(idx, {}).get("aligned", False)
            ready_vec[idx] = 1.0 if (not already and all(canvas.nodes.get(p, {}).get("aligned", False) for p in obs_parents[idx])) else 0.0
        goal_vec = np.zeros(k, dtype=np.float32)
        goal_vec[goal_idx] = 1.0
        meta = np.array([1.0 if canvas.task.domain == "dom" else 0.0, step_idx / float(max_steps)], dtype=np.float32)
        return np.concatenate([state_vec, ready_vec, goal_vec, meta])

    def sample_obs_parents(task: sim.TaskSpec, rng: np.random.Generator) -> Dict[int, List[int]]:
        obs_p: Dict[int, List[int]] = {i: [] for i in range(task.num_slots)}
        for u, ps in task.parents.items():
            for p in ps:
                if float(rng.random()) < p_obs:
                    obs_p[u].append(p)
        return obs_p

    def scripted_partial_goal(canvas: sim.CanvasState, obs_parents: Dict[int, List[int]], step: int) -> int:
        # Topological rule over ONLY observed edges (unobserved edges are unknown to heuristic)
        k = canvas.task.num_slots
        indeg = {i: 0 for i in range(k)}
        adj = {i: [] for i in range(k)}
        for u in range(k):
            for p in obs_parents[u]:
                indeg[u] += 1
                adj[p].append(u)
        q = [i for i in range(k) if indeg[i] == 0]
        topo = []
        while q:
            u = q.pop(0)
            topo.append(u)
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        for idx in topo:
            if not canvas.nodes.get(idx, {}).get("aligned", False):
                if all(canvas.nodes.get(p, {}).get("aligned", False) for p in obs_parents[idx]):
                    return idx
        for idx in range(k):
            if not canvas.nodes.get(idx, {}).get("aligned", False):
                return idx
        return step % k

    w_obs_dim = num_slots * 3 + 2
    worker_model = sim.MLPActorCritic(obs_dim=w_obs_dim, num_actions=sim.OPS_PER_SLOT)
    worker_opt = optim.Adam(worker_model.parameters(), lr=1e-3)
    director_model = None
    director_opt = None
    if mode == "CMAC_Full":
        director_model = sim.PointerDirectorActorCritic(slot_feat_dim=6 + num_slots, hidden=48)
        director_opt = optim.Adam(director_model.parameters(), lr=1e-3)

    def run_ep(task: sim.TaskSpec, ep_rng: np.random.Generator, greedy: bool) -> dict:
        k = task.num_slots
        obs_parents = sample_obs_parents(task, ep_rng)
        canvas = sim.CanvasState(task=task)
        w_obs, w_act, w_lp, w_rew, w_val, w_done = [], [], [], [], [], []
        d_obs, d_act, d_lp, d_rew, d_val, d_done, d_dt, d_mask = [], [], [], [], [], [], [], []

        cur_goal = None
        opt_start = 0
        opt_rew = 0.0
        opt_dobs = None
        opt_mask = None
        opt_val = 0.0
        opt_lp = 0.0
        total_tok = 0

        for step in range(max_steps):
            incomplete = [i for i in range(k) if not canvas.nodes.get(i, {}).get("aligned", False)]
            if not incomplete:
                break
            need_new = cur_goal is None or canvas.nodes.get(cur_goal, {}).get("aligned", False) or (step - opt_start >= 2)
            if need_new:
                if cur_goal is not None and director_model is not None and not greedy:
                    d_obs.append(opt_dobs)
                    d_act.append(cur_goal)
                    d_lp.append(opt_lp)
                    d_rew.append(opt_rew)
                    d_val.append(opt_val)
                    d_done.append(False)
                    d_dt.append(max(1, step - opt_start))
                    d_mask.append(opt_mask)
                if director_model is not None:
                    feats = build_partial_dir_obs(canvas, obs_parents, step)
                    total_tok += 8 + 3 * k
                    mask = np.array([0.0 if canvas.nodes.get(i, {}).get("aligned", False) else 1.0 for i in range(k)], dtype=np.float32)
                    with torch.no_grad():
                        logits, val = director_model(torch.tensor(feats, dtype=torch.float32).unsqueeze(0))
                        logits = logits.squeeze(0).masked_fill(torch.tensor(mask) == 0, -1e9)
                        dist = torch.distributions.Categorical(logits=logits)
                        g = int(torch.argmax(logits).item()) if greedy else int(dist.sample().item())
                        opt_lp = float(dist.log_prob(torch.tensor(g)).item())
                        opt_val = float(val.item())
                    cur_goal = g
                    opt_dobs = feats
                    opt_mask = mask
                else:
                    total_tok += 6 + 2 * k
                    cur_goal = scripted_partial_goal(canvas, obs_parents, step)
                opt_start = step
                opt_rew = 0.0

            _, canvas_tok = sim.serialize_canvas(canvas)
            total_tok += canvas_tok + 12
            obs_w = build_partial_worker_obs(canvas, obs_parents, cur_goal, step)
            with torch.no_grad():
                logits, val_w = worker_model(torch.tensor(obs_w, dtype=torch.float32).unsqueeze(0))
                dist_w = torch.distributions.Categorical(logits=logits.squeeze(0))
                act = int(torch.argmax(logits.squeeze(0)).item()) if greedy else int(dist_w.sample().item())
                lp_w = float(dist_w.log_prob(torch.tensor(act)).item())
                v_w = float(val_w.item())

            op = act
            if op == 0 and float(ep_rng.random()) < 0.10:
                op = 2
            cand = sim.apply_action(canvas, cur_goal, op)
            syn_ok = sim.verify_syntax_and_topology(cand)
            prog, ds, dsem = sim.compute_deltas(canvas, cand, cur_goal, syn_ok)
            psi = 0.6 * ds + 0.4 * dsem
            r_raw = 1.5 * prog - 2.0 * psi
            if (not syn_ok) or (r_raw < 0.15):
                r_step = min(r_raw, -0.5)
            else:
                canvas = cand
                r_step = r_raw

            opt_rew += (0.99 ** (step - opt_start)) * r_step
            done = (step == max_steps - 1) or all(canvas.nodes.get(i, {}).get("aligned", False) for i in range(k))
            if not greedy:
                w_obs.append(obs_w)
                w_act.append(act)
                w_lp.append(lp_w)
                w_rew.append(r_step)
                w_val.append(v_w)
                w_done.append(done)
            if done:
                break

        if cur_goal is not None and director_model is not None and not greedy:
            d_obs.append(opt_dobs)
            d_act.append(cur_goal)
            d_lp.append(opt_lp)
            d_rew.append(opt_rew)
            d_val.append(opt_val)
            d_done.append(True)
            d_dt.append(max(1, step + 1 - opt_start))
            d_mask.append(opt_mask)

        score = sim.objective_cohesion_score(canvas)
        return {
            "score": score,
            "success": 1.0 if score >= 8.5 else 0.0,
            "tokens": total_tok,
            "w_buf": (w_obs, w_act, w_lp, w_rew, w_val, w_done),
            "d_buf": (d_obs, d_act, d_lp, d_rew, d_val, d_done, d_dt, d_mask),
        }

    eval_tasks = [sample_role_dag("dom" if i % 2 == 0 else "ast", eval_rng) for i in range(60)]
    w_buf = ([], [], [], [], [], [])
    d_buf = ([], [], [], [], [], [], [], [])

    for ep in range(num_episodes):
        task = sample_role_dag("dom" if ep % 2 == 0 else "ast", train_rng)
        ep_res = run_ep(task, train_rng, greedy=False)
        for dst, src in zip(w_buf, ep_res["w_buf"]):
            dst.extend(src)
        if director_model is not None:
            for dst, src in zip(d_buf, ep_res["d_buf"]):
                dst.extend(src)
        if (ep + 1) % 4 == 0 or ep == num_episodes - 1:
            sim.ppo_update_mlp(worker_model, worker_opt, *w_buf)
            for lst in w_buf:
                lst.clear()
            if director_model is not None and d_buf[0]:
                sim.ppo_update_mlp(
                    director_model, director_opt,
                    d_buf[0], d_buf[1], d_buf[2], d_buf[3], d_buf[4], d_buf[5],
                    epochs=4, entropy_coef=0.02, dt_buf=d_buf[6], act_mask_buf=d_buf[7],
                )
                for lst in d_buf:
                    lst.clear()

    ev_scores, ev_succ, ev_tok = [], [], []
    for t in eval_tasks:
        r = run_ep(t, eval_rng, greedy=True)
        ev_scores.append(r["score"])
        ev_succ.append(r["success"])
        ev_tok.append(r["tokens"])
    return {
        "mode": mode,
        "seed": seed,
        "p_obs": p_obs,
        "mean_score": float(np.mean(ev_scores)),
        "success_rate": float(np.mean(ev_succ)),
        "mean_tokens": float(np.mean(ev_tok)),
    }


def _partial_worker(args):
    return run_partial_dep_task(args)


def main():
    import sys
    partial_only = "--partial-only" in sys.argv[1:]
    t0 = time.time()
    here = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(here, "results_extensions.json")
    scale_seeds = list(range(42, 50))  # same 8 seeds as simulation.py scaling

    if partial_only and os.path.exists(out_path):
        with open(out_path, "r") as f:
            prev = json.load(f)
        sd_summary = prev["scripted_dir_scaling"]
        fg100_block = prev["flat_gate_100k_k12"]
        print("[1-2/3] Reusing existing scripted_dir_scaling & flat_gate_100k_k12 from results_extensions.json.", flush=True)
    else:
        print("[1/3] Running CMAC_ScriptedDir scaling across K in {6, 12, 18} (8 seeds)...", flush=True)
        sd_tasks = []
        for k_val in (6, 12, 18):
            steps = 15000 if k_val == 6 else (20000 if k_val == 12 else 24000)
            for s in scale_seeds:
                sd_tasks.append(("CMAC_ScriptedDir", s, k_val, steps, 1.5, 2.0, 0.6, 0.4, 0.15, 0.10, False))
        sd_raw = {6: [], 12: [], 18: []}
        with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
            for res in ex.map(sim._worker_task, sd_tasks):
                sd_raw[res["num_slots"]].append(res)
        sd_summary = {str(k): sim.summarize_mode(sd_raw[k]) for k in (6, 12, 18)}
        for k in ("6", "12", "18"):
            s = sd_summary[k]
            print(f"  CMAC_ScriptedDir K={k:>2s}: {s['mean_score']:.2f}+/-{s['std_score']:.2f}, succ={s['mean_success_rate']*100:.1f}%, tok={s['mean_total_tokens']:.1f}", flush=True)

        print("\n[2/3] Running Flat_Gate extended 100k-step check at K=12 (8 seeds)...", flush=True)
        fg100_tasks = [("Flat_Gate", s, 12, 100000, 1.5, 2.0, 0.6, 0.4, 0.15, 0.10, True) for s in scale_seeds]
        fg100_runs = []
        with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
            for res in ex.map(sim._worker_task, fg100_tasks):
                fg100_runs.append(res)
        fg100_runs.sort(key=lambda r: r["seed"])
        fg100_sum = sim.summarize_mode(fg100_runs)
        fg100_block = {
            "summary": fg100_sum,
            "epoch_points": fg100_runs[0]["epoch_points"],
            "mean_curve": [float(x) for x in np.mean([r["cohesion_curve"] for r in fg100_runs], axis=0)],
        }
        print(f"  Flat_Gate @ 100k (K=12): {fg100_sum['mean_score']:.2f}+/-{fg100_sum['std_score']:.2f}, succ={fg100_sum['mean_success_rate']*100:.1f}%, tok={fg100_sum['mean_total_tokens']:.1f}", flush=True)

    print("\n[3/3] Running Latent/Partial Dependency Director ablation (p_obs in {0.0, 0.25, 1.0}, K=6, 20 seeds)...", flush=True)
    seeds_20 = list(range(42, 62))
    partial_tasks = [
        (m, s, p_obs, 6, 20000)
        for p_obs in (0.0, 0.25, 1.0)
        for m in ("CMAC_ScriptedDir", "CMAC_Full")
        for s in seeds_20
    ]
    p_raw = {str(p): {"CMAC_ScriptedDir": [], "CMAC_Full": []} for p in (0.0, 0.25, 1.0)}
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        for res in ex.map(_partial_worker, partial_tasks):
            p_raw[str(res["p_obs"])][res["mode"]].append(res)

    partial_summary = {}
    for p_str in ("0.0", "0.25", "1.0"):
        partial_summary[p_str] = {}
        for m in ("CMAC_ScriptedDir", "CMAC_Full"):
            rows = p_raw[p_str][m]
            scores = np.array([r["mean_score"] for r in rows])
            succs = np.array([r["success_rate"] for r in rows])
            toks = np.array([r["mean_tokens"] for r in rows])
            partial_summary[p_str][m] = {
                "scores_per_seed": [float(x) for x in scores],
                "mean_score": float(scores.mean()),
                "std_score": float(scores.std(ddof=1)),
                "mean_success_rate": float(succs.mean()),
                "mean_tokens": float(toks.mean()),
            }
        a = np.array(partial_summary[p_str]["CMAC_Full"]["scores_per_seed"])
        b = np.array(partial_summary[p_str]["CMAC_ScriptedDir"]["scores_per_seed"])
        p_perm = sim.permutation_pvalue(a, b)
        d_val = sim.cohens_d(a, b)
        partial_summary[p_str]["p_perm"] = p_perm
        partial_summary[p_str]["cohens_d"] = d_val
        print(
            f"  p_obs={p_str:4s} | CMAC_Full: {a.mean():.2f}+/-{a.std(ddof=1):.2f} ({partial_summary[p_str]['CMAC_Full']['mean_success_rate']*100:.1f}%) "
            f"vs ScriptedDir: {b.mean():.2f}+/-{b.std(ddof=1):.2f} ({partial_summary[p_str]['CMAC_ScriptedDir']['mean_success_rate']*100:.1f}%) "
            f"| p_perm={p_perm:.4f}, d={d_val:.2f}",
            flush=True,
        )

    out = {
        "scripted_dir_scaling": sd_summary,
        "flat_gate_100k_k12": fg100_block,
        "partial_dep_ablation": partial_summary,
        "runtime_seconds": round(time.time() - t0, 2),
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved src/results_extensions.json in {out['runtime_seconds']}s.")


if __name__ == "__main__":
    main()

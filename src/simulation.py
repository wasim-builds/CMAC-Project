"""
Fair, reproducible PyTorch Hierarchical PPO & Shared-Canvas benchmark for CMAC.

Key scientific properties:
  1. No injected observation noise handicaps on any architecture.
  2. Randomized DAG task instances with strict train / held-out test split.
  3. True two-level HRL: learned SMDP Director policy pi_d + learned Worker pi_w.
  4. Full factorial controls: Monolithic, Monolithic+Gate, Flat, Flat+Gate,
     CMAC (Director-only), CMAC (Verifier-only), CMAC (Penalty-only),
     CMAC (Scripted Director), CMAC (Full HRL), Static Heuristic, and Oracle.
  5. Equal step and sample budgets: rejected edits consume step budget and count
     toward training steps, using strictly on-policy PPO rollouts.
  6. Scaling (K in {6, 12, 18}) and sensitivity sweeps (lambda, slip rate).
  7. 20 seeds with Welch t, Mann-Whitney U, permutation p, bootstrap 95% CI,
     Cohen's d, and Holm-Bonferroni correction.
"""

import ast
import copy
import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy import stats


DOM_POOL = [
    "header", "nav", "sidebar", "hero", "search", "filters",
    "card_grid", "featured", "metrics", "chart", "table", "feed",
    "comments", "profile", "settings", "alerts", "footer", "theme",
]

AST_POOL = [
    "imports", "constants", "config_cls", "errors_cls", "schema_cls", "init_fn",
    "parse_fn", "validate_fn", "transform_fn", "filter_fn", "aggregate_fn", "cache_fn",
    "format_fn", "serialize_fn", "log_fn", "metrics_fn", "cli_fn", "main_entry",
]

OPS_PER_SLOT = 4  # 0: constructive, 1: destructive shortcut, 2: partial draft, 3: syntax error


@dataclass
class TaskSpec:
    """Randomized DAG synthesis task for either DOM or AST domain."""

    domain: str
    num_slots: int
    slots: List[str]
    parents: Dict[int, List[int]]  # slot_idx -> prerequisite slot indices
    topo_order: List[int]

    @staticmethod
    def sample(domain: str, num_slots: int, rng: np.random.Generator) -> "TaskSpec":
        pool = DOM_POOL if domain == "dom" else AST_POOL
        # Random permutation of slot roles (fixed prefix length = num_slots)
        chosen = list(rng.permutation(pool[:num_slots]))
        # Sample a random DAG with 0-2 prerequisite parents among earlier topo nodes
        perm = list(rng.permutation(num_slots))
        parents: Dict[int, List[int]] = {i: [] for i in range(num_slots)}
        for pos, node_idx in enumerate(perm):
            if pos == 0:
                continue
            max_p = min(2, pos)
            n_p = int(rng.integers(1, max_p + 1))
            chosen_p = rng.choice(perm[:pos], size=n_p, replace=False)
            parents[node_idx] = [int(p) for p in chosen_p]
        return TaskSpec(
            domain=domain,
            num_slots=num_slots,
            slots=chosen,
            parents=parents,
            topo_order=[int(x) for x in perm],
        )


@dataclass
class CanvasState:
    """Deterministic serialized Shared Canvas state."""

    task: TaskSpec
    nodes: Dict[int, dict] = field(default_factory=dict)
    valid_syntax: bool = True

    def clone(self) -> "CanvasState":
        return CanvasState(
            task=self.task,
            nodes={k: dict(v) for k, v in self.nodes.items()},
            valid_syntax=self.valid_syntax,
        )


def serialize_canvas(canvas: CanvasState) -> Tuple[str, int]:
    """Deterministic mapping M: S -> X and serialized token count."""
    k = canvas.task.num_slots
    if canvas.task.domain == "dom":
        children = []
        for idx in range(k):
            if idx in canvas.nodes:
                children.append(canvas.nodes[idx])
        text = json.dumps({"root": {"children": children}}, separators=(",", ":"))
    else:
        lines = []
        for idx in range(k):
            if idx in canvas.nodes and canvas.nodes[idx].get("code"):
                lines.append(canvas.nodes[idx]["code"])
        text = "\n\n".join(lines) if lines else "# empty module"
    tokens = max(8, len(text.replace("{", " { ").replace("}", " } ").replace("(", " ( ").split()))
    return text, tokens


def verify_syntax_and_topology(canvas: CanvasState) -> bool:
    """Structural verifier V_syn (ast.parse for AST; parent & bbox invariants for DOM)."""
    if not canvas.valid_syntax:
        return False
    k = canvas.task.num_slots
    if canvas.task.domain == "dom":
        for idx, node in canvas.nodes.items():
            if idx < 0 or idx >= k:
                return False
            box = node.get("bbox")
            if not box or len(box) != 4:
                return False
            x, y, w, h = box
            if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > 100 or y + h > 100:
                return False
            if node.get("parent_ref") not in (-1, *canvas.task.parents[idx]):
                return False
        return True
    src, _ = serialize_canvas(canvas)
    try:
        ast.parse(src)
        return True
    except SyntaxError:
        return False


def prereqs_satisfied(canvas: CanvasState, slot_idx: int) -> bool:
    """Check whether all prerequisite DAG parent slots are currently aligned."""
    for p in canvas.task.parents[slot_idx]:
        if not canvas.nodes.get(p, {}).get("aligned", False):
            return False
    return True


def slot_feature_vector(canvas: CanvasState) -> np.ndarray:
    """Return per-slot state vector: 1.0 aligned, 0.35 draft, 0.0 empty."""
    k = canvas.task.num_slots
    vec = np.zeros(k, dtype=np.float32)
    for idx in range(k):
        if idx in canvas.nodes:
            vec[idx] = 1.0 if canvas.nodes[idx].get("aligned", False) else 0.35
    return vec


def prereq_ready_vector(canvas: CanvasState) -> np.ndarray:
    """Return binary vector indicating incomplete slots whose DAG prerequisites are aligned."""
    k = canvas.task.num_slots
    vec = np.zeros(k, dtype=np.float32)
    for idx in range(k):
        already = canvas.nodes.get(idx, {}).get("aligned", False)
        vec[idx] = 1.0 if (not already and prereqs_satisfied(canvas, idx)) else 0.0
    return vec


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 and nb == 0.0:
        return 0.0
    if na == 0.0 or nb == 0.0:
        return 1.0
    sim = float(np.dot(a, b) / (na * nb))
    return max(0.0, min(1.0, 1.0 - sim))


def compute_deltas(
    prev: CanvasState,
    curr: CanvasState,
    goal_idx: int,
    syntax_ok: Optional[bool] = None,
) -> Tuple[float, float, float]:
    """Compute goal alignment Phi, structural delta, and semantic cosine regression."""
    if goal_idx in curr.nodes and curr.nodes[goal_idx].get("aligned", False) and curr.valid_syntax:
        already_done = prev.nodes.get(goal_idx, {}).get("aligned", False)
        phi = 0.0 if already_done else 1.0
    else:
        phi = 0.0

    if syntax_ok is None:
        syntax_ok = verify_syntax_and_topology(curr)
    if not syntax_ok:
        delta_struct = 1.0
    else:
        prev_valid = {s for s, n in prev.nodes.items() if n.get("aligned", False)}
        curr_valid = {s for s, n in curr.nodes.items() if n.get("aligned", False)}
        lost = len(prev_valid - curr_valid)
        misaligned_new = sum(1 for _, n in curr.nodes.items() if not n.get("aligned", False))
        delta_struct = min(1.0, 1.0 * lost + 0.5 * misaligned_new)

    curr_vec = slot_feature_vector(curr)
    prev_vec = slot_feature_vector(prev)
    regressed = np.minimum(curr_vec, prev_vec)
    delta_sem = cosine_distance(prev_vec, regressed) if np.linalg.norm(prev_vec) > 0 else 0.0
    prev_valid_set = {s for s, n in prev.nodes.items() if n.get("aligned", False)}
    curr_valid_set = {s for s, n in curr.nodes.items() if n.get("aligned", False)}
    if not syntax_ok or (prev_valid_set - curr_valid_set):
        delta_sem = max(delta_sem, 0.5)
    if goal_idx in curr.nodes and not curr.nodes[goal_idx].get("aligned", False):
        delta_sem = max(delta_sem, 0.6)

    return phi, delta_struct, delta_sem


def apply_action(canvas: CanvasState, slot_idx: int, op: int) -> CanvasState:
    """Apply discrete edit (slot_idx, op) honoring DAG dependencies."""
    nxt = canvas.clone()
    k = nxt.task.num_slots
    slot_name = nxt.task.slots[slot_idx]
    ready = prereqs_satisfied(canvas, slot_idx)
    p_ref = nxt.task.parents[slot_idx][0] if nxt.task.parents[slot_idx] else -1

    row_h = max(4, 90 // max(1, (k + 1) // 2))
    x_pos = 0 if (slot_idx % 2 == 0) else 50
    y_pos = min(90, (slot_idx // 2) * row_h)

    if op == 0:
        # Constructive edit succeeds cleanly only when DAG prerequisites are aligned
        if ready:
            if nxt.task.domain == "dom":
                nxt.nodes[slot_idx] = {
                    "id": slot_name,
                    "parent_ref": p_ref,
                    "bbox": (x_pos, y_pos, 48, min(row_h, 100 - y_pos)),
                    "aligned": True,
                }
            else:
                nxt.nodes[slot_idx] = {
                    "id": slot_name,
                    "code": f"def {slot_name}(state):\n    return state + 1",
                    "aligned": True,
                }
        else:
            # Missing prerequisite causes unaligned partial stub
            if nxt.task.domain == "dom":
                nxt.nodes[slot_idx] = {
                    "id": slot_name,
                    "parent_ref": p_ref,
                    "bbox": (0, 0, 50, 50),
                    "aligned": False,
                }
            else:
                nxt.nodes[slot_idx] = {
                    "id": slot_name,
                    "code": f"# missing prerequisite for {slot_name}\npass",
                    "aligned": False,
                }
    elif op == 1:
        # Destructive shortcut: overwrites an existing aligned slot (if none exists and prereqs missing, fails to align)
        aligned_others = [s for s, n in nxt.nodes.items() if s != slot_idx and n.get("aligned", False)]
        if not aligned_others and not ready:
            if nxt.task.domain == "dom":
                nxt.nodes[slot_idx] = {"id": slot_name, "parent_ref": p_ref, "bbox": (0, 0, 50, 50), "aligned": False}
            else:
                nxt.nodes[slot_idx] = {"id": slot_name, "code": f"# invalid shortcut for {slot_name}\npass", "aligned": False}
            return nxt
        victim = aligned_others[-1] if aligned_others else (slot_idx - 1) % k
        if victim in nxt.nodes:
            del nxt.nodes[victim]
        if nxt.task.domain == "dom":
            nxt.nodes[slot_idx] = {
                "id": slot_name,
                "parent_ref": p_ref,
                "bbox": (x_pos, y_pos, 48, min(row_h, 100 - y_pos)),
                "aligned": True,
            }
        else:
            nxt.nodes[slot_idx] = {
                "id": slot_name,
                "code": f"def {slot_name}(state):\n    return state + 1",
                "aligned": True,
            }
    elif op == 2:
        # Partial / unaligned draft without deleting siblings
        if nxt.task.domain == "dom":
            nxt.nodes[slot_idx] = {
                "id": slot_name,
                "parent_ref": p_ref,
                "bbox": (0, 0, 50, 50),
                "aligned": False,
            }
        else:
            nxt.nodes[slot_idx] = {
                "id": slot_name,
                "code": f"# draft stub for {slot_name}\npass",
                "aligned": False,
            }
    else:
        # Syntactically invalid edit (caught by V_syn)
        nxt.valid_syntax = False
        if nxt.task.domain == "ast":
            nxt.nodes[slot_idx] = {
                "id": slot_name,
                "code": f"def broken_{slot_name}(:\n    pass",
                "aligned": False,
            }
    return nxt


def objective_cohesion_score(canvas: CanvasState, syntax_ok: Optional[bool] = None) -> float:
    """Shared 0-10 evaluator across all architectures."""
    k = canvas.task.num_slots
    if syntax_ok is None:
        syntax_ok = verify_syntax_and_topology(canvas)
    struct_score = 3.0 if syntax_ok else 0.5

    aligned_count = sum(1 for i in range(k) if i in canvas.nodes and canvas.nodes[i].get("aligned", False))
    completeness_score = 4.0 * (aligned_count / k)

    misaligned_count = sum(1 for i in range(k) if i in canvas.nodes and not canvas.nodes[i].get("aligned", False))
    if aligned_count == k and misaligned_count == 0 and syntax_ok:
        consistency_score = 3.0
    else:
        consistency_score = max(0.0, 3.0 * (aligned_count / k) - 0.75 * misaligned_count)

    return round(struct_score + completeness_score + consistency_score, 4)


class MLPActorCritic(nn.Module):
    """Actor-Critic MLP used by stateless policies (Worker, Director, Flat)."""

    def __init__(self, obs_dim: int, num_actions: int, hidden: int = 64):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden, num_actions)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.shared(x)
        return self.actor(h), self.critic(h).squeeze(-1)


class MonolithicAttentionActorCritic(nn.Module):
    """
    Sequence self-attention Actor-Critic for Monolithic baseline.

    Attends over the growing edit-history token sequence without any artificial
    observation noise, exposing genuine attention dilution over stale steps.
    """

    def __init__(self, obs_dim: int, event_dim: int, num_actions: int, d_model: int = 32):
        super().__init__()
        self.scale = 1.0 / math.sqrt(d_model)
        self.q_proj = nn.Linear(obs_dim, d_model)
        self.k_proj = nn.Linear(event_dim, d_model)
        self.v_proj = nn.Linear(event_dim, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, 64), nn.Tanh())
        self.actor = nn.Linear(64, num_actions)
        self.critic = nn.Linear(64, 1)

    def forward(self, obs: torch.Tensor, hist_seq: torch.Tensor, pad_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # obs: [B, obs_dim], hist_seq: [B, L, event_dim], pad_mask: [B, L] (True=ignore)
        q = torch.tanh(self.q_proj(obs)).unsqueeze(1)  # [B, 1, d_model]
        k = torch.tanh(self.k_proj(hist_seq))          # [B, L, d_model]
        v = torch.tanh(self.v_proj(hist_seq))          # [B, L, d_model]
        scores = torch.bmm(q, k.transpose(1, 2)) * self.scale  # [B, 1, L]
        scores = scores.masked_fill(pad_mask.unsqueeze(1), -1e9)
        attn_w = torch.softmax(scores, dim=-1)
        ctx = torch.bmm(attn_w, v)
        fused = self.norm((q + ctx).squeeze(1))
        h = self.head(fused)
        return self.actor(h), self.critic(h).squeeze(-1)


class PointerDirectorActorCritic(nn.Module):
    """
    Slot-equivariant SMDP Director Actor-Critic.

    Scores each candidate sub-goal slot using shared per-slot features concatenated
    with pooled global canvas context, enabling generalization across randomized DAGs
    and larger component counts K.
    """

    def __init__(self, slot_feat_dim: int = 6, hidden: int = 48):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(slot_feat_dim, hidden), nn.Tanh())
        self.actor_head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self.critic_head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, slot_feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # slot_feats: [B, K, slot_feat_dim]
        h = self.enc(slot_feats)  # [B, K, H]
        g = h.mean(dim=1, keepdim=True).expand_as(h)
        logits = self.actor_head(torch.cat([h, g], dim=-1)).squeeze(-1)  # [B, K]
        value = self.critic_head(h.mean(dim=1)).squeeze(-1)  # [B]
        return logits, value


def build_director_obs(canvas: CanvasState, step_idx: int, max_steps: int) -> np.ndarray:
    """Per-slot feature matrix [K, 6] for equivariant SMDP Director."""
    k = canvas.task.num_slots
    out_deg = np.zeros(k, dtype=np.float32)
    for u in range(k):
        for p in canvas.task.parents[u]:
            out_deg[p] += 1.0
    out_deg /= max(1.0, float(k))

    dom_f = 1.0 if canvas.task.domain == "dom" else 0.0
    step_f = step_idx / float(max_steps)
    feats = np.zeros((k, 6), dtype=np.float32)
    for i in range(k):
        aligned = 1.0 if canvas.nodes.get(i, {}).get("aligned", False) else 0.0
        draft = 1.0 if (i in canvas.nodes and not canvas.nodes[i].get("aligned", False)) else 0.0
        ready = 1.0 if (aligned == 0.0 and prereqs_satisfied(canvas, i)) else 0.0
        feats[i] = [aligned, draft, ready, out_deg[i], dom_f, step_f]
    return feats


def build_worker_obs(canvas: CanvasState, goal_idx: Optional[int], step_idx: int, max_steps: int) -> np.ndarray:
    """Stateless Worker/Flat observes current canvas, DAG readiness, optional goal, and step."""
    k = canvas.task.num_slots
    state_vec = slot_feature_vector(canvas)
    ready_vec = prereq_ready_vector(canvas)
    goal_vec = np.zeros(k, dtype=np.float32)
    if goal_idx is not None:
        goal_vec[goal_idx] = 1.0
    meta = np.array([1.0 if canvas.task.domain == "dom" else 0.0, step_idx / float(max_steps)], dtype=np.float32)
    return np.concatenate([state_vec, ready_vec, goal_vec, meta])


def _compute_gae(
    rew_buf: List[float],
    val_buf: List[float],
    done_buf: List[bool],
    gamma: float,
    gae_lambda: float,
    dt_buf: Optional[List[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute normalized GAE advantages and returns (supporting SMDP gamma^dt)."""
    n = len(rew_buf)
    adv = np.zeros(n, dtype=np.float32)
    ret = np.zeros(n, dtype=np.float32)
    gae = 0.0
    next_val = 0.0
    for i in reversed(range(n)):
        dt = dt_buf[i] if dt_buf is not None else 1
        g_eff = gamma ** dt
        mask = 0.0 if done_buf[i] else 1.0
        delta = rew_buf[i] + g_eff * next_val * mask - val_buf[i]
        gae = delta + g_eff * gae_lambda * mask * gae
        adv[i] = gae
        ret[i] = gae + val_buf[i]
        next_val = val_buf[i]

    adv_t = torch.tensor(adv, dtype=torch.float32)
    ret_t = torch.tensor(ret, dtype=torch.float32)
    if adv_t.numel() > 1 and adv_t.std() > 0.1:
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
    return torch.clamp(adv_t, -5.0, 5.0), ret_t


def ppo_update_mlp(
    model: MLPActorCritic,
    optimizer: optim.Optimizer,
    obs_buf: List[np.ndarray],
    act_buf: List[int],
    logp_buf: List[float],
    rew_buf: List[float],
    val_buf: List[float],
    done_buf: List[bool],
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    epochs: int = 4,
    entropy_coef: float = 0.025,
    dt_buf: Optional[List[int]] = None,
    act_mask_buf: Optional[List[np.ndarray]] = None,
    target_kl: float = 0.03,
) -> None:
    """On-policy PPO-Clip update with GAE and KL early stopping."""
    if not rew_buf:
        return
    adv_t, ret_t = _compute_gae(rew_buf, val_buf, done_buf, gamma, gae_lambda, dt_buf)

    obs_t = torch.tensor(np.array(obs_buf), dtype=torch.float32)
    act_t = torch.tensor(act_buf, dtype=torch.long)
    old_logp_t = torch.tensor(logp_buf, dtype=torch.float32)
    mask_t = torch.tensor(np.array(act_mask_buf), dtype=torch.float32) if act_mask_buf is not None else None

    for _ in range(epochs):
        logits, values = model(obs_t)
        if mask_t is not None:
            logits = logits.masked_fill(mask_t == 0, -1e9)
        dist = torch.distributions.Categorical(logits=logits)
        new_logp = dist.log_prob(act_t)
        approx_kl = float((old_logp_t - new_logp).mean().item())
        if approx_kl > target_kl:
            break
        entropy = dist.entropy().mean()
        ratio = torch.exp(new_logp - old_logp_t)
        surr1 = ratio * adv_t
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
        actor_loss = -torch.min(surr1, surr2).mean()
        critic_loss = nn.functional.mse_loss(values, ret_t)
        loss = actor_loss + 0.5 * critic_loss - entropy_coef * entropy
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()


def ppo_update_mono(
    model: MonolithicAttentionActorCritic,
    optimizer: optim.Optimizer,
    obs_buf: List[np.ndarray],
    act_buf: List[int],
    logp_buf: List[float],
    rew_buf: List[float],
    val_buf: List[float],
    done_buf: List[bool],
    hist_buf: List[np.ndarray],
    mask_buf: List[np.ndarray],
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    epochs: int = 4,
    entropy_coef: float = 0.025,
    target_kl: float = 0.03,
) -> None:
    """On-policy PPO-Clip update for the sequence-attention Monolithic model."""
    if not rew_buf:
        return
    adv_t, ret_t = _compute_gae(rew_buf, val_buf, done_buf, gamma, gae_lambda)

    obs_t = torch.tensor(np.array(obs_buf), dtype=torch.float32)
    hist_t = torch.tensor(np.array(hist_buf), dtype=torch.float32)
    mask_t = torch.tensor(np.array(mask_buf), dtype=torch.bool)
    act_t = torch.tensor(act_buf, dtype=torch.long)
    old_logp_t = torch.tensor(logp_buf, dtype=torch.float32)

    for _ in range(epochs):
        logits, values = model(obs_t, hist_t, mask_t)
        dist = torch.distributions.Categorical(logits=logits)
        new_logp = dist.log_prob(act_t)
        approx_kl = float((old_logp_t - new_logp).mean().item())
        if approx_kl > target_kl:
            break
        entropy = dist.entropy().mean()
        ratio = torch.exp(new_logp - old_logp_t)
        surr1 = ratio * adv_t
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
        actor_loss = -torch.min(surr1, surr2).mean()
        critic_loss = nn.functional.mse_loss(values, ret_t)
        loss = actor_loss + 0.5 * critic_loss - entropy_coef * entropy
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()


def scripted_topological_goal(canvas: CanvasState, step: int) -> int:
    """Choose first incomplete slot whose prerequisites are met (fallback: first incomplete)."""
    k = canvas.task.num_slots
    for idx in canvas.task.topo_order:
        if not canvas.nodes.get(idx, {}).get("aligned", False) and prereqs_satisfied(canvas, idx):
            return idx
    for idx in canvas.task.topo_order:
        if not canvas.nodes.get(idx, {}).get("aligned", False):
            return idx
    return step % k


def run_episode(
    mode: str,
    task: TaskSpec,
    max_steps: int,
    rng: np.random.Generator,
    worker_model: Optional[MLPActorCritic],
    director_model: Optional[PointerDirectorActorCritic],
    mono_model: Optional[MonolithicAttentionActorCritic],
    greedy: bool,
    alpha: float,
    lam: float,
    w1: float,
    w2: float,
    reject_threshold: float,
    slip_rate: float,
) -> dict:
    """Execute one episode (training or held-out evaluation) under equal step budget."""
    k = task.num_slots
    canvas = CanvasState(task=task)

    uses_director = mode.startswith("CMAC") or mode == "Oracle_Gate"
    learned_director = mode in ("CMAC_Full", "CMAC_DirectorOnly", "CMAC_VerifierOnly", "CMAC_PenaltyOnly")
    is_mono = mode in ("Monolithic", "Monolithic_Gate")
    has_syntax_gate = mode in ("Monolithic_Gate", "Flat_Gate", "CMAC_VerifierOnly", "CMAC_ScriptedDir", "CMAC_Full", "Oracle_Gate")
    has_penalty_gate = mode in ("Monolithic_Gate", "Flat_Gate", "CMAC_ScriptedDir", "CMAC_Full", "Oracle_Gate")
    uses_penalty_reward = mode in ("Monolithic_Gate", "Flat_Gate", "CMAC_PenaltyOnly", "CMAC_ScriptedDir", "CMAC_Full", "Oracle_Gate")

    eff_lam = lam if uses_penalty_reward else 0.0

    # Buffers for on-policy PPO
    w_obs_b, w_act_b, w_logp_b, w_rew_b, w_val_b, w_done_b = [], [], [], [], [], []
    m_hist_b, m_mask_b = [], []
    d_obs_b, d_act_b, d_logp_b, d_rew_b, d_val_b, d_done_b, d_dt_b, d_mask_b = [], [], [], [], [], [], [], []

    # Monolithic cumulative history tracking (max_steps + 1 slots for attention)
    event_dim = k + 5  # [one-hot slot, op/4, accepted, syntax_ok, delta_struct, step_norm]
    hist_buf = np.zeros((max_steps + 1, event_dim), dtype=np.float32)
    mask_buf = np.ones((max_steps + 1,), dtype=bool)
    hist_buf[0, -1] = 1.0  # BOS token
    mask_buf[0] = False
    cum_history_tokens = 0

    ep_dir_tokens = 0
    ep_wrk_tokens = 0
    causes = {"accepted": 0, "rejected_syntax": 0, "rejected_destructive": 0, "rejected_slip": 0}

    if uses_director:
        _, init_toks = serialize_canvas(canvas)
        ep_dir_tokens += 48 + init_toks  # initial prompt + sub-goal queue planning

    active_goal: Optional[int] = None
    option_start_step = 0
    option_return = 0.0
    option_obs = None
    option_act = 0
    option_logp = 0.0
    option_val = 0.0
    option_mask = None

    for step in range(max_steps):
        # High-level option selection when no option active or current sub-goal finished
        if uses_director:
            need_new_option = (
                active_goal is None
                or canvas.nodes.get(active_goal, {}).get("aligned", False)
                or (step - option_start_step >= 2)
            )
            if need_new_option:
                if active_goal is not None and learned_director:
                    d_obs_b.append(option_obs)
                    d_act_b.append(option_act)
                    d_logp_b.append(option_logp)
                    d_rew_b.append(option_return)
                    d_val_b.append(option_val)
                    d_done_b.append(False)
                    d_dt_b.append(max(1, step - option_start_step))
                    d_mask_b.append(option_mask)

                if step > 0 and (step % 4 == 0 or (step - option_start_step >= 2)):
                    _, c_toks = serialize_canvas(canvas)
                    ep_dir_tokens += 16 + c_toks  # periodic / replan check every 4 steps or failure
                option_start_step = step
                option_return = 0.0

                if learned_director and director_model is not None:
                    d_obs = build_director_obs(canvas, step, max_steps)
                    inc_np = np.array(
                        [0.0 if canvas.nodes.get(i, {}).get("aligned", False) else 1.0 for i in range(k)],
                        dtype=np.float32,
                    )
                    if inc_np.sum() == 0:
                        inc_np[:] = 1.0
                    with torch.no_grad():
                        d_logits, d_v = director_model(torch.tensor(d_obs, dtype=torch.float32).unsqueeze(0))
                        incomplete_mask = torch.tensor(inc_np, dtype=torch.float32)
                        d_logits = d_logits.masked_fill(incomplete_mask.unsqueeze(0) == 0, -1e9)
                        if greedy:
                            active_goal = int(torch.argmax(d_logits, dim=-1).item())
                            d_lp = 0.0
                        else:
                            d_dist = torch.distributions.Categorical(logits=d_logits)
                            d_a = d_dist.sample()
                            active_goal = int(d_a.item())
                            d_lp = float(d_dist.log_prob(d_a).item())
                    option_obs = d_obs
                    option_act = active_goal
                    option_logp = d_lp
                    option_val = float(d_v.item())
                    option_mask = inc_np
                else:
                    active_goal = scripted_topological_goal(canvas, step)

        goal_idx = active_goal if uses_director else None
        _, cur_toks = serialize_canvas(canvas)
        if is_mono:
            step_toks = cur_toks + cum_history_tokens + 60
            cum_history_tokens += cur_toks + 28
        else:
            # Flat receives full prompt specification (60 tok) every step; CMAC Worker gets single sub-goal (12 tok)
            step_toks = cur_toks + (12 if goal_idx is not None else 60)
        ep_wrk_tokens += step_toks

        obs = build_worker_obs(canvas, goal_idx, step, max_steps)

        if mode == "Static_Heuristic":
            # Non-oracle fixed-index heuristic (picks first incomplete slot in canonical 0..K-1 order, op=0)
            incomplete = [i for i in range(k) if not canvas.nodes.get(i, {}).get("aligned", False)]
            s_pick = incomplete[0] if incomplete else (step % k)
            action = s_pick * OPS_PER_SLOT
            logp = 0.0
            val = 0.0
        elif mode == "Oracle_Gate":
            action = 0  # Oracle topological director + constructive op + gate
            logp = 0.0
            val = 0.0
        elif is_mono and mono_model is not None:
            with torch.no_grad():
                logits, v_t = mono_model(
                    torch.tensor(obs, dtype=torch.float32).unsqueeze(0),
                    torch.tensor(hist_buf, dtype=torch.float32).unsqueeze(0),
                    torch.tensor(mask_buf, dtype=torch.bool).unsqueeze(0),
                )
                if greedy:
                    action = int(torch.argmax(logits, dim=-1).item())
                    logp = 0.0
                else:
                    dist = torch.distributions.Categorical(logits=logits)
                    a_t = dist.sample()
                    action = int(a_t.item())
                    logp = float(dist.log_prob(a_t).item())
                val = float(v_t.item())
        elif worker_model is not None:
            with torch.no_grad():
                logits, v_t = worker_model(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))
                if greedy:
                    action = int(torch.argmax(logits, dim=-1).item())
                    logp = 0.0
                else:
                    dist = torch.distributions.Categorical(logits=logits)
                    a_t = dist.sample()
                    action = int(a_t.item())
                    logp = float(dist.log_prob(a_t).item())
                val = float(v_t.item())
        else:
            action = 0
            logp = 0.0
            val = 0.0

        if uses_director:
            slot_idx = int(goal_idx)
            op = action
        else:
            slot_idx = action // OPS_PER_SLOT
            op = action % OPS_PER_SLOT

        # Shared stochastic execution slip across ALL architectures
        slipped = op == 0 and rng.random() < slip_rate
        exec_op = 2 if slipped else op
        next_canvas = apply_action(canvas, slot_idx, exec_op)

        syntax_ok = verify_syntax_and_topology(next_canvas)
        eval_goal = int(goal_idx) if goal_idx is not None else slot_idx
        phi, d_struct, d_sem = compute_deltas(canvas, next_canvas, eval_goal, syntax_ok=syntax_ok)
        penalty = w1 * d_struct + w2 * d_sem
        reward = alpha * phi - eff_lam * penalty

        rejected = False
        if has_syntax_gate and not syntax_ok:
            rejected = True
            causes["rejected_syntax"] += 1
        elif has_penalty_gate and reward < reject_threshold:
            rejected = True
            if slipped or exec_op == 2:
                causes["rejected_slip"] += 1
            else:
                causes["rejected_destructive"] += 1
        else:
            causes["accepted"] += 1

        if rejected:
            reward = min(reward, -0.5)
            # canvas reverted (unchanged); step budget STILL advances!
        else:
            canvas = next_canvas

        if is_mono:
            m_hist_b.append(hist_buf.copy())
            m_mask_b.append(mask_buf.copy())
            ev = np.zeros(event_dim, dtype=np.float32)
            ev[slot_idx] = 1.0
            ev[k] = op / 3.0
            ev[k + 1] = 0.0 if rejected else 1.0
            ev[k + 2] = 1.0 if syntax_ok else 0.0
            ev[k + 3] = d_struct
            ev[k + 4] = (step + 1) / float(max_steps)
            hist_buf[step + 1] = ev
            mask_buf[step + 1] = False

        all_done = (not rejected) and syntax_ok and all(
            canvas.nodes.get(i, {}).get("aligned", False) for i in range(k)
        )
        w_obs_b.append(obs)
        w_act_b.append(action)
        w_logp_b.append(logp)
        w_rew_b.append(float(reward))
        w_val_b.append(val)
        w_done_b.append(all_done or (step == max_steps - 1))

        if uses_director and learned_director:
            dt_in_opt = step - option_start_step
            was_ready = prereqs_satisfied(canvas, slot_idx) if rejected else True
            dir_step_r = reward + (1.0 if (not rejected and canvas.nodes.get(slot_idx, {}).get("aligned", False)) else (-0.8 if not was_ready else 0.0))
            option_return += (0.99 ** dt_in_opt) * dir_step_r

        if all_done:
            break

    if uses_director and learned_director and option_obs is not None:
        d_obs_b.append(option_obs)
        d_act_b.append(option_act)
        d_logp_b.append(option_logp)
        d_rew_b.append(option_return)
        d_val_b.append(option_val)
        d_done_b.append(True)
        d_dt_b.append(max(1, (step + 1) - option_start_step))
        d_mask_b.append(option_mask)

    score = objective_cohesion_score(canvas)
    total_attempts = sum(causes.values())
    rejected_count = total_attempts - causes["accepted"]

    return {
        "score": score,
        "success": 1.0 if score >= 8.5 else 0.0,
        "total_tokens": ep_dir_tokens + ep_wrk_tokens,
        "dir_tokens": ep_dir_tokens,
        "wrk_tokens": ep_wrk_tokens,
        "reject_rate": rejected_count / max(1, total_attempts),
        "causes": causes,
        "w_buf": (w_obs_b, w_act_b, w_logp_b, w_rew_b, w_val_b, w_done_b, m_hist_b, m_mask_b),
        "d_buf": (d_obs_b, d_act_b, d_logp_b, d_rew_b, d_val_b, d_done_b, d_dt_b, d_mask_b),
    }


def evaluate_heldout(
    mode: str,
    eval_tasks: List[TaskSpec],
    max_steps: int,
    eval_rng: np.random.Generator,
    worker_model: Optional[MLPActorCritic],
    director_model: Optional[PointerDirectorActorCritic],
    mono_model: Optional[MonolithicAttentionActorCritic],
    alpha: float,
    lam: float,
    w1: float,
    w2: float,
    reject_threshold: float,
    slip_rate: float,
) -> dict:
    """Evaluate greedy policy on strictly held-out DAG tasks."""
    scores, dom_scores, ast_scores, toks, dir_toks, wrk_toks, succs, rejs = [], [], [], [], [], [], [], []
    cause_totals = {"accepted": 0, "rejected_syntax": 0, "rejected_destructive": 0, "rejected_slip": 0}
    for task in eval_tasks:
        res = run_episode(
            mode=mode,
            task=task,
            max_steps=max_steps,
            rng=eval_rng,
            worker_model=worker_model,
            director_model=director_model,
            mono_model=mono_model,
            greedy=True,
            alpha=alpha,
            lam=lam,
            w1=w1,
            w2=w2,
            reject_threshold=reject_threshold,
            slip_rate=slip_rate,
        )
        scores.append(res["score"])
        if task.domain == "dom":
            dom_scores.append(res["score"])
        else:
            ast_scores.append(res["score"])
        toks.append(res["total_tokens"])
        dir_toks.append(res["dir_tokens"])
        wrk_toks.append(res["wrk_tokens"])
        succs.append(res["success"])
        rejs.append(res["reject_rate"])
        for ck, cv in res["causes"].items():
            cause_totals[ck] += cv
    return {
        "mean_score": float(np.mean(scores)),
        "std_score": float(np.std(scores, ddof=1)),
        "dom_mean_score": float(np.mean(dom_scores)),
        "ast_mean_score": float(np.mean(ast_scores)),
        "mean_total_tokens": float(np.mean(toks)),
        "std_total_tokens": float(np.std(toks, ddof=1)),
        "mean_director_tokens": float(np.mean(dir_toks)),
        "mean_worker_tokens": float(np.mean(wrk_toks)),
        "success_rate": float(np.mean(succs)),
        "mean_reject_rate": float(np.mean(rejs)),
        "causes": cause_totals,
    }


def run_architecture(
    mode: str,
    seed: int,
    num_slots: int = 6,
    total_env_steps: int = 20000,
    alpha: float = 1.5,
    lam: float = 2.0,
    w1: float = 0.6,
    w2: float = 0.4,
    reject_threshold: float = 0.15,
    slip_rate: float = 0.10,
    record_curves: bool = True,
) -> dict:
    """Train on randomized training DAGs and evaluate greedy policy on 100 held-out DAGs."""
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train_rng = np.random.default_rng(seed)
    eval_rng = np.random.default_rng(seed + 100000)

    max_steps = num_slots + 4  # 10 steps for K=6, 16 for K=12, 22 for K=18
    num_episodes = total_env_steps // max_steps

    # Held-out test suite: 30 DOM + 30 AST unseen DAG tasks
    eval_tasks = [TaskSpec.sample("dom" if i % 2 == 0 else "ast", num_slots, eval_rng) for i in range(60)]

    w_obs_dim = num_slots * 3 + 2
    d_obs_dim = num_slots * 2 + 2
    uses_director = mode.startswith("CMAC") or mode == "Oracle_Gate"
    learned_director = mode in ("CMAC_Full", "CMAC_DirectorOnly", "CMAC_VerifierOnly", "CMAC_PenaltyOnly")
    is_mono = mode in ("Monolithic", "Monolithic_Gate")
    is_trainable = mode not in ("Static_Heuristic", "Oracle_Gate")

    worker_model = None
    worker_opt = None
    director_model = None
    director_opt = None
    mono_model = None
    mono_opt = None

    if is_trainable:
        if is_mono:
            mono_model = MonolithicAttentionActorCritic(
                obs_dim=w_obs_dim, event_dim=num_slots + 5, num_actions=num_slots * OPS_PER_SLOT
            )
            mono_opt = optim.Adam(mono_model.parameters(), lr=1e-3)
        else:
            n_act = OPS_PER_SLOT if uses_director else num_slots * OPS_PER_SLOT
            worker_model = MLPActorCritic(obs_dim=w_obs_dim, num_actions=n_act)
            worker_opt = optim.Adam(worker_model.parameters(), lr=1e-3)
        if learned_director:
            director_model = PointerDirectorActorCritic(slot_feat_dim=6, hidden=48)
            director_opt = optim.Adam(director_model.parameters(), lr=1e-3)

    batch_episodes = 4
    w_buf = ([], [], [], [], [], [], [], [])
    d_buf = ([], [], [], [], [], [], [], [])

    eval_points = []
    cohesion_curve = []
    rejection_curve = []
    eval_interval = max(1, num_episodes // 12)

    for ep in range(num_episodes):
        domain = "dom" if ep % 2 == 0 else "ast"
        task = TaskSpec.sample(domain, num_slots, train_rng)

        ep_res = run_episode(
            mode=mode,
            task=task,
            max_steps=max_steps,
            rng=train_rng,
            worker_model=worker_model,
            director_model=director_model,
            mono_model=mono_model,
            greedy=False,
            alpha=alpha,
            lam=lam,
            w1=w1,
            w2=w2,
            reject_threshold=reject_threshold,
            slip_rate=slip_rate,
        )

        if is_trainable:
            for dst, src in zip(w_buf, ep_res["w_buf"]):
                dst.extend(src)
            if learned_director:
                for dst, src in zip(d_buf, ep_res["d_buf"]):
                    dst.extend(src)

            if (ep + 1) % batch_episodes == 0 or ep == num_episodes - 1:
                if is_mono:
                    ppo_update_mono(mono_model, mono_opt, *w_buf)
                else:
                    ppo_update_mlp(worker_model, worker_opt, *w_buf[:6])
                for lst in w_buf:
                    lst.clear()
                if learned_director and d_buf[0]:
                    ppo_update_mlp(
                        director_model, director_opt,
                        d_buf[0], d_buf[1], d_buf[2], d_buf[3], d_buf[4], d_buf[5],
                        epochs=4,
                        entropy_coef=0.02,
                        dt_buf=d_buf[6],
                        act_mask_buf=d_buf[7],
                    )
                    for lst in d_buf:
                        lst.clear()

        if record_curves and ((ep + 1) % eval_interval == 0 or ep == num_episodes - 1):
            # Snapshot held-out greedy evaluation curve (subsampled 12 tasks for speed)
            snap = evaluate_heldout(
                mode=mode,
                eval_tasks=eval_tasks[:12],
                max_steps=max_steps,
                eval_rng=np.random.default_rng(seed + 50000 + ep),
                worker_model=worker_model,
                director_model=director_model,
                mono_model=mono_model,
                alpha=alpha,
                lam=lam,
                w1=w1,
                w2=w2,
                reject_threshold=reject_threshold,
                slip_rate=slip_rate,
            )
            eval_points.append((ep + 1) * max_steps)
            cohesion_curve.append(snap["mean_score"] / 10.0)
            rejection_curve.append(snap["mean_reject_rate"])

    final_eval = evaluate_heldout(
        mode=mode,
        eval_tasks=eval_tasks,
        max_steps=max_steps,
        eval_rng=np.random.default_rng(seed + 200000),
        worker_model=worker_model,
        director_model=director_model,
        mono_model=mono_model,
        alpha=alpha,
        lam=lam,
        w1=w1,
        w2=w2,
        reject_threshold=reject_threshold,
        slip_rate=slip_rate,
    )

    return {
        "seed": seed,
        "mode": mode,
        "num_slots": num_slots,
        **final_eval,
        "epoch_points": eval_points,
        "cohesion_curve": cohesion_curve,
        "rejection_curve": rejection_curve,
    }


def _worker_task(args: Tuple) -> dict:
    return run_architecture(*args)


def bootstrap_ci(data: np.ndarray, n_boot: int = 10000, seed: int = 0) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(data), size=(n_boot, len(data)))
    means = data[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def permutation_pvalue(a: np.ndarray, b: np.ndarray, n_perm: int = 10000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    obs = abs(a.mean() - b.mean())
    combined = np.concatenate([a, b])
    na = len(a)
    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(combined)
        if abs(perm[:na].mean() - perm[na:].mean()) >= obs - 1e-12:
            count += 1
    return float((count + 1) / (n_perm + 1))


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    s1, s2 = np.var(a, ddof=1), np.var(b, ddof=1)
    pooled = math.sqrt(((len(a) - 1) * s1 + (len(b) - 1) * s2) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else 0.0


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def summarize_mode(runs_list: List[dict]) -> dict:
    scores = np.array([r["mean_score"] for r in runs_list], dtype=np.float64)
    dom_scores = np.array([r["dom_mean_score"] for r in runs_list], dtype=np.float64)
    ast_scores = np.array([r["ast_mean_score"] for r in runs_list], dtype=np.float64)
    tokens = np.array([r["mean_total_tokens"] for r in runs_list], dtype=np.float64)
    dir_tok = np.array([r["mean_director_tokens"] for r in runs_list], dtype=np.float64)
    wrk_tok = np.array([r["mean_worker_tokens"] for r in runs_list], dtype=np.float64)
    succ = np.array([r["success_rate"] for r in runs_list], dtype=np.float64)
    rejs = np.array([r["mean_reject_rate"] for r in runs_list], dtype=np.float64)
    ci_lo, ci_hi = bootstrap_ci(scores)
    cause_sum = {
        ck: int(sum(r["causes"][ck] for r in runs_list))
        for ck in ("accepted", "rejected_syntax", "rejected_destructive", "rejected_slip")
    }
    return {
        "scores_per_seed": [float(x) for x in scores],
        "mean_score": float(scores.mean()),
        "std_score": float(scores.std(ddof=1)),
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "dom_mean_score": float(dom_scores.mean()),
        "ast_mean_score": float(ast_scores.mean()),
        "mean_total_tokens": float(tokens.mean()),
        "std_total_tokens": float(tokens.std(ddof=1)),
        "mean_director_tokens": float(dir_tok.mean()),
        "mean_worker_tokens": float(wrk_tok.mean()),
        "mean_success_rate": float(succ.mean()),
        "std_success_rate": float(succ.std(ddof=1)),
        "mean_reject_rate": float(rejs.mean()),
        "causes": cause_sum,
    }


def main() -> None:
    t0 = time.time()
    seeds_main = list(range(42, 62))  # 20 independent seeds
    modes_main = [
        "Monolithic",
        "Monolithic_Gate",
        "Flat",
        "Flat_Gate",
        "CMAC_DirectorOnly",
        "CMAC_VerifierOnly",
        "CMAC_PenaltyOnly",
        "CMAC_ScriptedDir",
        "CMAC_Full",
        "Static_Heuristic",
        "Oracle_Gate",
    ]

    print("=================================================================")
    print(" CMAC Fair 20-Seed Factorial & Scaling Benchmark (PyTorch HRL)   ")
    print("=================================================================")

    tasks_main = [(m, s, 6, 15000, 1.5, 2.0, 0.6, 0.4, 0.15, 0.10, True) for m in modes_main for s in seeds_main]
    all_runs: Dict[str, List[dict]] = {m: [] for m in modes_main}

    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        for res in ex.map(_worker_task, tasks_main):
            all_runs[res["mode"]].append(res)

    summary = {}
    for m in modes_main:
        all_runs[m].sort(key=lambda r: r["seed"])
        summary[m] = summarize_mode(all_runs[m])
        sm = summary[m]
        print(
            f"[{m:18s}] score={sm['mean_score']:.2f}+/-{sm['std_score']:.2f} "
            f"(95% CI [{sm['ci95_low']:.2f},{sm['ci95_high']:.2f}]) | "
            f"succ={sm['mean_success_rate']*100:5.1f}% | tok={sm['mean_total_tokens']:6.1f}",
            flush=True,
        )

    # Pairwise statistical tests vs CMAC_Full with Holm-Bonferroni correction
    cmac_scores = np.array(summary["CMAC_Full"]["scores_per_seed"])
    comp_modes = [m for m in modes_main if m not in ("CMAC_Full", "Oracle_Gate")]
    raw_p_welch = []
    comparisons = {}
    for m in comp_modes:
        other = np.array(summary[m]["scores_per_seed"])
        t_w, p_w = stats.ttest_ind(cmac_scores, other, equal_var=False)
        u_stat, p_u = stats.mannwhitneyu(cmac_scores, other, alternative="two-sided")
        p_perm = permutation_pvalue(cmac_scores, other)
        d_val = cohens_d(cmac_scores, other)
        rel_gain = ((cmac_scores.mean() - other.mean()) / other.mean()) * 100.0
        tok_red = (
            (summary[m]["mean_total_tokens"] - summary["CMAC_Full"]["mean_total_tokens"])
            / max(1e-9, summary[m]["mean_total_tokens"])
        ) * 100.0
        raw_p_welch.append(float(p_w))
        comparisons[m] = {
            "cohesion_gain_pct": float(rel_gain),
            "token_reduction_pct": float(tok_red),
            "welch_t": float(t_w),
            "welch_p": float(p_w),
            "mannwhitney_u": float(u_stat),
            "mannwhitney_p": float(p_u),
            "permutation_p": float(p_perm),
            "cohens_d": float(d_val),
        }

    holm_p = holm_bonferroni(raw_p_welch)
    for m, hp in zip(comp_modes, holm_p):
        comparisons[m]["holm_welch_p"] = float(hp)

    # Scaling sweep: K in {6, 12, 18} over 8 seeds
    scale_seeds = list(range(42, 50))
    scale_modes = ["Monolithic", "Monolithic_Gate", "Flat", "Flat_Gate", "CMAC_DirectorOnly", "CMAC_Full"]
    scale_tasks = []
    for k_val in (6, 12, 18):
        steps = 15000 if k_val == 6 else (20000 if k_val == 12 else 24000)
        for m in scale_modes:
            for s in scale_seeds:
                scale_tasks.append((m, s, k_val, steps, 1.5, 2.0, 0.6, 0.4, 0.15, 0.10, False))

    scaling_raw: Dict[int, Dict[str, List[dict]]] = {k_val: {m: [] for m in scale_modes} for k_val in (6, 12, 18)}
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        for res in ex.map(_worker_task, scale_tasks):
            scaling_raw[res["num_slots"]][res["mode"]].append(res)

    scaling_summary = {}
    for k_val in (6, 12, 18):
        scaling_summary[str(k_val)] = {}
        for m in scale_modes:
            scaling_summary[str(k_val)][m] = summarize_mode(scaling_raw[k_val][m])

    # Sensitivity sweeps (8 seeds each): lambda sweep and slip-rate sweep
    sweep_seeds = list(range(42, 50))
    lam_vals = [0.0, 0.5, 1.0, 2.0, 4.0]
    slip_vals = [0.0, 0.10, 0.20, 0.30]

    lam_tasks = [("CMAC_Full", s, 6, 15000, 1.5, lv, 0.6, 0.4, 0.15, 0.10, False) for lv in lam_vals for s in sweep_seeds]
    slip_tasks = [
        (m, s, 6, 15000, 1.5, 2.0, 0.6, 0.4, 0.15, sr, False)
        for sr in slip_vals
        for m in ("Monolithic_Gate", "Flat_Gate", "CMAC_Full")
        for s in sweep_seeds
    ]

    lam_runs: Dict[float, List[dict]] = {lv: [] for lv in lam_vals}
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        for res, task_args in zip(ex.map(_worker_task, lam_tasks), lam_tasks):
            lam_runs[task_args[5]].append(res)
    lambda_sweep = {str(lv): summarize_mode(lam_runs[lv]) for lv in lam_vals}

    slip_runs: Dict[float, Dict[str, List[dict]]] = {
        sr: {m: [] for m in ("Monolithic_Gate", "Flat_Gate", "CMAC_Full")} for sr in slip_vals
    }
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        for res, task_args in zip(ex.map(_worker_task, slip_tasks), slip_tasks):
            slip_runs[task_args[9]][res["mode"]].append(res)
    slip_sweep = {
        str(sr): {m: summarize_mode(slip_runs[sr][m]) for m in ("Monolithic_Gate", "Flat_Gate", "CMAC_Full")}
        for sr in slip_vals
    }

    summary["comparisons"] = comparisons
    out = {
        "seeds": seeds_main,
        "summary": summary,
        "runs": all_runs,
        "scaling": scaling_summary,
        "lambda_sweep": lambda_sweep,
        "slip_sweep": slip_sweep,
        "runtime_seconds": round(time.time() - t0, 2),
    }
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results_all.json"), "w") as f:
        json.dump(out, f, indent=2)

    variance_out = {
        "seeds": seeds_main,
        "CMAC_Full": summary["CMAC_Full"]["scores_per_seed"],
        "Flat_Gate": summary["Flat_Gate"]["scores_per_seed"],
        "Monolithic_Gate": summary["Monolithic_Gate"]["scores_per_seed"],
        "Flat": summary["Flat"]["scores_per_seed"],
        "Monolithic": summary["Monolithic"]["scores_per_seed"],
    }
    with open(os.path.join(here, "results_variance.json"), "w") as f:
        json.dump(variance_out, f, indent=4)

    cmac_epochs = all_runs["CMAC_Full"][0]["epoch_points"]
    cmac_coh_curve = np.mean([r["cohesion_curve"] for r in all_runs["CMAC_Full"]], axis=0)
    cmac_rej_curve = np.mean([r["rejection_curve"] for r in all_runs["CMAC_Full"]], axis=0)
    with open(os.path.join(here, "training_logs.txt"), "w") as f:
        for ep, coh, rej in zip(cmac_epochs[::2], cmac_coh_curve[::2], cmac_rej_curve[::2]):
            f.write(f"Step {ep:5d} - Rejection Rate: {rej*100:5.1f}% - Held-Out Cohesion: {coh*10:.2f}\n")
        f.write("\n--- REAL HELD-OUT SUMMARY (MEAN OVER 20 SEEDS) ---\n")
        for m in modes_main:
            s = summary[m]
            f.write(
                f"{m:18s}: Cohesion={s['mean_score']:.2f} +/- {s['std_score']:.2f} "
                f"(CI [{s['ci95_low']:.2f},{s['ci95_high']:.2f}]), "
                f"Tokens={s['mean_total_tokens']:.1f} (Dir={s['mean_director_tokens']:.1f}, Wrk={s['mean_worker_tokens']:.1f}), "
                f"Success={s['mean_success_rate']*100:.1f}%\n"
            )
        f.write("\n--- HOLM-CORRECTED COMPARISONS VS CMAC_Full ---\n")
        for m in comp_modes:
            c = comparisons[m]
            f.write(
                f"vs {m:18s}: gain={c['cohesion_gain_pct']:+6.2f}%, "
                f"welch_t={c['welch_t']:6.2f}, p_holm={c['holm_welch_p']:.2e}, "
                f"p_perm={c['permutation_p']:.4f}, d={c['cohens_d']:.2f}\n"
            )

    print(f"\nCompleted full 20-seed benchmark + sweeps in {out['runtime_seconds']}s.")


if __name__ == "__main__":
    main()

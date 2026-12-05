"""
Real LLM-in-the-loop multi-step Python module synthesis benchmark for CMAC.

Evaluates 5 prompt/context architectures using local Ollama (llama3.2:3b)
on 8 multi-function Python modules (6 x K=4, 2 x K=8; 40 real functional unit tests),
measuring real API token counts, unit-test pass rates, full-module success,
and regression overwrites of previously passing functions.
"""

import ast
import contextlib
import io
import json
import os
import re
import time
import urllib.request
from typing import Callable, Dict, List, Tuple


OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL_NAME = "llama3.2:3b"


def call_ollama(messages: List[dict], seed: int = 42) -> Tuple[str, int, int]:
    """Call local Ollama chat API and return (text, prompt_tokens, completion_tokens)."""
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.1, "seed": seed, "num_predict": 550},
    }
    last_err = None
    for attempt in range(2):
        try:
            req = urllib.request.Request(
                OLLAMA_URL,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data.get("message", {}).get("content", "")
            p_tok = int(data.get("prompt_eval_count", 0))
            c_tok = int(data.get("eval_count", 0))
            return text, p_tok, c_tok
        except Exception as exc:
            last_err = exc
            time.sleep(2)
    raise last_err


def extract_python_code(raw: str) -> str:
    """Extract Python code from fenced blocks (including unclosed fences) or raw text."""
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", raw, flags=re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    m_open = re.search(r"```(?:python)?\s*\n(.*)$", raw, flags=re.S | re.I)
    if m_open:
        return m_open.group(1).strip()
    lines = [
        ln for ln in raw.splitlines()
        if not ln.strip().startswith(("```", "Here", "Sure", "Note:", "Explanation"))
    ]
    return "\n".join(lines).strip()


def merge_module_code(current_src: str, candidate_src: str, target_fn: str) -> str:
    """
    Merge candidate Python code into current_src.
    If candidate defines multiple functions including target_fn and others, return candidate;
    if it defines only target_fn, splice/replace just target_fn inside current_src.
    """
    if not candidate_src.strip():
        return current_src
    try:
        cand_tree = ast.parse(candidate_src)
    except SyntaxError:
        # Preserve invalid syntax so syntactic verifier catches it honestly
        return candidate_src

    cand_defs = [n for n in cand_tree.body if isinstance(n, ast.FunctionDef)]
    if len(cand_defs) >= 2:
        return candidate_src

    if not current_src.strip():
        return candidate_src

    try:
        cur_tree = ast.parse(current_src)
    except SyntaxError:
        return candidate_src

    # Replace or append single function cleanly by AST source segment
    cur_lines = current_src.splitlines()
    new_fn_names = {d.name for d in cand_defs}
    kept_blocks = []
    for node in cur_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in new_fn_names:
            continue
        seg = ast.get_source_segment(current_src, node)
        if seg:
            kept_blocks.append(seg)
    if not kept_blocks and cur_lines:
        return candidate_src
    kept_blocks.append(candidate_src.strip())
    return "\n\n".join(kept_blocks)


def extract_interface_signatures(src: str) -> str:
    """Extract compact `def fn(args) -> ret` signature headers via AST (no bodies)."""
    if not src.strip():
        return "# (no verified functions yet)"
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return "# (syntax invalid)"
    sigs = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            args = [a.arg for a in node.args.args]
            ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
            sigs.append(f"def {node.name}({', '.join(args)}){ret}: ...")
    return "\n".join(sigs) if sigs else "# (no verified functions yet)"


def build_tasks() -> List[dict]:
    """Eight multi-function Python module synthesis tasks (6 x K=4 and 2 x K=8)."""
    def t_queue_tests() -> List[Tuple[str, Callable[[dict], bool]]]:
        return [
            ("create_queue", lambda ns: isinstance(ns["create_queue"](), list) and len(ns["create_queue"]()) == 0),
            ("enqueue", lambda ns: (q := ns["create_queue"](), ns["enqueue"](q, "a", 2), ns["enqueue"](q, "b", 5), len(q) == 2)[-1]),
            ("dequeue", lambda ns: (q := ns["create_queue"](), ns["enqueue"](q, "low", 1), ns["enqueue"](q, "high", 10), ns["dequeue"](q) == "high" and ns["dequeue"](q) == "low" and ns["dequeue"](q) is None)[-1]),
            ("pending_count", lambda ns: (q := ns["create_queue"](), ns["enqueue"](q, "x", 3), ns["pending_count"](q) == 1)[-1]),
        ]

    def t_interval_tests() -> List[Tuple[str, Callable[[dict], bool]]]:
        return [
            ("merge_intervals", lambda ns: ns["merge_intervals"]([[1, 3], [2, 6], [8, 10]]) == [[1, 6], [8, 10]]),
            ("has_overlap", lambda ns: ns["has_overlap"]([1, 4], [3, 6]) is True and ns["has_overlap"]([1, 2], [3, 4]) is False),
            ("total_covered", lambda ns: ns["total_covered"]([[1, 3], [2, 5], [7, 9]]) == 6),
            ("insert_interval", lambda ns: ns["insert_interval"]([[1, 3], [6, 9]], [2, 5]) == [[1, 5], [6, 9]]),
        ]

    def t_stats_tests() -> List[Tuple[str, Callable[[dict], bool]]]:
        return [
            ("safe_mean", lambda ns: abs(ns["safe_mean"]([2, 4, 6]) - 4.0) < 1e-6 and ns["safe_mean"]([]) == 0.0),
            ("median_val", lambda ns: ns["median_val"]([3, 1, 2]) == 2 and abs(ns["median_val"]([1, 2, 3, 4]) - 2.5) < 1e-6),
            ("variance_pop", lambda ns: abs(ns["variance_pop"]([2, 4, 4, 4, 5, 5, 7, 9]) - 4.0) < 1e-6),
            ("z_scores", lambda ns: len(ns["z_scores"]([2, 4, 6])) == 3 and abs(sum(ns["z_scores"]([2, 4, 6]))) < 1e-6),
        ]

    def t_kv_tests() -> List[Tuple[str, Callable[[dict], bool]]]:
        return [
            ("new_store", lambda ns: isinstance(ns["new_store"](), dict) and len(ns["new_store"]()) == 0),
            ("put_item", lambda ns: (s := ns["new_store"](), ns["put_item"](s, "k", 42, 10), "k" in s)[-1]),
            ("get_item", lambda ns: (s := ns["new_store"](), ns["put_item"](s, "k", 42, 10), ns["get_item"](s, "k", 5) == 42 and ns["get_item"](s, "k", 15) is None)[-1]),
            ("delete_expired", lambda ns: (s := ns["new_store"](), ns["put_item"](s, "a", 1, 5), ns["put_item"](s, "b", 2, 20), ns["delete_expired"](s, 10) == 1 and "a" not in s and "b" in s)[-1]),
        ]

    def t_graph_tests() -> List[Tuple[str, Callable[[dict], bool]]]:
        return [
            ("add_edge", lambda ns: (g := {}, ns["add_edge"](g, "A", "B"), "B" in g["A"])[-1]),
            ("neighbors", lambda ns: (g := {}, ns["add_edge"](g, "A", "B"), ns["neighbors"](g, "A") == ["B"] and ns["neighbors"](g, "Z") == [])[-1]),
            ("bfs_reachable", lambda ns: (g := {}, ns["add_edge"](g, "A", "B"), ns["add_edge"](g, "B", "C"), set(ns["bfs_reachable"](g, "A")) == {"A", "B", "C"})[-1]),
            ("shortest_hops", lambda ns: (g := {}, ns["add_edge"](g, "A", "B"), ns["add_edge"](g, "B", "C"), ns["shortest_hops"](g, "A", "C") == 2 and ns["shortest_hops"](g, "C", "A") == -1)[-1]),
        ]

    def t_index_tests() -> List[Tuple[str, Callable[[dict], bool]]]:
        return [
            ("tokenize_words", lambda ns: ns["tokenize_words"]("Hello, World! 123") == ["hello", "world", "123"]),
            ("build_index", lambda ns: "cat" in ns["build_index"]({1: "Cat sat", 2: "Dog ran"}) and 1 in ns["build_index"]({1: "Cat sat", 2: "Dog ran"})["cat"]),
            ("query_and", lambda ns: (idx := ns["build_index"]({1: "red car", 2: "red bike", 3: "blue car"}), sorted(ns["query_and"](idx, ["red", "car"])) == [1])[-1]),
            ("top_k_docs", lambda ns: (idx := ns["build_index"]({1: "a b", 2: "a b c", 3: "c"}), ns["top_k_docs"](idx, ["a", "b"], 1) == [1] or len(ns["top_k_docs"](idx, ["a", "b"], 1)) == 1)[-1]),
        ]

    def t_ledger_tests() -> List[Tuple[str, Callable[[dict], bool]]]:
        return [
            ("create_ledger", lambda ns: isinstance(ns["create_ledger"](), dict) and "items" in ns["create_ledger"]() and "orders" in ns["create_ledger"]()),
            ("add_sku", lambda ns: (l := ns["create_ledger"](), ns["add_sku"](l, "pen", 10, 2.5), ns["get_stock"](l, "pen") == 10)[-1]),
            ("get_stock", lambda ns: (l := ns["create_ledger"](), ns["add_sku"](l, "cup", 3, 5.0), ns["get_stock"](l, "cup") == 3 and ns["get_stock"](l, "none") == 0)[-1]),
            ("restock", lambda ns: (l := ns["create_ledger"](), ns["add_sku"](l, "pen", 4, 2.0), ns["restock"](l, "pen", 6) == 10 and ns["get_stock"](l, "pen") == 10)[-1]),
            ("apply_discount", lambda ns: abs(ns["apply_discount"](100.0, 15.0) - 85.0) < 1e-6),
            ("create_order", lambda ns: (l := ns["create_ledger"](), ns["add_sku"](l, "pen", 5, 4.0), abs(ns["create_order"](l, "pen", 2, 10.0) - 7.2) < 1e-6 and ns["get_stock"](l, "pen") == 3)[-1]),
            ("total_revenue", lambda ns: (l := ns["create_ledger"](), ns["add_sku"](l, "pen", 5, 4.0), ns["create_order"](l, "pen", 2, 0.0), abs(ns["total_revenue"](l) - 8.0) < 1e-6)[-1]),
            ("low_stock_skus", lambda ns: (l := ns["create_ledger"](), ns["add_sku"](l, "a", 2, 1.0), ns["add_sku"](l, "b", 8, 1.0), ns["low_stock_skus"](l, 3) == ["a"])[-1]),
        ]

    def t_workflow_tests() -> List[Tuple[str, Callable[[dict], bool]]]:
        return [
            ("new_dag", lambda ns: isinstance(ns["new_dag"](), dict)),
            ("add_node", lambda ns: (d := ns["new_dag"](), ns["add_node"](d, "A"), "A" in d)[-1]),
            ("add_dep", lambda ns: (d := ns["new_dag"](), ns["add_dep"](d, "A", "B"), "A" in d and "B" in d and "B" in d["A"])[-1]),
            ("indegrees", lambda ns: (d := ns["new_dag"](), ns["add_dep"](d, "A", "B"), ns["indegrees"](d)["A"] == 0 and ns["indegrees"](d)["B"] == 1)[-1]),
            ("roots", lambda ns: (d := ns["new_dag"](), ns["add_dep"](d, "A", "B"), ns["roots"](d) == ["A"])[-1]),
            ("can_run", lambda ns: (d := ns["new_dag"](), ns["add_dep"](d, "A", "B"), ns["can_run"](d, "B", set()) is False and ns["can_run"](d, "B", {"A"}) is True)[-1]),
            ("topo_order", lambda ns: (d := ns["new_dag"](), ns["add_dep"](d, "A", "B"), ns["add_dep"](d, "B", "C"), ns["topo_order"](d) == ["A", "B", "C"])[-1]),
            ("critical_depth", lambda ns: (d := ns["new_dag"](), ns["add_dep"](d, "A", "B"), ns["add_dep"](d, "B", "C"), ns["critical_depth"](d) == 3)[-1]),
        ]

    return [
        {
            "name": "task_queue",
            "subgoals": [
                ("create_queue", "def create_queue() -> list: return a new empty list representing a priority queue."),
                ("enqueue", "def enqueue(q: list, item: str, priority: int) -> None: append (priority, item) to q."),
                ("dequeue", "def dequeue(q: list): pop and return the item with highest priority (or None if empty)."),
                ("pending_count", "def pending_count(q: list) -> int: return number of items remaining in q."),
            ],
            "tests": t_queue_tests(),
        },
        {
            "name": "interval_ops",
            "subgoals": [
                ("has_overlap", "def has_overlap(a: list, b: list) -> bool: return True if closed intervals [a0,a1] and [b0,b1] overlap."),
                ("merge_intervals", "def merge_intervals(intervals: list) -> list: sort and merge overlapping [start, end] intervals."),
                ("total_covered", "def total_covered(intervals: list) -> int: return total integer span length after merging intervals."),
                ("insert_interval", "def insert_interval(intervals: list, new_iv: list) -> list: insert new_iv and return merged list."),
            ],
            "tests": t_interval_tests(),
        },
        {
            "name": "stats_utils",
            "subgoals": [
                ("safe_mean", "def safe_mean(nums: list) -> float: return arithmetic mean as float, or 0.0 if empty."),
                ("median_val", "def median_val(nums: list) -> float: return median of nums (average of two middle values if even)."),
                ("variance_pop", "def variance_pop(nums: list) -> float: return population variance using safe_mean, or 0.0 if empty."),
                ("z_scores", "def z_scores(nums: list) -> list: return [(x - mean)/std for x in nums], or zeros if std==0."),
            ],
            "tests": t_stats_tests(),
        },
        {
            "name": "kv_store",
            "subgoals": [
                ("new_store", "def new_store() -> dict: return an empty dict store."),
                ("put_item", "def put_item(store: dict, key: str, value, expires_at: int) -> None: store (value, expires_at) under key."),
                ("get_item", "def get_item(store: dict, key: str, now: int): return value if key exists and now < expires_at, else None."),
                ("delete_expired", "def delete_expired(store: dict, now: int) -> int: delete keys with now >= expires_at and return count deleted."),
            ],
            "tests": t_kv_tests(),
        },
        {
            "name": "graph_ops",
            "subgoals": [
                ("add_edge", "def add_edge(graph: dict, u: str, v: str) -> None: add directed edge u -> v to adjacency dict."),
                ("neighbors", "def neighbors(graph: dict, u: str) -> list: return list of neighbors of u, or [] if absent."),
                ("bfs_reachable", "def bfs_reachable(graph: dict, start: str) -> list: return list of all nodes reachable from start (including start)."),
                ("shortest_hops", "def shortest_hops(graph: dict, start: str, goal: str) -> int: return min edges from start to goal via BFS, or -1 if unreachable."),
            ],
            "tests": t_graph_tests(),
        },
        {
            "name": "text_index",
            "k": 4,
            "subgoals": [
                ("tokenize_words", "def tokenize_words(text: str) -> list: lowercase alphanumeric tokens using re.findall(r'[a-z0-9]+', text.lower())."),
                ("build_index", "def build_index(docs: dict) -> dict: map each word to sorted list of doc_ids containing it (uses tokenize_words)."),
                ("query_and", "def query_and(index: dict, terms: list) -> list: return sorted doc_ids containing ALL terms."),
                ("top_k_docs", "def top_k_docs(index: dict, terms: list, k: int) -> list: return up to k doc_ids ranked by matching term count descending."),
            ],
            "tests": t_index_tests(),
        },
        {
            "name": "order_ledger",
            "k": 8,
            "subgoals": [
                ("create_ledger", "def create_ledger() -> dict: return {'items': {}, 'orders': []}."),
                ("add_sku", "def add_sku(ledger: dict, sku: str, qty: int, price: float) -> None: set ledger['items'][sku] = {'qty': qty, 'price': float(price)}."),
                ("get_stock", "def get_stock(ledger: dict, sku: str) -> int: return current qty of sku in ledger['items'] or 0 if missing."),
                ("restock", "def restock(ledger: dict, sku: str, delta: int) -> int: increment sku qty by delta and return new qty."),
                ("apply_discount", "def apply_discount(amount: float, pct: float) -> float: return amount * (1.0 - pct / 100.0)."),
                ("create_order", "def create_order(ledger: dict, sku: str, qty: int, discount_pct: float) -> float: deduct qty via stock check, compute cost via apply_discount(qty*price, discount_pct), append cost to ledger['orders'], return cost (or 0.0 if insufficient)."),
                ("total_revenue", "def total_revenue(ledger: dict) -> float: return sum of ledger['orders']."),
                ("low_stock_skus", "def low_stock_skus(ledger: dict, threshold: int) -> list: return sorted list of skus with get_stock(ledger, sku) <= threshold."),
            ],
            "tests": t_ledger_tests(),
        },
        {
            "name": "workflow_dag",
            "k": 8,
            "subgoals": [
                ("new_dag", "def new_dag() -> dict: return an empty adjacency dict mapping node -> sorted list of child nodes."),
                ("add_node", "def add_node(dag: dict, node: str) -> None: ensure node exists as key in dag with [] if absent."),
                ("add_dep", "def add_dep(dag: dict, parent: str, child: str) -> None: add nodes parent & child via add_node and append child to dag[parent] if not present."),
                ("indegrees", "def indegrees(dag: dict) -> dict: return {node: indegree} for every node in dag."),
                ("roots", "def roots(dag: dict) -> list: return sorted list of nodes with indegree 0 using indegrees(dag)."),
                ("can_run", "def can_run(dag: dict, node: str, completed: set) -> bool: return True iff all parents of node in dag are in completed."),
                ("topo_order", "def topo_order(dag: dict) -> list: return topological list of all nodes (Kahn's algorithm using indegrees)."),
                ("critical_depth", "def critical_depth(dag: dict) -> int: return length (number of nodes) of longest directed path in dag (0 if empty)."),
            ],
            "tests": t_workflow_tests(),
        },
    ]


def evaluate_module(src: str, tests: List[Tuple[str, Callable[[dict], bool]]]) -> Tuple[bool, Dict[str, bool]]:
    """Compile and execute functional unit tests safely in an isolated namespace."""
    try:
        ast.parse(src)
    except SyntaxError:
        return False, {name: False for name, _ in tests}

    ns: dict = {"re": re}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(src, "<canvas>", "exec"), ns)
    except Exception:
        return True, {name: False for name, _ in tests}

    results = {}
    for name, fn in tests:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                results[name] = bool(fn(ns))
        except Exception:
            results[name] = False
    return True, results


def run_llm_architecture(arch: str, task: dict, max_steps: int = 6) -> dict:
    """Run one architecture on one multi-function Python synthesis task."""
    subgoals = task["subgoals"]
    tests = task["tests"]
    full_spec = "\n".join(f"- {desc}" for _, desc in subgoals)

    canvas_src = "import re\n"
    prev_pass: Dict[str, bool] = {name: False for name, _ in tests}
    total_prompt_tok = 0
    total_comp_tok = 0
    regressions = 0
    syntax_failures = 0
    rollbacks = 0

    sys_msg = {
        "role": "system",
        "content": (
            "You are a concise Python engineer. Output ONLY valid Python code inside a single "
            "```python ... ``` block. Do not include tests or explanations."
        ),
    }
    history: List[dict] = []

    for step in range(max_steps):
        _, cur_status = evaluate_module(canvas_src, tests)
        incomplete = [(fn, desc) for fn, desc in subgoals if not cur_status.get(fn, False)]
        if not incomplete:
            break

        if arch in ("Monolithic", "SlidingWindow"):
            fn_name, fn_desc = incomplete[0]
            user_prompt = (
                f"Module '{task['name']}' full specification:\n{full_spec}\n\n"
                f"Step {step+1}/{max_steps}: Implement/fix `{fn_name}` ({fn_desc}) and return the complete Python module "
                f"preserving all previously implemented functions."
            )
            if arch == "Monolithic":
                msgs = [sys_msg] + history + [{"role": "user", "content": user_prompt}]
            else:
                # Sliding window retains spec + only last 2 turns (4 messages)
                msgs = [sys_msg] + history[-4:] + [{"role": "user", "content": user_prompt}]
        elif arch == "Flat_Gate":
            fn_name = incomplete[0][0]
            user_prompt = (
                f"Module '{task['name']}' full specification:\n{full_spec}\n\n"
                f"Current verified module code:\n```python\n{canvas_src}\n```\n"
                f"Missing/failing functions: {[x[0] for x in incomplete]}.\n"
                f"Output the complete updated Python module."
            )
            msgs = [sys_msg, {"role": "user", "content": user_prompt}]
        elif arch == "CMAC_Sig":
            # CMAC+Sig: Director routes active sub-goal g_i + compact AST interface summary + local verified fn (if any)
            fn_name, fn_desc = incomplete[0]
            iface = extract_interface_signatures(canvas_src)
            user_prompt = (
                f"Module interface signatures (read-only contract):\n```python\n{iface}\n```\n"
                f"Active sub-goal: implement ONLY `{fn_desc}`.\n"
                f"Reuse helper signatures above where applicable. Output ONLY `def {fn_name}(...): ...`."
            )
            msgs = [sys_msg, {"role": "user", "content": user_prompt}]
        else:
            # CMAC: Director routes ONLY next incomplete sub-goal g_i; stateless Worker sees current canvas + g_i
            fn_name, fn_desc = incomplete[0]
            user_prompt = (
                f"Current verified module code:\n```python\n{canvas_src}\n```\n"
                f"Active sub-goal: implement ONLY `{fn_desc}`.\n"
                f"Output ONLY the Python function `def {fn_name}(...): ...` (do not alter other functions)."
            )
            msgs = [sys_msg, {"role": "user", "content": user_prompt}]

        raw_resp, p_tok, c_tok = call_ollama(msgs, seed=42 + step)
        total_prompt_tok += p_tok
        total_comp_tok += c_tok

        cand_code = extract_python_code(raw_resp)
        cand_src = merge_module_code(canvas_src, cand_code, fn_name)
        syn_ok, new_status = evaluate_module(cand_src, tests)

        if not syn_ok:
            syntax_failures += 1

        regressed = [k for k, was_ok in prev_pass.items() if was_ok and not new_status.get(k, False)]
        if regressed:
            regressions += len(regressed)

        use_gate = arch in ("Flat_Gate", "CMAC", "CMAC_Sig")
        if use_gate and (not syn_ok or regressed):
            rollbacks += 1
            # Keep canvas_src unchanged (rollback)
        else:
            canvas_src = cand_src
            prev_pass = new_status

        if arch in ("Monolithic", "SlidingWindow"):
            history.append({"role": "user", "content": user_prompt})
            fail_names = [k for k, ok in new_status.items() if not ok]
            feedback = "SyntaxError" if not syn_ok else f"Tests passing: {sum(new_status.values())}/{len(tests)}; failing: {fail_names}"
            history.append({"role": "assistant", "content": f"```python\n{cand_code}\n```\n# Check: {feedback}"})

    _, final_status = evaluate_module(canvas_src, tests)
    passed = sum(1 for v in final_status.values() if v)
    total_tests = len(tests)
    return {
        "task": task["name"],
        "arch": arch,
        "tests_passed": passed,
        "tests_total": total_tests,
        "pass_rate": passed / total_tests,
        "full_module_pass": 1.0 if passed == total_tests else 0.0,
        "prompt_tokens": total_prompt_tok,
        "completion_tokens": total_comp_tok,
        "total_tokens": total_prompt_tok + total_comp_tok,
        "regressions": regressions,
        "syntax_failures": syntax_failures,
        "rollbacks": rollbacks,
    }


def main() -> None:
    t0 = time.time()
    here = os.path.dirname(os.path.abspath(__file__))
    ckpt_path = os.path.join(here, "results_llm_ckpt.json")
    tasks = build_tasks()
    archs = ["Monolithic", "SlidingWindow", "Flat_Gate", "CMAC", "CMAC_Sig"]

    results = {a: [] for a in archs}
    done_keys = set()
    if os.path.exists(ckpt_path):
        try:
            with open(ckpt_path, "r") as f:
                saved = json.load(f)
            for a in archs:
                for r in saved.get(a, []):
                    results[a].append(r)
                    done_keys.add((a, r["task"]))
            print(f"Resumed {len(done_keys)} completed runs from {ckpt_path}.", flush=True)
        except Exception:
            results = {a: [] for a in archs}
            done_keys = set()

    print(f"Running real Ollama ({MODEL_NAME}) synthesis benchmark across {len(tasks)} modules (40 unit tests)...", flush=True)
    for a in archs:
        for task in tasks:
            if (a, task["name"]) in done_keys:
                continue
            steps = 9 if len(task["subgoals"]) >= 8 else 5
            res = run_llm_architecture(a, task, max_steps=steps)
            res["k"] = len(task["subgoals"])
            results[a].append(res)
            with open(ckpt_path, "w") as f:
                json.dump(results, f, indent=2)
            print(
                f"[{a:14s}] {task['name']:13s} (K={res['k']}) | pass={res['tests_passed']}/{res['tests_total']} "
                f"| tok={res['total_tokens']:5d} | reg={res['regressions']} | rb={res['rollbacks']}",
                flush=True,
            )

    def agg(rows: List[dict]) -> dict:
        return {
            "mean_pass_rate": sum(r["pass_rate"] for r in rows) / len(rows),
            "full_module_success_rate": sum(r["full_module_pass"] for r in rows) / len(rows),
            "mean_prompt_tokens": sum(r["prompt_tokens"] for r in rows) / len(rows),
            "mean_completion_tokens": sum(r["completion_tokens"] for r in rows) / len(rows),
            "mean_total_tokens": sum(r["total_tokens"] for r in rows) / len(rows),
            "total_regressions": sum(r["regressions"] for r in rows),
            "total_syntax_failures": sum(r["syntax_failures"] for r in rows),
            "total_rollbacks": sum(r["rollbacks"] for r in rows),
            "total_tests_passed": sum(r["tests_passed"] for r in rows),
            "total_tests_count": sum(r["tests_total"] for r in rows),
        }

    summary = {a: agg(results[a]) for a in archs}
    summary_by_k = {
        "k4": {a: agg([r for r in results[a] if r["k"] == 4]) for a in archs},
        "k8": {a: agg([r for r in results[a] if r["k"] == 8]) for a in archs},
    }

    out = {"model": MODEL_NAME, "summary": summary, "summary_by_k": summary_by_k, "runs": results, "runtime_seconds": round(time.time() - t0, 2)}
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results_llm.json"), "w") as f:
        json.dump(out, f, indent=2)

    print("\n--- REAL OLLAMA LLM SYNTHESIS SUMMARY ---")
    for a in archs:
        s = summary[a]
        print(
            f"{a:14s}: test_pass={s['mean_pass_rate']*100:5.1f}% | "
            f"full_mod={s['full_module_success_rate']*100:5.1f}% | "
            f"tokens={s['mean_total_tokens']:6.1f} | regressions={s['total_regressions']}"
        )


if __name__ == "__main__":
    main()

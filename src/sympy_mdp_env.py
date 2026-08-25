import sympy as sp
import random
import numpy as np
from typing import Optional, Tuple, List

class TaylorSwimmingSheetMDP:
    """MDP where state = sympy expression, actions = 15 discrete SymPy operations.
    Uses simplified tractable symbolics to avoid nested transcendental blowup.
    """

    SYMPY_OPS = [
        "expand", "simplify", "factor", "trigsimp",
        "expand_trig", "collect", "apart", "together",
        "cancel", "powsimp", "combsimp",
        "logcombine", "separatevars",
        "factor_terms", "nsimplify"
    ]

    def __init__(self, max_steps: int = 15, seed: Optional[int] = None):
        self.max_steps = max_steps
        self.rng = random.Random(seed)
        self.x, self.y, self.t, self.k, self.w, self.h0 = sp.symbols('x y t k w h0', real=True)
        self.A, self.B = sp.symbols('A B')
        self.reset()

    def _build_start_expr(self):
        """Start: boundary condition equation with linearized terms."""
        v_expr = self.A * self.k * sp.cosh(self.k * self.y) * sp.cos(self.k * self.x - self.w * self.t) + \
                 self.B * self.k * sp.sinh(self.k * self.y) * sp.sin(self.k * self.x - self.w * self.t)
        dh_dt = -self.w * self.h0 * sp.cos(self.k * self.x - self.w * self.t)
        h_lin = self.h0 * sp.sin(self.k * self.x - self.w * self.t)
        v_at_h = v_expr.subs(self.y, 0) + sp.diff(v_expr, self.y).subs(self.y, 0) * h_lin
        return sp.Eq(v_at_h, dh_dt)

    def _build_target_expr(self):
        return -self.w * self.h0 / (self.k * sp.cosh(self.k * self.h0))

    def reset(self):
        self.start_expr = self._build_start_expr()
        self.state = self.start_expr
        self.target = self._build_target_expr()
        self.steps = 0
        self.trajectory = [self.state]
        self.done = False
        self._prev_error = self._compute_error_loss(self.state)
        return self.state

    def get_valid_actions(self):
        return list(range(len(self.SYMPY_OPS)))

    def step(self, action_idx: int):
        if self.done:
            return self.state, 0.0, True, {}
        op_name = self.SYMPY_OPS[action_idx]
        self.steps += 1
        try:
            new_state = self._apply_op(self.state, op_name)
        except Exception:
            new_state = self.state
        self.state = new_state
        self.trajectory.append(self.state)
        reward = self._compute_reward(self.state)
        if self.steps >= self.max_steps:
            self.done = True
        info = {
            "op": op_name,
            "steps": self.steps,
            "max_steps": self.max_steps,
            "error_loss": float(self._compute_error_loss(self.state)),
            "reachable": self._check_reachable(self.state),
        }
        return self.state, reward, self.done, info

    def _apply_op(self, expr, op_name):
        if isinstance(expr, sp.Eq):
            lhs, rhs = expr.lhs, expr.rhs
        else:
            lhs, rhs = expr, None
        ops = {
            "expand": lambda: sp.Eq(sp.expand(lhs), sp.expand(rhs)) if rhs is not None else sp.expand(lhs),
            "simplify": lambda: sp.Eq(sp.simplify(lhs), sp.simplify(rhs)) if rhs is not None else sp.simplify(lhs),
            "factor": lambda: sp.Eq(sp.factor(lhs), sp.factor(rhs)) if rhs is not None else sp.factor(lhs),
            "trigsimp": lambda: sp.Eq(sp.trigsimp(lhs), sp.trigsimp(rhs)) if rhs is not None else sp.trigsimp(lhs),
            "expand_trig": lambda: sp.Eq(sp.expand_trig(lhs), sp.expand_trig(rhs)) if rhs is not None else sp.expand_trig(lhs),
            "collect": lambda: sp.Eq(sp.collect(lhs, self.k), sp.collect(rhs, self.k)) if rhs is not None else sp.collect(lhs, self.k),
            "apart": lambda: sp.Eq(sp.apart(lhs), sp.apart(rhs)) if rhs is not None else sp.apart(lhs),
            "together": lambda: sp.Eq(sp.together(lhs), sp.together(rhs)) if rhs is not None else sp.together(lhs),
            "cancel": lambda: sp.Eq(sp.cancel(lhs), sp.cancel(rhs)) if rhs is not None else sp.cancel(lhs),
            "powsimp": lambda: sp.Eq(sp.powsimp(lhs), sp.powsimp(rhs)) if rhs is not None else sp.powsimp(lhs),
            "combsimp": lambda: sp.Eq(sp.combsimp(lhs), sp.combsimp(rhs)) if rhs is not None else sp.combsimp(lhs),
            "logcombine": lambda: sp.Eq(sp.logcombine(lhs), sp.logcombine(rhs)) if rhs is not None else sp.logcombine(lhs),
            "separatevars": lambda: sp.Eq(sp.separatevars(lhs), sp.separatevars(rhs)) if rhs is not None else sp.separatevars(lhs),
            "factor_terms": lambda: sp.Eq(sp.factor_terms(lhs), sp.factor_terms(rhs)) if rhs is not None else sp.factor_terms(lhs),
            "nsimplify": lambda: sp.Eq(sp.nsimplify(lhs), sp.nsimplify(rhs)) if rhs is not None else sp.nsimplify(lhs),
        }
        if op_name in ops:
            return ops[op_name]()
        return expr

    def _compute_error_loss(self, expr):
        try:
            if isinstance(expr, sp.Eq):
                val = sp.Abs(sp.simplify(expr.lhs - expr.rhs))
            else:
                val = sp.Abs(sp.simplify(expr - self.target))
            subs_dict = {self.x: 0.5, self.y: 0.3, self.t: 0.1, self.k: 1.0, self.w: 1.0, self.h0: 0.1, self.A: 1.0, self.B: 1.0}
            return float(sp.N(val.subs(subs_dict)))
        except Exception:
            return 10.0

    def _is_target_reached(self, expr):
        error = self._compute_error_loss(expr)
        return error < 1e-3

    def _compute_reward(self, expr):
        err = self._compute_error_loss(expr)
        if err < 1e-3:
            self.done = True
            return 100.0
        prev_err = getattr(self, '_prev_error', 10.0)
        self._prev_error = err
        improvement = prev_err - err
        reward = 0.0
        if improvement > 0:
            reward = improvement * 2.0
        elif improvement < 0:
            reward = improvement * 1.0
        step_penalty = -0.1 * self.steps
        ops_penalty = -0.05 * float(str(expr).count('('))
        return float(reward + step_penalty + ops_penalty)

    def _check_reachable(self, expr):
        try:
            return self._compute_error_loss(expr) < 100
        except Exception:
            return False

    def compute_optimal_actions(self):
        return self._a_star_search(self.start_expr, self.target, max_depth=self.max_steps)

    def _a_star_search(self, start, target, max_depth=15):
        from heapq import heappush, heappop
        import itertools
        counter = itertools.count()
        open_set = []
        heappush(open_set, (0.0, next(counter), str(start)[:100], start, []))
        visited = set()
        while open_set:
            f, _, key_str, current, path = heappop(open_set)
            depth = len(path)
            if depth > max_depth:
                continue
            if key_str in visited:
                continue
            visited.add(key_str)
            error = self._compute_error_loss(current)
            if error < 1e-3:
                return path
            if depth >= max_depth:
                continue
            for op_name in self.SYMPY_OPS:
                try:
                    next_state = self._apply_op(current, op_name)
                    nk = str(next_state)[:100]
                    if nk in visited:
                        continue
                    h = self._compute_error_loss(next_state)
                    heappush(open_set, (h + depth + 1, next(counter), nk, next_state, path + [op_name]))
                except Exception:
                    continue
        return []

    def render(self):
        return f"Step {self.steps}/{self.max_steps}: {sp.pretty(self.state)}"

    def state_to_str(self):
        return str(self.state)

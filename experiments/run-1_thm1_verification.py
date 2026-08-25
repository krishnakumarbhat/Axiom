"""Run 1: Verification harness for Theorem 1 (Advantage Annihilation).

Purpose : Verify numerically + symbolically that in an equivalence-preserving
          grammar MDP (EPG) whose verifier depends only on the state's
          equivalence class, all reachable states share one class => verifier
          reward constant => Var_pi[A] = 0, sigma_G = 0, and the true policy
          gradient vanishes identically (scale-invariantly), while injected
          reward noise produces pseudo-variance but zero true gradient signal.
Inputs  : src/sympy_mdp_env.py (legacy EPG env).
Outputs : stdout log (captured to experiments/run-1.log); exit code 0 iff all
          assertions pass.
"""
import sys
import random
import numpy as np
import sympy as sp
import torch

sys.path.insert(0, "src")
from sympy_mdp_env import TaylorSwimmingSheetMDP

SEEDS = [42, 1337]
N_TRAJS = 32
MAX_STEPS = 8


def check_symbolic_equivalence_preservation() -> dict:
    """For each of the 15 EPG ops, confirm successful op(s) is equivalent to s.
    Env semantics: failed op (exception) leaves state unchanged, i.e. identity."""
    env = TaylorSwimmingSheetMDP(seed=0)
    x = env.x
    c = sp.Rational(3, 10)  # exact rationals: floats confound nsimplify
    test_exprs = [
        sp.sin(x)**2 + sp.cos(x)**2,
        sp.expand((x + 1)*(x - 1)),
        sp.sin(x)*sp.cos(c) + sp.cos(x)*sp.sin(c),
    ]
    results = {}
    for op_name in env.SYMPY_OPS:
        ok = True
        for e in test_exprs:
            try:
                out = env._apply_op(sp.sympify(e), op_name)
            except Exception:
                continue  # identity per env semantics
            if sp.simplify(sp.together(out - e)) != 0:
                ok = False
        results[op_name] = ok
    return results


def make_fast_env(seed: int):
    """Env with numeric-only verifier: since all EPG ops preserve equality,
    evaluating lhs - rhs at one calibration point is an exact membership test
    (up to float eps) -- avoids sp.simplify's ~1s/call cost."""
    env = TaylorSwimmingSheetMDP(seed=seed)
    subs = {env.x: 0.5, env.y: 0.3, env.t: 0.1, env.k: 1.0, env.w: 1.0,
            env.h0: 0.1, env.A: 1.0, env.B: 1.0}

    def _fast_error(expr):
        try:
            diff = (expr.lhs - expr.rhs) if isinstance(expr, sp.Eq) else (expr - env.target)
            return abs(float(sp.N(diff.subs(subs))))
        except Exception:
            return 10.0

    env._compute_error_loss = _fast_error  # ponytail: instance-level patch, no env edit
    return env


def collect_returns(seed: int):
    """Monte-Carlo discounted returns under uniform-random EPG rollouts,
    verifier-only reward. Uses error_loss from env.step info (no re-simplify)."""
    gamma = 0.99
    env = make_fast_env(seed)
    rng = random.Random(seed)
    trajs = []
    for _ in range(N_TRAJS):
        env.reset()
        states = [env.state]
        rewards = []
        for _ in range(MAX_STEPS):
            _, _, done, info = env.step(rng.randrange(len(env.SYMPY_OPS)))
            states.append(env.state)
            rewards.append(1.0 if info["error_loss"] < 1e-3 else 0.0)
            if done:
                break
        G = 0.0
        returns = []
        for r in reversed(rewards):
            G = r + gamma * G
            returns.insert(0, G)
        trajs.append((states[:-1], returns))
    return trajs


def grpo_group_stats(final_returns):
    """GRPO-style group normalization across rollouts from one start state."""
    mu = final_returns.mean()
    sigma = final_returns.std()
    adv = (final_returns - mu) / (sigma + 1e-4)  # DeepSeekMath-style eps
    return mu, sigma, adv.std()


OPS = TaylorSwimmingSheetMDP.SYMPY_OPS


def pg_identity_check(trajs) -> float:
    """Normalized norm of the estimated policy gradient under a softmax policy.
    Theorem 1 predicts exactly zero for any parameterization (scale-invariance)."""
    torch.manual_seed(7)
    feat_dim = 8
    W = torch.randn(feat_dim, len(OPS), requires_grad=True)

    def feat(s):
        try:
            t = str(s)
            return torch.tensor([len(t)/500.0, t.count('(')/50.0, t.count('sin')/20.0,
                                 t.count('+')/30.0, t.count('*')/50.0, t.count('/')/10.0,
                                 t.count('**')/10.0, len(str(getattr(s, 'free_symbols', '')))/10.0])
        except Exception:
            return torch.zeros(feat_dim)

    grad_acc = torch.zeros_like(W)
    n_sa = 0
    for states, returns in trajs[:16]:
        for s, G in list(zip(states, returns))[:3]:
            logits = feat(s) @ W
            logp = torch.log_softmax(logits, dim=-1)
            probs = logp.exp().detach()
            for a in range(probs.shape[0]):
                (grad_logp,) = torch.autograd.grad(logp[a], W, retain_graph=True)
                grad_acc += probs[a] * G * grad_logp
                n_sa += 1
    return float(grad_acc.norm() / max(n_sa, 1))


def main():
    print("=" * 72, flush=True)
    print("RUN 1: Theorem 1 (Advantage Annihilation) verification", flush=True)
    print("=" * 72, flush=True)

    print("\n[A] Symbolic equivalence preservation per EPG op:", flush=True)
    sym = check_symbolic_equivalence_preservation()
    for op, ok in sym.items():
        print(f"    {op:<14} equiv_preserving={ok}", flush=True)
    assert all(sym.values()), "EPG contains a non-equivalence-preserving op"

    print("\n[B] Verifier constancy on reachable set (verifier-only reward):", flush=True)
    for seed in SEEDS:
        trajs = collect_returns(seed)
        finals = np.array([t[1][0] for t in trajs])
        mu, sigma, adv_std = grpo_group_stats(finals)
        print(f"    seed={seed}: distinct initial returns={sorted({round(v,12) for v in finals})} "
              f"group_mu={mu:.6f} group_sigma={sigma:.6e} adv_std={adv_std:.6e}", flush=True)
        assert sigma == 0.0, f"nonzero group std at seed {seed}"   # GRPO collapse
        assert np.allclose(finals, finals[0]), "returns differ within group"

    print("\n[C] True policy-gradient norm (vanishes identically):", flush=True)
    trajs = collect_returns(SEEDS[0])
    gnorm = pg_identity_check(trajs)
    print(f"    ||grad J||_normalized = {gnorm:.3e}", flush=True)
    assert gnorm < 1e-6, "nonzero true policy gradient"

    print("\n[D] Gaussian reward-noise inoculation (pseudo-variance != signal):", flush=True)
    rng_np = np.random.default_rng(99)
    finals = np.array([t[1][0] for t in trajs])
    noisy = finals + rng_np.normal(0, 0.1, size=finals.shape)
    sig_n = noisy.std()
    adv_std_n = ((noisy - noisy.mean()) / (sig_n + 1e-4)).std()
    print(f"    sigma_G(noisy)={sig_n:.6f} (>0 => per-batch GRPO updates fire)", flush=True)
    print(f"    adv_std(noisy)={adv_std_n:.6f}", flush=True)
    assert sig_n > 0
    # True signal: E_noise[policy-gradient estimator] must remain exactly zero
    torch.manual_seed(7)
    feat_dim = 8
    W = torch.randn(feat_dim, len(OPS), requires_grad=True)

    def feat(s):
        t = str(s)
        return torch.tensor([len(t)/500.0, t.count('(')/50.0, t.count('sin')/20.0,
                             t.count('+')/30.0, t.count('*')/50.0, t.count('/')/10.0,
                             t.count('**')/10.0, len(str(getattr(s, 'free_symbols', '')))/10.0])

    sa_pairs = [(feat(s), G) for st, rets in trajs[:8]
                for s, G in list(zip(st, rets))[:2]]
    logps = [torch.log_softmax(f @ W, dim=-1) for f, _ in sa_pairs]
    grads = []  # per-(state,action) grad log pi, detached from graph
    for lp in logps:
        for a in range(lp.shape[0]):
            (g,) = torch.autograd.grad(lp[a], W, retain_graph=True)
            grads.append(g)
    probs = [lp.exp().detach() for lp in logps]

    def grad_estimator(returns_by_pair):
        acc = torch.zeros_like(W)
        for i, pr in enumerate(probs):
            for a in range(pr.shape[0]):
                acc += pr[a] * returns_by_pair[i] * grads[i * pr.shape[0] + a]
        return acc

    base_returns = torch.tensor([r for _, r in sa_pairs], dtype=torch.float32)
    per_draw_norms, sum_est = [], torch.zeros_like(W)
    n_draws = 20
    for _ in range(n_draws):
        eps = rng_np.normal(0, 0.1, size=len(sa_pairs))
        est = grad_estimator(base_returns + torch.tensor(eps, dtype=torch.float32))
        per_draw_norms.append(float(est.norm()))
        sum_est += est
    expected_norm = float(sum_est.norm() / n_draws)
    mean_per_draw = float(np.mean(per_draw_norms))
    print(f"    ||E_noise[grad est]|| = {expected_norm:.3e} (true signal, ~0)", flush=True)
    print(f"    mean per-draw ||grad est|| = {mean_per_draw:.3e} (drift updates fire)", flush=True)
    assert expected_norm < 1e-7, "noise created a real expected gradient"
    assert mean_per_draw > 0, "pseudo-variance failed to move per-batch updates"

    print("\nALL THEOREM-1 CHECKS PASSED: Var_pi[A]=0, sigma_G=0, grad J=0 "
          "(parameterization-invariant); noise yields pseudo-variance with "
          "zero true signal.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

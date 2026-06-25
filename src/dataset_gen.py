import json
import random
import sympy as sp
import time
from pathlib import Path
from typing import List, Dict, Optional
from datasets import load_dataset
from src.sympy_mdp_env import TaylorSwimmingSheetMDP

class CurriculumDatasetGenerator:

    HYDRO_STEPS = [
        "Step 1: Define variables x, y, t, k, w, h0, A, B",
        "Step 2: Linearize boundary condition at y=0",
        "Step 3: Expand the equation using expand()",
        "Step 4: Simplify using trigsimp()",
        "Step 5: Apply factor() to isolate terms",
        "Step 6: Collect terms by k",
        "Step 7: Use together() to combine fractions",
        "Step 8: Cancel common factors",
        "Step 9: Separate variables",
        "Step 10: Solve for coefficient A",
        "Step 11: Solve for coefficient B",
        "Step 12: Substitute A back",
        "Step 13: Simplify final expression",
        "Step 14: Evaluate amplitude",
        "Step 15: Final swimming sheet solution"
    ]

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        self.mdp = TaylorSwimmingSheetMDP(seed=seed)

    def generate_hydrodynamics_curriculum(self, n_samples: int = 1000) -> List[Dict]:
        samples = []
        for step_idx in range(1, 16):
            for _ in range(n_samples // 15):
                coeff = round(self.rng.uniform(0.5, 2.0), 3)
                prompt = f"Taylor swimming sheet derivation.\n{self.HYDRO_STEPS[step_idx - 1]}\ncoeff={coeff}\n\nShow the expression:"
                target = self._get_target_for_step(step_idx)
                samples.append({
                    "prompt": prompt,
                    "target": target,
                    "step": step_idx,
                    "domain": "hydrodynamics",
                })
        return samples

    def _get_target_for_step(self, step_idx: int) -> str:
        targets = {
            1: "Variables: x, y, t, k, w, h0, A, B",
            2: "A*k*cos(k*x - t*w) + B*h0*k**2*sin(k*x - t*w)**2 = -h0*w*cos(k*x - t*w)",
            3: "A*k*cos(k*x - t*w) + B*h0*k**2*sin(k*x - t*w)**2 + h0*w*cos(k*x - t*w) = 0",
            4: "A*k*cos(k*x - t*w) + h0*w*cos(k*x - t*w) + B*h0*k**2*(1 - cos(2*k*x - 2*t*w))/2 = 0",
            5: "cos(k*x - t*w)*(A*k + h0*w) + B*h0*k**2*(1 - cos(2*k*x - 2*t*w))/2 = 0",
            6: "cos(k*x - t*w)*(A*k + h0*w) + B*h0*k**2/2 - B*h0*k**2*cos(2*k*x - 2*t*w)/2 = 0",
            7: "Separate frequencies: (A*k + h0*w) = 0 and B*h0*k**2/2 = 0",
            8: "A = -h0*w/k",
            9: "B = 0",
            10: "phi = A*sinh(k*y)*cos(k*x - w*t) + B*cosh(k*y)*sin(k*x - w*t)",
            11: "phi = -h0*w/k * sinh(k*y) * cos(k*x - w*t)",
            12: "phi = -h0*w*sinh(k*y)*cos(k*x - w*t)/k",
            13: "Final swimming sheet stream function",
            14: "phi = -(h0*w/k)*sinh(k*y)*cos(k*x - w*t)",
            15: "phi = -(h0*w/k)*sinh(k*y)*cos(k*x - w*t)",
        }
        return targets.get(step_idx, "")

    def generate_random_step_data(self, n_samples: int = 100) -> List[Dict]:
        samples = []
        for _ in range(n_samples):
            self.mdp.reset()
            steps = self.rng.randint(1, 3)
            last_action = 0
            for _ in range(steps):
                valid = self.mdp.get_valid_actions()
                last_action = self.rng.choice(valid)
                self.mdp.step(last_action)
            samples.append({
                "prompt": f"Current: {self.mdp.state_to_str()}\nNext SymPy operation?",
                "target": self.mdp.SYMPY_OPS[last_action],
                "domain": "random_exploration",
                "expression": self.mdp.state_to_str(),
            })
        return samples

    def generate_sympy_syntax_data(self, n_samples: int = 100) -> List[Dict]:
        samples = []
        x, y = sp.symbols('x y')
        base = [
            (sp.sin(x)*sp.cos(y) + sp.cos(x)*sp.sin(y), sp.sin(x+y)),
            ((x**2 + 2*x + 1)/(x+1), x+1),
            (sp.exp(x)*sp.exp(y), sp.exp(x+y)),
            (sp.log(x) + sp.log(y), sp.log(x*y)),
            (x**2 + x*y + y**2, None),
            (sp.sin(x)**2 + sp.cos(x)**2, 1),
            ((x**3-1)/(x-1), x**2+x+1),
        ]
        for expr, _ in base:
            for op_name in self.mdp.SYMPY_OPS[:10]:
                try:
                    result = self.mdp._apply_op(expr, op_name)
                    samples.append({
                        "prompt": f"Apply {op_name}: {expr}",
                        "target": str(result),
                        "operation": op_name,
                        "domain": "sympy_syntax",
                    })
                except Exception:
                    continue
        while len(samples) < n_samples:
            for expr, _ in base:
                for op_name in self.mdp.SYMPY_OPS[:10]:
                    if len(samples) >= n_samples:
                        break
                    try:
                        scaled = expr * self.rng.uniform(0.5, 2.0)
                        result = self.mdp._apply_op(scaled, op_name)
                        samples.append({
                            "prompt": f"Apply {op_name}: {scaled}",
                            "target": str(result),
                            "operation": op_name,
                            "domain": "sympy_syntax",
                        })
                    except Exception:
                        continue
        return samples[:n_samples]

    def generate_all(self, output_dir: str = "data") -> Path:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        all_samples = []
        t0 = time.time()
        print("Hydrodynamics curriculum...", flush=True)
        all_samples.extend(self.generate_hydrodynamics_curriculum(1000))
        print(f"  +{len(all_samples)} in {time.time()-t0:.1f}s", flush=True)
        t0 = time.time()
        print("Random step data...", flush=True)
        all_samples.extend(self.generate_random_step_data(100))
        print(f"  +{len(all_samples)} in {time.time()-t0:.1f}s", flush=True)
        t0 = time.time()
        print("SymPy syntax data...", flush=True)
        all_samples.extend(self.generate_sympy_syntax_data(100))
        print(f"  +{len(all_samples)} in {time.time()-t0:.1f}s", flush=True)
        print(f"Total: {len(all_samples)}", flush=True)
        self.rng.shuffle(all_samples)
        split = int(0.9*len(all_samples))
        for name, data in [("train", all_samples[:split]), ("val", all_samples[split:])]:
            p = out / f"{name}.jsonl"
            with open(p, "w") as f:
                for item in data:
                    f.write(json.dumps(item) + "\n")
            print(f"Wrote {len(data)} to {p}", flush=True)
        json.dump({"total": len(all_samples), "train": split, "val": len(all_samples)-split},
                  open(out/"metadata.json","w"))
        return out

if __name__ == "__main__":
    CurriculumDatasetGenerator(seed=42).generate_all("data")

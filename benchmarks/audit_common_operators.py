"""Inventory matrix call sites; static evidence, not runtime coverage."""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPS = {"bmm", "mm", "matmul", "einsum", "solve", "solve_ex", "lu_solve",
       "pinv", "lstsq", "splu", "spsolve", "apply_local_matrix",
       "face_increment", "least_squares_response", "fixed_stencil_response",
       "solve_local_least_squares", "sparse_apply", "batched_gmres", "block_gmres"}
COMMON = {"local_linalg.py", "sparse_linalg.py"}


def inventory():
    rows = []
    for directory in ("src/tensorfvm", "benchmarks"):
        for path in sorted((ROOT/directory).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    name = ast.unparse(node.func)
                    if name.split(".")[-1] not in OPS:
                        continue
                elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
                    name = "@"
                else:
                    continue
                rows.append(dict(file=str(path.relative_to(ROOT)), line=node.lineno,
                    operator=name, common_module=path.name in COMMON))
    return sorted(rows,key=lambda row:(row["file"],row["line"],row["operator"]))


if __name__ == "__main__":
    print(json.dumps({"scope":"static AST inventory; not runtime coverage",
                      "calls":inventory()},indent=2))

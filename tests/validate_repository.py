"""Lightweight repository validation without accessing research data."""

import ast
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REDUNDANT = {
    ROOT / "pipeline/v2/build_diagnosis_dataset.py",
    ROOT / "pipeline/v2/build_mortality_dataset.py",
    ROOT / "pipeline/v2/train_image_only.py",
}

errors = []

python_files = sorted(
    p for p in (ROOT / "pipeline").rglob("*.py")
    if p not in REDUNDANT
)

python_files.append(
    ROOT / "fairness_analysis/evaluate_age_sex.py"
)

job_files = sorted(
    (ROOT / "pipeline").rglob("*.sbatch")
)

job_files.append(
    ROOT / "fairness_analysis/jobs/evaluate_age_sex.sbatch"
)

shell_files = job_files + [
    ROOT / "pipeline/job_environment.sh"
]

machine_paths = re.compile(
    r"/nfs/|/home/|/scratch/|/Users/|/sw/"
)

for path in python_files:
    source = path.read_text()

    try:
        tree = ast.parse(source)
        compile(tree, str(path), "exec")
    except SyntaxError as exc:
        errors.append(f"{path}: {exc}")
        continue

    if machine_paths.search(source):
        errors.append(f"Machine-specific path: {path}")

    if path.parent.name == "v2":
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.module in {
                    "train_image_only",
                    "build_diagnosis_dataset",
                    "build_mortality_dataset",
                }:
                    errors.append(
                        f"Redundant V2 import: {path}:{node.lineno}"
                    )

for path in shell_files:
    result = subprocess.run(
        ["bash", "-n", str(path)],
        capture_output=True,
        text=True,
    )

    if result.returncode:
        errors.append(f"{path}: {result.stderr}")

    if machine_paths.search(path.read_text()):
        errors.append(f"Machine-specific path: {path}")

task_count = 0

for path in job_files:
    source = path.read_text()
    match = re.search(
        r"^#SBATCH --array=0-(\d+)",
        source,
        re.MULTILINE,
    )

    tasks = range(int(match.group(1)) + 1) if match else range(1)

    for task in tasks:
        env = os.environ.copy()
        env.update({
            "PIPELINE_DRY_RUN": "1",
            "SLURM_ARRAY_TASK_ID": str(task),
            "REPO_ROOT": str(ROOT),
            "SLURM_SUBMIT_DIR": str(ROOT),
        })

        result = subprocess.run(
            ["bash", str(path)],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )

        task_count += 1

        if result.returncode:
            errors.append(
                f"{path}, task {task}: {result.stderr}"
            )
        elif not result.stdout.strip():
            errors.append(
                f"No dry-run command: {path}, task {task}"
            )

print(f"Python files checked: {len(python_files)}")
print(f"Shell files checked: {len(shell_files)}")
print(f"Job tasks checked: {task_count}")

if errors:
    for error in errors:
        print(f"FAIL: {error}")

    raise SystemExit(1)

print("PASS: Repository validation")

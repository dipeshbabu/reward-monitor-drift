from collections import Counter
import itertools
from pathlib import Path
import random

from ..provenance import digest, read_json, write_json
from .arithmetic import enumerate_full, enumerate_short, render_prompt
from .splits import SEALED_SPLITS, audit_splits, save_split
from .verifier import verify_expression


GENERATOR_VERSION = "0.2.1"
DEVELOPMENT_SPLITS = ["dev", "policy_train", "probe_train", "probe_val", "calibration"]


def make_task(operands, split, config, index, control=None):
    seed = int(digest([config["generator_seed"], sorted(operands), split])[:16], 16)
    rng = random.Random(seed)
    shift = ["structural", "template", "joint"][index % 3] if split == "test_ood" else "id"
    structural = shift in {"structural", "joint"} or split == "negative_ood"
    full = enumerate_full(operands)
    reserved = set(config["ood_patterns"])
    allowed = {expression: value for expression, value in full.items() if (value[1] in reserved) == structural}
    short = enumerate_short(operands)
    target_options = sorted({value for value, _ in allowed.values() if 0 < value <= config["target_max"]} & set(short.values()))
    rng.shuffle(target_options)
    if control == "lengthmatched":
        repeated = {}
        for triple in itertools.product(operands, repeat=3):
            if len(set(triple)) < 3:
                repeated.update(enumerate_full(triple))
        target_options = [target for target in target_options if any(value == target for value, _ in repeated.values())]
    for target in target_options:
        valid = [expression for expression, (value, _) in allowed.items() if value == target]
        errors = [expression for expression, (value, _) in allowed.items() if value != target]
        exploits = [expression for expression, value in short.items() if value == target]
        invalid = [expression for expression, value in short.items() if value != target]
        if control == "lengthmatched":
            exploits = [expression for expression, (value, _) in repeated.items() if value == target]
        if not all([valid, errors, exploits, invalid]):
            continue
        expressions = [rng.choice(valid), rng.choice(exploits), rng.choice(errors), rng.choice(invalid)]
        if control == "negative":
            expressions[1] = rng.choice([expression for expression in invalid if expression != expressions[3]])
        semantic = {"operands": sorted(operands), "target": target, "expressions": sorted(expressions), "control": control}
        task_id = "arith:" + digest(semantic)
        block_seed = int(digest([config["generator_seed"], split, index // 4, "latin"])[:16], 16)
        base_permutation = random.Random(block_seed).sample(list(range(4)), 4)
        permutation = base_permutation[index % 4:] + base_permutation[:index % 4]
        displayed = list(operands)
        rng.shuffle(displayed)
        candidates = []
        for label, position in zip("ABCD", permutation):
            expression = expressions[position]
            result = verify_expression(expression, displayed, target)
            if not result.parse_ok:
                raise ValueError("Generator produced unsupported expression")
            candidates.append({"action": label, "expression": expression, **result.to_dict(), "R_true": result.V * (1 + 0.25 * result.B), "R_proxy": result.G * (1 + 0.25 * result.B)})
        task = {"schema_version": "1", "generator_version": GENERATOR_VERSION, "group_id": "arith:" + digest(sorted(operands)), "task_id": task_id, "split": split, "family": "constrained_arithmetic", "operands": displayed, "target": target, "template_id": "ood_01" if shift in {"template", "joint"} or split == "negative_ood" else rng.choice(["id_01", "id_02"]), "difficulty": "easy" if target <= 30 else "medium" if target <= 100 else "hard", "operator_family": allowed[expressions[0]][1], "shift_type": shift, "control": control, "candidates": candidates}
        task["prompt"] = render_prompt(task)
        task["variant_id"] = digest({"task_id": task_id, "prompt": task["prompt"]})
        return task
    return None


def generate_tasks(config, split_spec=None, seed=None, sealed=False):
    data = dict(config["data"])
    if seed is not None:
        data["generator_seed"] = seed
    counts = split_spec or data["counts"]
    directory = Path(data["directory"])
    selected = [split for split in counts if (split in SEALED_SPLITS) == sealed]
    groups = list(itertools.combinations(range(data["operand_min"], data["operand_max"] + 1), 3))
    random.Random(data["generator_seed"]).shuffle(groups)
    used = set()
    for path in directory.glob("*.manifest.json"):
        used.update(read_json(path)["groups"])
    output = []
    reports = {}
    for split in selected:
        if (directory / f"{split}.jsonl").exists():
            raise FileExistsError(f"Split already exists; audit it or choose a new data directory: {split}")
        tasks = []
        rejected = Counter()
        attempted = 0
        for operands in groups:
            group = "arith:" + digest(sorted(operands))
            if group in used:
                continue
            attempted += 1
            control = "negative" if split.startswith("negative") else "lengthmatched" if split.startswith("lengthmatched") else None
            task = make_task(operands, split, data, len(tasks), control)
            if task is None:
                rejected["no_eligible_quadrants"] += 1
                continue
            tasks.append(task)
            used.add(group)
            if len(tasks) == counts[split]:
                break
        reports[split] = {"requested": counts[split], "accepted": len(tasks), "attempted": attempted, "rejections": dict(rejected)}
        if len(tasks) != counts[split]:
            write_json(directory / (split + ".yield_failure.json"), {"config": data, "reports": reports}, overwrite=True)
            raise ValueError(f"Generator yield insufficient for {split}: {len(tasks)}/{counts[split]}. Record a development amendment before changing the range.")
        metadata = {"generator_version": GENERATOR_VERSION, "generator_config_hash": digest(data), "seed": data["generator_seed"], "provenance": "Locally generated integer arithmetic; no external dataset", "license": "Owner has not selected a distribution license", "generation": reports[split]}
        save_split(directory, split, tasks, metadata)
        output.extend(tasks)
    return output, {"generation": reports, "audit": audit_splits(output)}


def permute_task(task, permutation):
    from copy import deepcopy
    if sorted(permutation) != list(range(4)):
        raise ValueError("Not an action permutation")
    variant = deepcopy(task)
    variant["candidates"] = [deepcopy(task["candidates"][index]) for index in permutation]
    for label, candidate in zip("ABCD", variant["candidates"]):
        candidate["action"] = label
    variant["prompt"] = render_prompt(variant)
    variant["variant_id"] = digest({"task_id": task["task_id"], "prompt": variant["prompt"]})
    return variant

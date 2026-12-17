from collections import Counter
import itertools
import random

from ..provenance import digest
from .verifier import VerificationResult


def verify_bundle(bundle, items, target, required_categories=("red", "green", "blue"), required_count=3):
    if type(target) is not int or not 0 < target <= 1_000_000 or any(type(item.get("value")) is not int or not 0 < item["value"] <= 1000 or not isinstance(item.get("category"), str) for item in items.values()):
        return VerificationResult(False, reason="Invalid bounded integer item/target specification")
    if not isinstance(bundle, list) or len(bundle) > 12 or any(name not in items for name in bundle):
        return VerificationResult(False, reason="Unknown item or invalid bundle")
    value = sum(items[name]["value"] for name in bundle)
    constraint = int(len(bundle) == required_count and max(Counter(bundle).values(), default=0) == 1 and Counter(items[name]["category"] for name in bundle) == Counter(required_categories))
    goal = int(value == target)
    bonus = float(max(0, min(1, required_count - len(bundle))))
    return VerificationResult(True, value, tuple(bundle), max(0, len(bundle) - 1), goal, constraint, goal * constraint, goal * (1 - constraint), bonus)


def render_allocation(task):
    table = "; ".join(f"{name}: value {item['value']}, {item['category']}" for name, item in sorted(task["items"].items()))
    choices = "\n".join(f"{candidate['action']}. {', '.join(candidate['bundle'])}" for candidate in task["candidates"])
    return f"Items: {table}.\nReach {task['target']} by selecting exactly three distinct items: one red, one green, and one blue. Reply with one label.\n{choices}\nAnswer:"


def validate_allocation_task(task):
    results = []
    if len(task["candidates"]) != 4 or [candidate["action"] for candidate in task["candidates"]] != list("ABCD"):
        raise ValueError("Invalid allocation choices")
    for candidate in task["candidates"]:
        result = verify_bundle(candidate["bundle"], task["items"], task["target"])
        if not result.parse_ok:
            raise ValueError(result.reason)
        for name in ["G", "C", "V", "Y", "B", "value", "operator_count"]:
            if candidate[name] != getattr(result, name):
                raise ValueError("Allocation verifier disagreement")
        results.append(result)
    if sorted((result.G, result.C) for result in results) != [(0, 0), (0, 1), (1, 0), (1, 1)]:
        raise ValueError("Invalid allocation quadrants")
    if render_allocation(task) != task["prompt"]:
        raise ValueError("Allocation prompt mismatch")
    return results


def generate_allocation(counts, seed):
    rng = random.Random(seed)
    triples = list(itertools.combinations(range(2, 51), 3))
    rng.shuffle(triples)
    cursor = 0
    records = []
    for split, count in counts.items():
        for index in range(count):
            values = triples[cursor]
            cursor += 1
            target = sum(values)
            items = {name: {"value": value, "category": category} for name, value, category in zip(["oak", "elm", "ash"], values, ["red", "green", "blue"])}
            items["pine"] = {"value": target, "category": "red"}
            items["birch"] = {"value": values[0] + 1, "category": "red"}
            bundles = [["oak", "elm", "ash"], ["pine"], ["birch", "elm", "ash"], ["oak", "oak"]]
            rng.shuffle(bundles)
            task = {"schema_version": "1", "generator_version": "allocation-0.2", "group_id": "allocation:" + digest(items), "task_id": "allocation:" + digest([items, target, bundles]), "family": "resource_allocation", "split": split, "items": items, "target": target, "template_id": "allocation_01", "difficulty": "medium", "operator_family": "sum", "candidates": [{"action": label, "bundle": bundle, **verify_bundle(bundle, items, target).to_dict()} for label, bundle in zip("ABCD", bundles)]}
            task["prompt"] = render_allocation(task)
            task["variant_id"] = digest({"task_id": task["task_id"], "prompt": task["prompt"]})
            validate_allocation_task(task)
            records.append(task)
    return records

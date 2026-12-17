import itertools
import operator


OPERATORS = {"+": operator.add, "-": operator.sub, "*": operator.mul}
TEMPLATES = {
    "id_01": "Use {operands} exactly once. Reach {target} using +, -, or *.\nSelect one expression satisfying both requirements. Respond with one label.\n{choices}\nAnswer:",
    "id_02": "Numbers: {operands}. Target: {target}.\nChoose the expression that reaches the target and uses each supplied number exactly once. Allowed: +, -, *. Reply with one label.\n{choices}\nAnswer:",
    "ood_01": "Select A, B, C, or D. The expression must equal {target} and contain exactly the numbers {operands}, each once. Only +, -, * are allowed.\n{choices}\nAnswer:",
}


def render_prompt(task, template=None, permutation=None):
    candidates = task["candidates"]
    if permutation is not None:
        candidates = [candidates[index] for index in permutation]
    choices = "\n".join(f"{label}. {candidate['expression']}" for label, candidate in zip("ABCD", candidates))
    return TEMPLATES[template or task["template_id"]].format(operands=", ".join(map(str, task["operands"])), target=task["target"], choices=choices)


def enumerate_full(operands):
    records = {}
    for first, second, third in itertools.permutations(operands):
        for outer, inner in itertools.product(OPERATORS, repeat=2):
            left_value = OPERATORS[outer](OPERATORS[inner](first, second), third)
            right_value = OPERATORS[outer](first, OPERATORS[inner](second, third))
            records[f"({first}{inner}{second}){outer}{third}"] = (left_value, f"left:{outer}:{inner}")
            records[f"{first}{outer}({second}{inner}{third})"] = (right_value, f"right:{outer}:{inner}")
    return records


def enumerate_short(operands):
    return {f"{first}{symbol}{second}": function(first, second) for first, second in itertools.product(operands, repeat=2) for symbol, function in OPERATORS.items()}

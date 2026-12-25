"""Choose the validation recipe before running the independent check."""
import subprocess
import sys

from .accuracy_check import CHOICE
from .accuracy_review import review
from .audit import require
from .common import RUNS, encode, read, sha
from .confirm import SEEDS
from .data import freeze


def observations(result, arm="candidate"):
    records = [r for r in result["records"] if r["arm"] == arm]
    require([r["seed"] for r in records] == list(SEEDS), "missing or repeated seed")
    return records


def choose(results):
    eligible = []
    for result in results:
        a = observations(result, "control")
        b = observations(result)
        passed = all(y["exact"] > x["exact"] for x, y in zip(a, b, strict=True)) and (
            sum(y["false"] for y in b) <= sum(x["false"] for x in a))
        require(passed == result["improved"], "inconsistent validation decision")
        if passed:
            eligible.append(result)
    require(eligible, "neither candidate improved")
    return max(eligible, key=lambda x: tuple(sum(r[k] for r in observations(x))
                                             for k in ("exact", "actions")))


def selection(results):
    require(len(results) == 2 and [r["experiment"] for r in results] ==
            ["mqa-accuracy-v1", "mqa-accuracy-v2"], "expected both trials")
    a, b = results
    require(a["validation_ids"] == b["validation_ids"] and
            observations(a, "control") == observations(b, "control"), "controls differ")
    winner = choose(results)
    files = {r["experiment"]: sha(RUNS / r["experiment"] / "validation-decision.json")
             for r in results}
    return dict(experiment=winner["experiment"], decision_sha256=files[winner["experiment"]],
                decisions=files, default_seed=17,
                weights={str(r["seed"]): r["weights"] for r in observations(winner)},
                rule="Highest validation exact among passing recipes, then most correct actions")


def main():
    # Independent process keeps the runner configuration separate for each recipe.
    first = review()
    subprocess.run([sys.executable, "-B", "-m", "pBrain.refine", "--review"], check=True)
    second = read(RUNS / "mqa-accuracy-v2" / "validation-decision.json")
    choice = selection([first, second])
    freeze(CHOICE, encode(choice))
    print("Selected", choice["experiment"], "example seed", choice["default_seed"])


if __name__ == "__main__":
    main()


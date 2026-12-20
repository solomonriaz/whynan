"""Writes the tables and the example output in README.md, so that no number is typed by hand.

python benchmark/report.py            update README.md
python benchmark/report.py --check    fail if the tables are out of date (run in CI)
"""

import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
README = HERE.parent / "README.md"


def share(rows, key):
    xs = [r[key] for r in rows if r.get(key) is not None]
    return f"{sum(map(bool, xs))} of {len(xs)}" if xs else ""


def held_out():
    rows = [r for r in json.loads((HERE / "held_out.json").read_text()) if r["broke"]]
    out = ["| what was broken | runs | cause named | right step | right examples |", "|---|---:|---:|---:|---:|"]
    for name in dict.fromkeys(r["fault"] for r in rows):
        mine = [r for r in rows if r["fault"] == name]
        out.append(
            f"| {name} | {len(mine)} | {share(mine, 'right')} | {share(mine, 'culprit')} | {share(mine, 'examples')} |"
        )
    out.append(
        f"| **all held-out faults** | **{len(rows)}** | **{share(rows, 'right')}** | **{share(rows, 'culprit')}** | **{share(rows, 'examples')}** |"
    )
    return "\n".join(out)


def dev():
    rows = [r for r in json.loads((HERE / "results.json").read_text()) if r["broke"] and r["stage"] == "dev"]
    return f"On the {len({r['fault'] for r in rows})} kinds of fault used while writing the rules, it names the cause in {share(rows, 'right')} runs."


def since():
    rows = [r for r in json.loads((HERE / "results.json").read_text()) if r["broke"] and r["stage"] == "held out"]
    wrong = sum(not r["right"] and r["cause"] != "unknown" for r in rows)
    return (
        f"On the current code, the same faults get the right cause in {share(rows, 'right')} runs and a wrong one in {wrong}."
        " That is no longer a test on unseen faults: the missed runs are what prompted the new experiment."
    )


def example():
    run = subprocess.run(
        [sys.executable, "examples/house_prices.py"],
        capture_output=True,
        text=True,
        cwd=HERE.parent,
        env={"PYTHONPATH": "src", "PATH": ""},
    )
    return "```\n" + run.stderr.split("whynan.watch.TrainingFailed:", 1)[1].strip() + "\n```"


def fill(text, name, body):
    pattern = re.compile(rf"(<!-- {name} -->\n).*?(<!-- /{name} -->)", re.DOTALL)
    text, n = pattern.subn(lambda m: m[1] + body + "\n" + m[2], text)
    if n != 1:
        sys.exit(f"README.md needs exactly one pair of {name} markers, found {n}")
    return text


if __name__ == "__main__":
    before = README.read_text()
    text = fill(fill(fill(before, "held-out", held_out()), "dev", dev()), "since", since())
    if "--check" in sys.argv:
        if text != before:
            sys.exit("README.md does not match the results; run python benchmark/report.py")
    else:
        README.write_text(fill(text, "example", example()))

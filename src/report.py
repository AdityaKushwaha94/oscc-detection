"""Write the measured results table into README.md from results/*/metrics.json."""
import argparse
import json
import pathlib

START = "<!-- results:start -->"
END = "<!-- results:end -->"
COLUMNS = (("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced accuracy"),
           ("sensitivity", "Sensitivity"), ("specificity", "Specificity"), ("roc_auc", "ROC-AUC"))
EMPTY = ("No training run is committed yet. Run the notebook or the commands below, "
         "then `python src/report.py` fills this table from `results/`.")


def _cell(report: dict, key: str) -> str:
    value = report["tuned"][key]
    if value is None:
        return "n/a"
    low, high = report["tuned_ci95"][key]
    return f"{value:.3f} ({low:.3f} to {high:.3f})"


def build_table(results_dir: pathlib.Path) -> str:
    reports = [(path.parent.name, json.loads(path.read_text()))
               for path in sorted(results_dir.glob("*/metrics.json"))]
    if not reports:
        return EMPTY
    reports.sort(key=lambda item: (item[1].get("backbone") != "vgg16", item[0]))

    header = ["Run", "Backbone", "Split protocol", "Test images", *[title for _, title in COLUMNS], "Threshold"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, report in reports:
        row = [f"`{name}`", str(report.get("backbone")), pathlib.Path(report["data"]).name,
               f"{report['n']} ({report['n_normal']} normal, {report['n_oscc']} OSCC)",
               *[_cell(report, key) for key, _ in COLUMNS], f"{report['threshold']:.3f}"]
        lines.append("| " + " | ".join(row) + " |")
    baseline = max(report["majority_class_accuracy"] for _, report in reports)
    lines += ["",
              "Brackets are bootstrap 95% intervals on the test split. The threshold is picked on "
              "validation, never on test.",
              f"Always answering OSCC scores {baseline:.3f} accuracy on this test split, so read "
              "balanced accuracy and specificity before accuracy."]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fill the README results table from results/.")
    parser.add_argument("--results", type=pathlib.Path, default=pathlib.Path("results"))
    parser.add_argument("--readme", type=pathlib.Path, default=pathlib.Path("README.md"))
    args = parser.parse_args()

    text = args.readme.read_text()
    if START not in text or END not in text:
        raise SystemExit(f"{args.readme} has no {START} ... {END} block")
    before, rest = text.split(START, 1)
    _, after = rest.split(END, 1)
    table = build_table(args.results)
    args.readme.write_text(f"{before}{START}\n{table}\n{END}{after}")
    print(table)


if __name__ == "__main__":
    main()

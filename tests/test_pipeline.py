"""End to end on fake images with random weights: every script runs and agrees with the others."""
import json
import sys

import numpy as np

import evaluate
import gradcam
import predict
import report
import train


def _run(module, monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", [module.__name__, *map(str, argv)])
    module.main()


def test_train_evaluate_explain_predict_report(tiny_data, tmp_path, monkeypatch, capsys):
    model_path = tmp_path / "models" / "smoke.keras"
    results = tmp_path / "results"

    _run(train, monkeypatch, "--weights", "none", "--data", tiny_data, "--model", model_path,
         "--head-epochs", 2, "--fine-tune-epochs", 1)
    run = json.loads(model_path.with_suffix(".json").read_text())
    assert model_path.exists()
    assert run["backbone"] == "vgg16" and 0.0 < run["threshold"] < 1.0
    assert run["validation"]["sensitivity"] >= run["min_sensitivity"]
    assert len(run["history"]["val_auc"]) == run["head_epochs_run"] + run["fine_tune_epochs_run"]

    _run(evaluate, monkeypatch, "--model", model_path, "--data", tiny_data,
         "--out", results / "smoke", "--bootstrap", 50)
    metrics = json.loads((results / "smoke" / "metrics.json").read_text())
    assert metrics["n"] == 12 and metrics["n_normal"] == 6 and metrics["n_oscc"] == 6
    assert metrics["threshold"] == run["threshold"]
    assert set(metrics["by_magnification"]) == {"100x", "400x"}
    confusion = metrics["tuned"]
    assert confusion["tp"] + confusion["fn"] == 6 and confusion["tn"] + confusion["fp"] == 6
    for name in ("confusion_matrix.png", "curves.png", "history.png", "predictions.csv"):
        assert (results / "smoke" / name).stat().st_size > 0

    _run(gradcam, monkeypatch, "--model", model_path, "--data", tiny_data,
         "--out", results / "smoke" / "gradcam.png", "--per-kind", 1)
    assert (results / "smoke" / "gradcam.png").stat().st_size > 0

    capsys.readouterr()
    image = next((tiny_data / "test" / "oscc").iterdir())
    _run(predict, monkeypatch, image, "--model", model_path, "--cam-dir", tmp_path / "cams")
    printed = capsys.readouterr().out
    assert image.name in printed and "p(OSCC)=" in printed
    assert (tmp_path / "cams" / f"{image.stem}_gradcam.png").exists()
    # predict.py and evaluate.py must give the same probability for the same file
    rows = (results / "smoke" / "predictions.csv").read_text().splitlines()
    from_evaluate = float(next(row for row in rows if row.startswith(image.name)).split(",")[2])
    from_predict = float(printed.split("p(OSCC)=")[1].split()[0])
    np.testing.assert_allclose(from_predict, from_evaluate, atol=2e-4)

    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{report.START}\nSTALE\n{report.END}\noutro\n")
    _run(report, monkeypatch, "--results", results, "--readme", readme)
    text = readme.read_text()
    assert text.startswith("intro\n") and text.endswith("\noutro\n") and "STALE" not in text
    assert "| `smoke` | vgg16 |" in text and "bootstrap 95%" in text


def test_report_without_results_says_so(tmp_path, monkeypatch):
    readme = tmp_path / "README.md"
    readme.write_text(f"{report.START}\n{report.END}\n")
    _run(report, monkeypatch, "--results", tmp_path / "none", "--readme", readme)
    assert "No training run is committed yet" in readme.read_text()

"""Tests for the analysis scripts that turn run reports into the published tables."""

import importlib.util
import json
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _report(attacked_accuracy):
    probe = {"average_accuracy": attacked_accuracy}
    clean = {"eer": 0.02, "average_accuracy": 0.9, "real_accuracy": 0.9, "fake_accuracy": 0.9}
    return {
        "status": "complete",
        "clean": clean,
        "attack_domains": {"no_attack": {"average_accuracy": 1.0}, "time": probe},
        "attack_bands": {},
        "corruptions": {},
    }


def _write(path, report):
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(report), encoding="utf-8")


def test_summarize_runs_leaves_the_unattacked_reference_out_of_attacked(tmp_path, capsys):
    _write(tmp_path / "rawnet3" / "report.json", _report(attacked_accuracy=0.5))
    _load("summarize_runs").main([str(tmp_path)])
    row = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("RawNet3"))
    # Columns: config EER bona spoof clean corrupt attacked epoch.
    assert row.split()[-2] == "50.00"


def test_tuning_analysis_uses_the_sibling_run_for_seed_1000_only(tmp_path):
    sibling = tmp_path / "sibling"
    _write(sibling / "runs" / "band_sweep" / "band_0_8k" / "report.json", _report(0.5))
    variant = _load("tuning_analysis").variant
    assert variant(tmp_path, "band_0_8k", 1000, sibling) is not None
    assert variant(tmp_path, "band_0_8k", 1001, sibling) is None

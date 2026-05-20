"""Tests for the extraction runner interface."""

import sys
from pathlib import Path

import run


def _summary() -> dict:
    return {
        "accepted": 1,
        "rejected": 2,
        "duplicates": 0,
    }


def test_default_output_dir_uses_numbered_document_folder():
    assert (
        run._default_output_dir(Path("data/My Source.pdf"))
        == "output\\My_Source-output-1"
    )


def test_default_output_dir_increments_when_folder_exists(tmp_path):
    output_root = tmp_path / "output"
    (output_root / "My_Source-output-1").mkdir(parents=True)
    (output_root / "My_Source-output-2").mkdir()

    assert (
        run._default_output_dir(Path("data/My Source.pdf"), output_root)
        == str(output_root / "My_Source-output-3")
    )


def test_cli_mode_preserves_explicit_arguments(tmp_path, monkeypatch):
    input_file = tmp_path / "input.txt"
    input_file.write_text("Mandi farmers observe rainfall before sowing crops.", encoding="utf-8")
    output_dir = tmp_path / "out"
    calls = []

    def fake_run_pipeline(input_path, selected_output_dir, embedding_filter=False, embedding_config=None, extraction_mode=None, llm_config=None, max_llm_candidates=None):
        calls.append((input_path, selected_output_dir, embedding_filter, embedding_config))
        return _summary()

    monkeypatch.setattr(sys, "argv", [
        "run.py",
        str(input_file),
        "--output-dir",
        str(output_dir),
    ])
    monkeypatch.setattr(run, "run_pipeline", fake_run_pipeline)

    run.main()

    assert calls[0][0] == str(input_file)
    assert calls[0][1] == str(output_dir)
    assert calls[0][2] is True
    assert calls[0][3] is not None


def test_cli_mode_uses_numbered_default_when_output_dir_omitted(tmp_path, monkeypatch):
    input_file = tmp_path / "paper.pdf"
    input_file.write_text("Mandi farmers observe rainfall before sowing crops.", encoding="utf-8")
    calls = []

    def fake_run_pipeline(input_path, selected_output_dir, embedding_filter=False, embedding_config=None, extraction_mode=None, llm_config=None, max_llm_candidates=None):
        calls.append((input_path, selected_output_dir, embedding_filter, embedding_config))
        return _summary()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run.py", str(input_file)])
    monkeypatch.setattr(run, "run_pipeline", fake_run_pipeline)

    run.main()

    assert calls[0][0] == str(input_file)
    assert calls[0][1] == "output\\paper-output-1"
    assert calls[0][2] is True
    assert calls[0][3] is not None


def test_guided_mode_prompts_for_input_and_output(tmp_path, monkeypatch):
    input_file = tmp_path / "input.txt"
    input_file.write_text("Garo farmers observe seasonal flooding before planting.", encoding="utf-8")
    output_dir = tmp_path / "guided"
    responses = iter([str(input_file), str(output_dir), "y"])
    calls = []

    def fake_run_pipeline(input_path, selected_output_dir, embedding_filter=False, embedding_config=None, extraction_mode=None, llm_config=None, max_llm_candidates=None):
        calls.append((input_path, selected_output_dir, embedding_filter, embedding_config))
        return _summary()

    monkeypatch.setattr(sys, "argv", ["run.py"])
    monkeypatch.setattr("builtins.input", lambda _: next(responses))
    monkeypatch.setattr(run, "run_pipeline", fake_run_pipeline)

    run.main()

    assert calls[0][0] == str(input_file)
    assert calls[0][1] == str(output_dir)
    assert calls[0][2] is True
    assert calls[0][3] is not None


def test_cli_embedding_filter_passes_embedding_config(tmp_path, monkeypatch):
    input_file = tmp_path / "paper.pdf"
    input_file.write_text("Garo farmers observe flooding before planting.", encoding="utf-8")
    output_dir = tmp_path / "out"
    calls = []

    def fake_run_pipeline(input_path, selected_output_dir, embedding_filter=False, embedding_config=None, extraction_mode=None, llm_config=None, max_llm_candidates=None):
        calls.append((input_path, selected_output_dir, embedding_filter, embedding_config))
        return {
            **_summary(),
            "embedding_screened": 2,
            "embedding_rejected": 1,
        }

    monkeypatch.setattr(sys, "argv", [
        "run.py",
        str(input_file),
        "--output-dir",
        str(output_dir),
        "--embedding-filter",
        "--embedding-min-relevance",
        "high",
        "--embedding-top-k",
        "3",
    ])
    monkeypatch.setattr(run, "run_pipeline", fake_run_pipeline)

    run.main()

    assert calls[0][0] == str(input_file)
    assert calls[0][1] == str(output_dir)
    assert calls[0][2] is True
    assert calls[0][3].min_relevance == "high"
    assert calls[0][3].top_k == 3


def test_cli_can_disable_default_embedding_filter(tmp_path, monkeypatch):
    input_file = tmp_path / "paper.pdf"
    input_file.write_text("Garo farmers observe flooding before planting.", encoding="utf-8")
    output_dir = tmp_path / "out"
    calls = []

    def fake_run_pipeline(input_path, selected_output_dir, embedding_filter=False, embedding_config=None, extraction_mode=None, llm_config=None, max_llm_candidates=None):
        calls.append((input_path, selected_output_dir, embedding_filter, embedding_config))
        return _summary()

    monkeypatch.setattr(sys, "argv", [
        "run.py",
        str(input_file),
        "--output-dir",
        str(output_dir),
        "--no-embedding-filter",
    ])
    monkeypatch.setattr(run, "run_pipeline", fake_run_pipeline)

    run.main()

    assert calls == [(str(input_file), str(output_dir), False, None)]

import json
from collections import Counter

import pytest
from PIL import Image

from src.evaluation import compute_metrics as cm
from src.pipelines import cascaded, vlm_end_to_end as vlm
from src.utils.image_transforms import generate_gaussian_noise_image, sample_mismatched_image

GOLD = [{"unit_id": str(i), "gold_transcription": "x", "reference_es": r}
        for i, r in enumerate(["el gato negro", "un perro grande", "hola a todos"])]


def rows(hyps, placeholder=False):
    return [{"unit_id": str(i), "hypothesis": h, "target_lang": "es", "is_placeholder": placeholder}
            for i, h in enumerate(hyps)]


def test_chrf_uses_every_sentence():
    # The old reference layout scored only the first sentence and returned 100
    assert cm.compute_chrf(["the cat sat", "wrong"], ["the cat sat", "a dog ran"]) < 90
    assert cm.compute_chrf(["a b c", "d e f"], ["a b c", "d e f"]) == pytest.approx(100)


def test_bootstrap():
    a = [0.8, 0.9, 0.85, 0.95, 0.9]
    r = cm.paired_bootstrap_test(a, [x - 0.2 for x in a], n_resamples=500)
    assert r["observed_delta"] == pytest.approx(0.2)
    assert 0 < r["p_value"] < 0.01
    assert cm.paired_bootstrap_test(a, a, n_resamples=100)["p_value"] == 1


def test_evaluate_scores_and_sign(monkeypatch):
    monkeypatch.setattr(cm, "compute_comet_kiwi", lambda s, h: [0.9 if "good" in x else 0.5 for x in h])
    r = cm.evaluate({"text_only": rows(["good"] * 3), "mismatched_image": rows(["bad"] * 3)}, GOLD)
    assert r["mismatched_image"]["vs_text_only"]["observed_delta"] == pytest.approx(-0.4)


def test_evaluate_rejects_bad_input():
    with pytest.raises(ValueError, match="placeholder"):
        cm.evaluate({"text_only": rows(["a"] * 3, True)}, GOLD, use_comet=False)
    with pytest.raises(ValueError, match="different units"):
        cm.evaluate({"text_only": rows(["a"] * 3), "noise_image": rows(["a"] * 2)}, GOLD, use_comet=False)


def test_mismatched_image_varies_and_comes_from_another_story():
    pool = [f"{s}/pages/{i}.jpg" for s in "abc" for i in range(6)]
    picks = [sample_mismatched_image(f"u{i}", "a/pages/1.jpg", pool) for i in range(60)]
    assert not any(p.startswith("a/") for p in picks)
    assert len(Counter(picks)) > 6
    assert picks[0] == sample_mismatched_image("u0", "a/pages/1.jpg", pool)
    with pytest.raises(ValueError):
        sample_mismatched_image("u", "a/1.jpg", ["a/1.jpg"])


def test_noise_is_reproducible():
    img = Image.new("RGB", (8, 6))
    a, b, c = (generate_gaussian_noise_image(img, seed=s).tobytes() for s in (1, 1, 2))
    assert a == b != c


def test_pipelines_never_invent_output():
    unit = {"unit_id": "u", "gold_transcription": "Hi", "previous_context": None, "next_context": "Wait..."}
    with pytest.raises(NotImplementedError):
        vlm.run_inference_single_unit("m", unit, "text_only")
    with pytest.raises(FileNotFoundError):
        vlm.run_inference_single_unit("m", unit, "correct_image", dry_run=True)
    with pytest.raises(NotImplementedError):
        cascaded.translate_text("Hi")


def test_context_keeps_punctuation(monkeypatch):
    seen = []
    monkeypatch.setattr(vlm, "generate_translation", lambda m, prompt, i: seen.append(prompt) or "ok")
    unit = {"unit_id": "u", "gold_transcription": "Hi", "previous_context": None, "next_context": "Wait..."}
    vlm.run_inference_single_unit("m", unit, "text_only")
    assert 'Context: "Wait..."' in seen[0]


def test_annotations_match_schema():
    from src.dataset.annotation_schema import ComicDialogueUnit
    for name in ("pilot_forbidden_glamour", "pilot_samples", "curated_benchmark_500"):
        with open(f"data/annotations/{name}.json", encoding="utf-8") as f:
            for unit in json.load(f):
                ComicDialogueUnit(**unit)

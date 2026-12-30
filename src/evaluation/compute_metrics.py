"""
Automated evaluation: COMET-Kiwi, chrF++ and paired bootstrap significance tests.

Every number is computed from the predictions file. Placeholder predictions and
missing dependencies raise errors; no score is ever substituted.
"""

import argparse
import json
from typing import Any, Dict, List

import numpy as np

COMET_KIWI_MODEL = "Unbabel/wmt22-cometkiwi-da"
BASELINE = "text_only"


def compute_chrf(hypotheses: List[str], references: List[str]) -> float:
    """Computes corpus chrF++ (word_order=2) with one reference per hypothesis."""
    import sacrebleu

    if len(hypotheses) != len(references):
        raise ValueError("hypotheses and references must have the same length")
    # sacrebleu expects a list of reference *streams*, not a list per sentence
    return float(sacrebleu.corpus_chrf(hypotheses, [references], word_order=2).score)


def compute_comet_kiwi(sources: List[str], hypotheses: List[str], batch_size: int = 8) -> List[float]:
    """Computes segment-level COMET-Kiwi scores (gated model: needs `huggingface-cli login`)."""
    import torch
    from comet import download_model, load_from_checkpoint

    model = load_from_checkpoint(download_model(COMET_KIWI_MODEL))
    data = [{"src": s, "mt": h} for s, h in zip(sources, hypotheses)]
    output = model.predict(data, batch_size=batch_size, gpus=1 if torch.cuda.is_available() else 0)
    return [float(s) for s in output.scores]


def paired_bootstrap_test(
    scores_a: List[float],
    scores_b: List[float],
    n_resamples: int = 10000,
    seed: int = 42
) -> Dict[str, float]:
    """Two-tailed paired bootstrap p-value and 95% CI for mean(a - b)."""
    if len(scores_a) != len(scores_b) or len(scores_a) < 2:
        raise ValueError("paired bootstrap needs two equal-length lists of at least 2 scores")
    diffs = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    observed = float(diffs.mean())
    rng = np.random.default_rng(seed)
    n = len(diffs)
    means = np.array([diffs[rng.integers(0, n, n)].mean() for _ in range(n_resamples)])
    extreme = int(np.sum(np.abs(means - observed) >= abs(observed)))
    return {
        "observed_delta": observed,
        # +1 correction: a finite number of resamples cannot support p = 0
        "p_value": (extreme + 1) / (n_resamples + 1),
        "ci_lower_95": float(np.percentile(means, 2.5)),
        "ci_upper_95": float(np.percentile(means, 97.5)),
    }


def evaluate(
    predictions: Dict[str, List[Dict[str, Any]]],
    gold: List[Dict[str, Any]],
    use_comet: bool = True
) -> Dict[str, Dict[str, Any]]:
    """Scores each condition, comparing it with text-only on COMET-Kiwi."""
    gold_by_id = {u["unit_id"]: u for u in gold}
    ids = None
    results: Dict[str, Dict[str, Any]] = {}
    comet: Dict[str, List[float]] = {}

    for cond, rows in predictions.items():
        if not rows:
            raise ValueError(f"No predictions for condition '{cond}'")
        if any(r.get("is_placeholder", True) for r in rows):
            raise ValueError(f"'{cond}' contains placeholder (dry-run) output, which cannot be scored")
        by_id = {r["unit_id"]: r for r in rows}
        if len(by_id) != len(rows):
            raise ValueError(f"'{cond}' contains duplicate unit_ids")
        if ids is None:
            ids = sorted(by_id)
        if sorted(by_id) != ids:
            raise ValueError(f"'{cond}' covers different units, so conditions cannot be paired")
        unknown = [i for i in ids if i not in gold_by_id]
        if unknown:
            raise ValueError(f"{len(unknown)} predicted unit(s) missing from gold, e.g. {unknown[0]}")

        hyps = [by_id[i]["hypothesis"] for i in ids]
        refs = [gold_by_id[i].get(f"reference_{by_id[i]['target_lang']}") for i in ids]
        paired = [(h, r) for h, r in zip(hyps, refs) if r]
        results[cond] = {
            "n_units": len(ids),
            "n_references": len(paired),
            "chrf": compute_chrf([h for h, _ in paired], [r for _, r in paired]) if paired else None,
            "comet_kiwi": None,
            "vs_text_only": None,
        }
        if use_comet:
            comet[cond] = compute_comet_kiwi([gold_by_id[i]["gold_transcription"] for i in ids], hyps)
            results[cond]["comet_kiwi"] = float(np.mean(comet[cond]))

    for cond in comet:
        if cond != BASELINE and BASELINE in comet and len(ids) > 1:
            results[cond]["vs_text_only"] = paired_bootstrap_test(comet[cond], comet[BASELINE])
    return results


def print_results(results: Dict[str, Dict[str, Any]]) -> None:
    def fmt(value: Any, digits: int) -> str:
        return "n/a" if value is None else f"{value:.{digits}f}"

    print(f"{'Condition':<18} | {'Units':>5} | {'COMET-Kiwi':>10} | {'chrF++':>7} | {'Delta vs text':>13} | {'p (uncorr.)':>11}")
    for cond, r in results.items():
        test = r["vs_text_only"] or {}
        print(f"{cond:<18} | {r['n_units']:>5} | {fmt(r['comet_kiwi'], 4):>10} | {fmt(r['chrf'], 2):>7} | "
              f"{fmt(test.get('observed_delta'), 4):>13} | {fmt(test.get('p_value'), 4):>11}")


def log_to_wandb(results: Dict[str, Dict[str, Any]], project: str, entity: str = None) -> None:
    import wandb

    wandb.init(project=project, entity=entity, tags=["evaluation"])
    for cond, r in results.items():
        metrics = {"comet_kiwi": r["comet_kiwi"], "chrf": r["chrf"], **(r["vs_text_only"] or {})}
        wandb.log({f"{cond}/{k}": v for k, v in metrics.items() if v is not None})
    wandb.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description="Score translation predictions")
    parser.add_argument("--hypotheses", "--predictions", default="outputs/qwen2.5_vl_7b/predictions.json",
                        help="Predictions JSON written by src.pipelines.vlm_end_to_end.")
    parser.add_argument("--gold", "--data", default="data/annotations/pilot_samples.json",
                        help="Annotations JSON the predictions were made from.")
    parser.add_argument("--no_comet", action="store_true", help="Skip COMET-Kiwi (chrF++ only).")
    parser.add_argument("--wandb", action="store_true", help="Log results to Weights & Biases.")
    parser.add_argument("--wandb_project", default="comic-vlm-translation")
    parser.add_argument("--wandb_entity", default=None)
    args = parser.parse_args()

    try:
        with open(args.hypotheses, encoding="utf-8") as f:
            predictions = json.load(f)
        with open(args.gold, encoding="utf-8") as f:
            gold = json.load(f)
        results = evaluate(predictions, gold, use_comet=not args.no_comet)
    except (FileNotFoundError, ValueError) as e:
        parser.error(str(e))

    print_results(results)
    if args.wandb:
        log_to_wandb(results, args.wandb_project, args.wandb_entity)


if __name__ == "__main__":
    main()

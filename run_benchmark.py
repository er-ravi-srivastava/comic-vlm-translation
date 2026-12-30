"""
Benchmark runner: scores real model predictions for RQ1 (visual conditions).

RQ2 (phenomena), RQ3 (pipelines) and RQ4 (judges) need human annotations and
model inference that do not exist in this repository yet, so they are not reported.

Usage:
  python run_benchmark.py --predictions outputs/qwen2.5_vl_7b/predictions.json \
      --data data/annotations/pilot_forbidden_glamour.json
"""

from src.evaluation.compute_metrics import main

if __name__ == "__main__":
    main()
    print("\nRQ2, RQ3 and RQ4 are not computed: annotations and model inference are still missing.")

"""
Utility to clear all prior test runs in the W&B project for a clean slate.
"""
import argparse

import wandb

def clear_runs(confirmed: bool = False):
    api = wandb.Api()
    entity_project = "raviprakashshrivastav7-iiit-ranchi/comic-vlm-translation"
    try:
        runs = list(api.runs(entity_project))
        if not confirmed:
            print(f"Would permanently delete {len(runs)} run(s) from {entity_project}. Re-run with --yes to delete.")
            return
        count = 0
        for r in runs:
            r.delete()
            count += 1
        print(f"[SUCCESS] Successfully deleted {count} run(s) from W&B project: {entity_project}")
    except Exception as e:
        print(f"[NOTE] Could not list/delete runs: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Delete ALL runs in the W&B project.")
    parser.add_argument("--yes", action="store_true", help="Actually delete the runs.")
    clear_runs(parser.parse_args().yes)

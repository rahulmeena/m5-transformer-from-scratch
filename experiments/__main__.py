"""Run the original development experiments in their dependency order."""
import argparse
from importlib import import_module
from pathlib import Path
import sys

# The study scripts use sibling imports. Keep their namespace out of the main model package.
sys.path.insert(0, str(Path(__file__).resolve().parent))

STAGES = {
    "prepare": "scoring_cache",
    "encoder": "evaluate_encoder",
    "classes": "evaluate_categorical",
    "architectures": "evaluate_decoders",
    "calendar": "evaluate_calendar_mask",
    "outputs": "evaluate_sales_outputs",
    "threshold": "evaluate_tail_threshold",
    "heads": "evaluate_tail_attention",
    "tokens": "evaluate_input_and_loss",
    "weekday-prior": "evaluate_weekday_decoder",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    stage = parser.parse_args().stage
    module = import_module(STAGES[stage])
    if stage == "prepare":
        module.prepare()
    elif stage == "tokens":
        module.run(module.ARMS)
    else:
        module.run()


if __name__ == "__main__":
    main()

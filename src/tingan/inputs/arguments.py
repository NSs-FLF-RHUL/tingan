"""tingan inputs arguments."""

import argparse
import json
from pathlib import Path

from timellm.utils.tools import load_content
from torch import initial_seed

from tingan.utils import updates_str


def load_config(
    parser: argparse.ArgumentParser | None = None,
) -> argparse.ArgumentParser:
    """
    Load run configuration.

    The name of the config (JSON) file should be provided as CL argument
    with flag -i. All other arguments are read from the file.
    """
    if parser is None:
        parser = argparse.ArgumentParser()
    parser.add_argument(
        "-i",
        "--input_file",
        required=False,
        default="configs/timellm_config.json",
        type=str,
        help="Input file",
    )
    return parser


def interpret_config_file(args: argparse.Namespace) -> argparse.Namespace:
    """Add arguments in input_file to the Namespace."""
    if not hasattr(args, "input_file"):
        return args
    with Path(args.input_file).open() as f:
        args.__dict__.update(json.load(f))

    return args


def gp_config() -> argparse.ArgumentParser:
    """Parse arguments for the gp.py script."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--err",
        required=False,
        default=False,
        type=bool,
        help="Use TOAs errors in GP fit",
    )
    parser.add_argument(
        "--nu",
        required=False,
        default=1.5,
        type=float,
        help="Matérn smoothness parameter",
    )
    parser.add_argument(
        "--npred",
        required=False,
        default=200,
        type=int,
        help="Number of TOA predictions",
    )
    parser.add_argument(
        "--dpred",
        required=False,
        default=14,
        type=float,
        help="Days between predictions",
    )
    parser.add_argument(
        "--obs", required=False, default="jodrell", type=str, help="Observatory"
    )
    parser.add_argument(
        "--data_path", required=True, type=str, help="Path to data files"
    )
    parser.add_argument(
        "-d",
        "--display",
        action="store_true",
        help="If True, display figures in the GUI interface.",
    )

    return parser


TIMELLM_DEFAULTS = {
    "model": "TimeLLM",
    "data": "Pulsar",
    "llm_model": "LLAMA",
    "llm_dim": 4096,
    "prompt_domain": True,
    "content": None,
    "seasonal_patterns": None,
    "features": "S",
    "percent": 100,
    "seed": None,
}


def set_default_timellm_args(args: argparse.Namespace) -> argparse.Namespace:
    """Append default values if they weren't present in the input file."""
    args.__dict__.update(
        {
            timellm_input: timellm_default
            for timellm_input, timellm_default in TIMELLM_DEFAULTS.items()
            if not hasattr(args, timellm_input)
        }
    )

    if args.content is None:
        args.content = load_content(args)
    if args.seed is None:
        args.seed = initial_seed() % 2**32

    return args


def setting_str_from_args(args: argparse.Namespace) -> str:
    """
    Create a setting string from run arguments.

    :param args: run arguments.
    """
    d_updates_per_batch_str, d_updates_epochs_str = updates_str(
        args.d_updates_per_batch, args.d_updates_epochs
    )
    g_updates_per_batch_str, _ = updates_str(
        args.g_updates_per_batch, args.d_updates_epochs
    )

    return (
        f"{args.task_name}_"
        f"{args.model}_"
        f"{args.llm_model}_"
        f"{args.data}_"
        f"nr{args.skiprows}-{args.nrows}_"
        f"{d_updates_per_batch_str}_"
        f"{g_updates_per_batch_str}_"
        f"{d_updates_epochs_str}_"
        f"bs{args.batch_size}_"
        f"sl{args.seq_len}_"
        f"ll{args.label_len}_"
        f"pl{args.pred_len}_"
        f"ptl{args.patch_len}_"
        f"ll{args.llm_layers}_"
        f"do{args.dropout}_"
        f"sd{args.stride}_"
        f"lr{args.learning_rate}_"
        f"{args.lradj}_"
        f"ps{args.pct_start}_"
        f"dm{args.d_model}_"
        f"nh{args.n_heads}_"
        f"df{args.d_ff}_"
        f"eb{args.embed}_"
        f"ei{args.enc_in}_"
        f"se{args.seed}"
    )

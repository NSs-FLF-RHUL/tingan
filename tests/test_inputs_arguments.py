import argparse
import pathlib

import numpy as np
import pytest

import tingan.inputs.arguments as tia


def test_set_fixed() -> None:
    args = argparse.Namespace()
    args.content = "content"
    args.seed = 0
    tia.set_fixed_sim_with_timellm_args(args)
    assert args.model == "TimeLLM"
    assert args.data == "Pulsar"
    assert args.llm_dim == 4096
    assert args.prompt_domain
    assert args.features == "S"
    assert args.percent == 100


def test_setting_str() -> None:
    args = argparse.Namespace()
    args.task_name = "A"
    args.model = "B"
    args.llm_model = "C"
    args.data = "D"
    args.skiprows = 9
    args.nrows = 10
    args.d_updates_per_batch = [2]
    args.d_updates_epochs = [0]
    args.g_updates_per_batch = [3]
    args.batch_size = 8
    args.seq_len = 4
    args.label_len = 5
    args.pred_len = 6
    args.patch_len = 7
    args.llm_layers = 1
    args.dropout = 0.2
    args.stride = 12
    args.learning_rate = 1e-4
    args.lradj = "E"
    args.pct_start = 15
    args.d_model = 13
    args.n_heads = 14
    args.d_ff = 11
    args.embed = 16
    args.enc_in = 17
    args.seed = 18
    assert (
        tia.setting_str_from_args(args) == "A_B_C_D_nr9-10_2_3_0_bs8_sl4_ll5_pl6_ptl7_"
        "ll1_do0.2_sd12_lr0.0001_E_ps15_dm13_nh14_df11_eb16_ei17_se18"
    )


def test_gp_config_no_data_path() -> None:
    argv: list[str] = []
    parser = tia.gp_config()
    with pytest.raises(SystemExit, match="2"):
        parser.parse_args(argv)


def test_gp_config_err_false() -> None:
    argv = ["--data_path", "/test/"]
    parser = tia.gp_config()
    args = parser.parse_args(argv)
    assert not args.err


def test_gp_config_err_true() -> None:
    argv = ["--data_path", "/test/", "--err", "True"]
    parser = tia.gp_config()
    args = parser.parse_args(argv)
    assert args.err


def test_gp_config_nu_int() -> None:
    argv = ["--data_path", "/test/", "--nu", "2"]
    parser = tia.gp_config()
    args = parser.parse_args(argv)
    assert np.isclose(args.nu, 2.0)


def test_gp_config_default() -> None:
    argv = ["--data_path", "/test/"]
    parser = tia.gp_config()
    args = parser.parse_args(argv)
    assert args.nu == 1.5
    assert args.npred == 200
    assert args.dpred == 14
    assert args.obs == "jodrell"


def test_load_config() -> None:
    parser = tia.load_config()
    argv = [
        "--input_file",
        str(
            pathlib.Path(__file__).parent.parent.resolve()
            / "scripts/configs/timellm_config.json"
        ),
    ]
    parser.parse_args(argv)

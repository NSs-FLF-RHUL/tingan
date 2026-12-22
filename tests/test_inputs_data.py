import argparse
from pathlib import Path

import tingan.inputs.data as tid


def test_compute_path_data():
    args = argparse.Namespace()
    args.root_path = "root"
    args.data_path = "data"
    assert tid.compute_path_data(args) == Path("root/data")

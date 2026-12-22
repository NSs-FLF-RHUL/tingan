import io
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pytest
from pint.toa import get_TOAs

from tingan import datasets
from tingan._tests.fake_data import fake_concatenated_file


@pytest.mark.parametrize(
    "toas",
    [
        pytest.param([58000, 58500], id="list"),
        pytest.param(np.array([58000, 58500]), id="array"),
        pytest.param(
            get_TOAs(
                io.StringIO(
                    "FORMAT 1\n"
                    "58000.ft 1376.00000000 57999.999999999679810 2.02300 Hobart\n"
                    "58500.ft 1376.00000000 58499.999999999679701 7.04000 Hobart"
                )
            ),
            id="pint",
        ),
    ],
)
def test_toas_to_timellm_format_list(toas) -> None:
    """Test TOA conversion from MJD to timellm format."""
    time = datasets.toas_to_timellm_format(toas)
    np.testing.assert_array_equal(
        time,
        np.array(
            ["2017-09-04T00:00:00.000000000", "2019-01-17T00:00:00.000000000"],
            dtype="<U29",
        ),
    )


@pytest.fixture(scope="session")
def fake_json_par_file() -> Path:
    """Create a fake JSON pulsar par file in JBO format."""
    path = Path(mkdtemp())
    path = path / "J1928+1746"
    path.mkdir()
    file_path = path / "model_params.json"
    par_dict = {
        "pepoch": 55000,
        "F0": 1.0,
        "F1": 1e-13,
        "F2": 1e-25,
        "TNRedAmp": -9.5,
        "TNRedGam": -5.1,
        "TNRedLog": 0,
        "TNRedLog_factor": 2.0,
        "TNRedC": 400,
        "TNRedGam2": None,
        "TNRedAmp2": None,
        "omega": 0.0002,
        "epoch": 55000,
    }
    with file_path.open("w") as f:
        json.dump(par_dict, f)

    return path


def test_get_model_from_json(fake_json_par_file: Path) -> None:
    """Test conversion of pulsar JSON par file to standard par file."""
    m = datasets.get_model_from_json(fake_json_par_file, "GBT")
    assert m.PSR.value == "J1928+1746"
    assert m.F0.value == 1.0
    assert np.isclose(m.F1.value, 1e-13)
    assert np.isclose(m.F2.value, 1e-25)
    assert m.TNREDAMP.value == -9.5
    assert m.TNREDGAM.value == -5.1
    assert m.TNREDC.value == 400
    assert m.PHOFF.value == 0


def test_split_timpar_diff_len():
    pathtim = fake_concatenated_file(1, "FORMAT 1")
    pathpar = fake_concatenated_file(2, "PSRJ")
    with pytest.raises(ValueError, match="chunks but"):
        datasets.split_tim_and_par_files(pathtim, pathpar)


def test_split_timpar():
    pathtim = fake_concatenated_file(4, "FORMAT 1")
    pathpar = fake_concatenated_file(4, "PSRJ")
    n = datasets.split_tim_and_par_files(pathtim, pathpar)
    assert n == 4

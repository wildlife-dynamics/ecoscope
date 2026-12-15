import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("env_value", ["0", "warn"])
def test_platform_import_turns_on_copy_on_write(env_value):
    # Fresh interpreter: the test session already turns CoW on via ecoscope.init().
    env = os.environ | {"PANDAS_COPY_ON_WRITE": env_value}
    out = subprocess.run(
        [sys.executable, "-c", "import ecoscope.platform, pandas; print(pandas.options.mode.copy_on_write)"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip().splitlines()[-1] == "True"

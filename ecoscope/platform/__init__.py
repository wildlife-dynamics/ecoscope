import pandas as pd

# Validation hands tasks shallow copies, which only stay isolated from the caller under real CoW (not "warn").
pd.options.mode.copy_on_write = True

from . import tasks as tasks  # noqa: E402

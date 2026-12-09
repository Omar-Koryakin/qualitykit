import numpy as np


def plain(d):
    """Turn NumPy scalars into plain Python numbers so results print cleanly."""
    return {k: (v.item() if isinstance(v, np.generic) else v) for k, v in d.items()}

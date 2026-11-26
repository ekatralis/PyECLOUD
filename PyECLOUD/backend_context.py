# copyright ################################# #
# This file is part of the PyECLOUD Package.  #
# Copyright (c) CERN, 2011.                   #
# ########################################### #

import functools

import numpy as np
import numpy.random as np_random
import scipy.special
try:
    import cupy as cp
    import cupyx.scipy.special
except ImportError:
    cp = None


class BackendContext(object):
    def __init__(self, use_gpu):
        self.use_gpu = bool(use_gpu)
        if self.use_gpu and cp is None:
            raise ImportError('GPU mode requires cupy, which could not be imported.')
        self.array_backend = cp if self.use_gpu else np
        self.random_backend = cp.random if self.use_gpu else np_random
        self.special = cupyx.scipy.special if self.use_gpu else scipy.special
        self._fused = {}

    def to_numpy(self, values):
        if self.use_gpu:
            return cp.asnumpy(values)
        return np.asarray(values)

    def count_nonzero(self, values):
        return int(self.array_backend.count_nonzero(values))

    def sum_to_float(self, values):
        return float(self.array_backend.sum(values))

    def scalar_to_float(self, value):
        return float(value.item() if hasattr(value, 'item') else value)

    def any(self, values):
        return bool(self.array_backend.any(values).item())

    def repeat(self, values, repeats):
        # cupy.repeat does not support an array of repeats
        if not self.use_gpu:
            return np.repeat(values, repeats)
        offsets = cp.cumsum(repeats)
        total = int(offsets[-1]) if len(offsets) > 0 else 0
        return values[cp.searchsorted(offsets, cp.arange(total), side='right')]

    def fuse(self, func):
        """Bind an elementwise function `func(xp, *args)` to the array backend.
        On GPU the function is compiled into a single fused kernel."""
        if func not in self._fused:
            @functools.wraps(func)
            def bound(*args):
                return func(self.array_backend, *args)
            if self.use_gpu:
                fused = cp.fuse()(bound)
                # Python floats are weakly typed in cupy.fuse and expressions involving
                # only scalars lose precision: pass them as float64
                bound = lambda *args: fused(*(np.float64(a) if isinstance(a, float) else a for a in args))
            self._fused[func] = bound
        return self._fused[func]


def build_backend_context(use_gpu):
    return BackendContext(use_gpu)

"""Avoid refitting selected style points already present in native CV grids.

No estimator, hyperparameter, split, transform or weight rule changes. Native
grid keys include exact source, fit/valid IDs and training labels. Prewarming
only reorders a search the original baseline performs later in the same fit.
"""
import hashlib
from unittest.mock import patch

import numpy as np

from experiments.research.native import OriginalEnsemble
from experiments.research.protocol import ProtocolViolation, digest


class GridReuseOriginal(OriginalEnsemble):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.selected_grid_hits = 0
        self.reused_family_searches = 0

    def predict(self, targets, valid, seed):
        original_fit = self.native.fit_predict
        original_calibration = self.native.calibration
        original_search = self.native.select_family
        searches = {}

        def search(ctx, y, indices, local_seed):
            key = digest(dict(indices=np.asarray(indices).tolist(), seed=int(local_seed),
                labels=hashlib.sha256(np.asarray(y[indices], dtype=np.float64).tobytes()).hexdigest()))
            if key not in searches:
                searches[key] = original_search(ctx, y, indices, local_seed)
            else:
                self.reused_family_searches += 1
            return searches[key]

        def calibration(ctx, y, indices, local_seed, fixed=None):
            if fixed is None:
                search(ctx, y, indices, local_seed)
            return original_calibration(ctx, y, indices, local_seed, fixed=fixed)

        def fit(ctx, name, y, indices, rows, selected=None, return_model=False):
            if selected is not None and not return_model:
                signature = {**ctx['signature'], 'name':name,
                    'grid':self.native.configurations(self.native.SPECS[name]),
                    'fit':np.asarray(indices).tolist(), 'valid':np.asarray(rows).tolist(),
                    'labels_fit':hashlib.sha256(np.asarray(y[indices], dtype=np.float64).tobytes()).hexdigest()}
                path = ctx['cache']/'fits'/(self.native.stable_hash(signature)+'.npy')
                if path.exists():
                    grid = self.native.cached_grid(ctx, name, y, indices, rows)
                    choice = np.asarray(selected, dtype=np.int64)
                    if (grid.shape != (len(rows),5,len(signature['grid']))
                            or choice.shape != (5,) or np.any(choice<0)
                            or np.any(choice>=grid.shape[2]) or not np.isfinite(grid).all()):
                        raise ProtocolViolation('Existing selected native grid has incompatible dimensions')
                    self.selected_grid_hits += 1
                    return grid[:,np.arange(5),choice].copy(), None
            return original_fit(ctx, name, y, indices, rows, selected, return_model)

        # Native baseline prediction already uses process-local scoped patches
        # for metering. These outer patches are restored after its call exits.
        with patch.object(self.native, 'select_family', search), \
                patch.object(self.native, 'calibration', calibration), \
                patch.object(self.native, 'fit_predict', fit):
            return super().predict(targets, valid, seed)

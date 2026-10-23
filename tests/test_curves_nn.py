import numpy as np
import pandas as pd

from ucpred import config as C
from ucpred.curves_nn import inner_split
from ucpred.cv import PURGE_DAYS, load_folds


def test_inner_split_holds_out_one_year_with_purge(raw):
    starts = raw.train_cases["start"].reset_index(drop=True)
    row_of = {r: i for i, r in enumerate(raw.train_cases[C.ID_COL])}
    fold = next(f for f in load_folds("all") if f.name == "2018")
    tr = np.array([row_of[r] for r in fold.train_run_nos])
    inner_tr, inner_va = inner_split(starts, tr, 2017)
    assert set(inner_tr).isdisjoint(inner_va) and set(inner_tr) | set(inner_va) <= set(tr)
    assert (starts.iloc[inner_va].dt.year == 2017).all() and len(inner_va) > 300
    gap = starts.iloc[inner_tr].to_numpy()[:, None] - starts.iloc[inner_va].to_numpy()[None, :]
    assert np.abs(gap).min() > pd.Timedelta(days=PURGE_DAYS)

import numpy as np

from ucpred.stress import NEGATIVE_TOP, PERTURBATIONS, cheapest_hours, negative_cheapest, price_noise, scale


def _window(raw, builder, i=100):
    return builder.build_all(raw.train_cases.iloc[i : i + 1])[0]


def test_scale_multiplies_prices_and_water_values_only(raw, builder):
    w = _window(raw, builder)
    s = scale(w, None, k=2.0)
    np.testing.assert_allclose(s.price, 2 * w.price)
    np.testing.assert_allclose(s.water_value_end, 2 * w.water_value_end)
    np.testing.assert_array_equal(s.volume0, w.volume0)
    np.testing.assert_array_equal(s.inflow, w.inflow)


def test_negative_cheapest_moves_only_the_cheapest_hours_below_zero_in_order(raw, builder):
    w = _window(raw, builder)
    n = negative_cheapest(w, None)
    idx = cheapest_hours(w.price)
    assert len(idx) == 17
    rest = np.setdiff1d(np.arange(len(w.price)), idx)
    np.testing.assert_array_equal(n.price[rest], w.price[rest])
    assert n.price[idx].max() == NEGATIVE_TOP
    assert np.array_equal(np.argsort(n.price, kind="stable"), np.argsort(w.price, kind="stable"))


def test_price_noise_is_deterministic_per_generator_seed(raw, builder):
    w = _window(raw, builder)
    a = price_noise(w, np.random.default_rng([0, 5]))
    b = price_noise(w, np.random.default_rng([0, 5]))
    c = price_noise(w, np.random.default_rng([1, 5]))
    np.testing.assert_array_equal(a.price, b.price)
    assert not np.array_equal(a.price, c.price)
    assert np.all(np.sign(a.price) == np.sign(w.price))


def test_every_perturbation_keeps_the_window_shape(raw, builder):
    w = _window(raw, builder)
    for fn in PERTURBATIONS.values():
        p = fn(w, np.random.default_rng(0))
        assert p.price.shape == w.price.shape and p.run_no == w.run_no and p.start == w.start

from expkit.sample_size import (
    calculate_mde,
    calculate_power,
    calculate_sample_size_mean,
    calculate_sample_size_proportion,
)


def test_sample_size_proportion_positive():
    n = calculate_sample_size_proportion(baseline_rate=0.10, mde=0.02)

    assert n > 0


def test_sample_size_mean_positive():
    n = calculate_sample_size_mean(std_dev=10, mde=1)

    assert n > 0


def test_mde_and_power_are_reasonable():
    mde = calculate_mde(sample_size_per_group=1_000, std_dev=10)
    power = calculate_power(sample_size_per_group=1_000, effect_size=mde, std_dev=10)

    assert mde > 0
    assert 0.75 < power < 0.85

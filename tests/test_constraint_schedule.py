import pytest
from src.latent_constraint import schedule_strength


def test_constant():
    values = [schedule_strength(i, 50, mode="constant") for i in range(50)]
    assert all(value == 1.0 for value in values)


def test_decrease():
    values = [schedule_strength(i, 50, mode="decrease") for i in range(50)]
    assert values[0] == pytest.approx(1.0)
    assert values[-1] == pytest.approx(0.3)
    assert all(a >= b for a, b in zip(values[:-1], values[1:]))


def test_early30():
    values = [schedule_strength(i, 50, mode="early30") for i in range(50)]
    assert values[:15] == [1.0] * 15
    assert values[15:] == [0.0] * 35


def test_sigma_window():
    expected = {1.0: 0.0, 0.85: 0.0, 0.70: 0.5, 0.55: 1.0, 0.40: 0.5, 0.25: 0.0, 0.0: 0.0}

    for sigma, target in expected.items():
        value = schedule_strength(0, 50, mode="sigma_window", sigma=sigma)
        assert value == pytest.approx(target)


def test_sigma_window_requires_sigma():
    with pytest.raises(ValueError):
        schedule_strength(0, 50, mode="sigma_window")

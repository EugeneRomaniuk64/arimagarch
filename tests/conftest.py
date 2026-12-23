import pytest

from arimagarch import ARMAGARCH, simulate

AR1_GARCH11 = (1, 0, 1, 1)
AR1_GARCH11_PARAMS = (0.1, 0.05, 0.2, 0.1, 0.7)


@pytest.fixture(scope="session")
def y():
    """AR(1)-GARCH(1,1) sample shared by the read-only tests."""
    return simulate(1000, AR1_GARCH11_PARAMS, AR1_GARCH11, seed=3)


@pytest.fixture(scope="session")
def result(y):
    return ARMAGARCH(y, AR1_GARCH11).fit(optimized=False)

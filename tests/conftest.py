'''
@author: Michael

Shared pytest configuration for all tests of the project.
'''

from decimal import localcontext

import matplotlib
import pytest

# Never open plot windows during the tests.
matplotlib.use("Agg")


@pytest.fixture
def phase_precision():
    """ Evaluate reference expressions at the same precision as the numerical phases. """
    from phase.decimal_additional_functions import precision

    with localcontext(prec = precision):
        yield


@pytest.fixture(autouse = True)
def close_figures():
    yield
    import matplotlib.pyplot as mpl
    mpl.close("all")


# END OF FILE

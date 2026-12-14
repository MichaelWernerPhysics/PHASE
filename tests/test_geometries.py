'''
@author: Michael

Tests for the ready-made interferometer geometries (src/phase/geometries.py).
The phases of these interferometers are tested in test_numerical_interferometer.py.
'''

from collections.abc import Callable
from decimal import Decimal

import pytest
import scipy.constants as scp

from phase.classes import Interferometer
from phase.geometries import c, create_MZI, mach_zehnder

k_eff_Rb = Decimal(2 * scp.pi * 6.8 * 10 ** 9) / c  # [1/m]


@pytest.mark.parametrize("diamonds", [1, 2, 4])
def test_multi_diamond_geometry(diamonds):
    interferometer = create_MZI(time = Decimal("0.3"), diamonds = diamonds, N_LMT = 3, k_eff = k_eff_Rb)

    assert len(interferometer.time_intervals) == 2 * diamonds
    assert len(interferometer.upper_momentum) == len(interferometer.lower_momentum) == 2 * diamonds + 2
    assert len(interferometer.upper_internal_state) == len(interferometer.lower_internal_state) == 2 * diamonds + 2
    assert len(interferometer.pulses) == 2 * diamonds + 1
    assert interferometer.upper_momentum[:3] == [0, 3, 0]
    assert interferometer.lower_momentum[:3] == [0, 0, 3]
    assert interferometer.upper_momentum[-1] == interferometer.lower_momentum[-1] == 0
    # The single photon pulses set both the k-vector and the clock frequency k c.
    for index in range(len(interferometer.pulses)):
        assert interferometer.pulses[index].type == "Single_Photon"
        assert interferometer.pulses[index].k_vector == k_eff_Rb
        assert interferometer.pulses[index].detuning == 0

    assert interferometer.clock_frequency == k_eff_Rb * c


''' Each photon of a single photon transition changes the internal state. With an odd N_LMT, the arm with momentum is the arm in the excited state (clock transitions),
with an even N_LMT, both arms are back in the ground state after each pulse. '''
@pytest.mark.parametrize("N_LMT", [1, 3, 2, 4])
def test_internal_states_follow_the_number_of_photon_momenta(N_LMT: int) -> None:
    interferometer = create_MZI(time = Decimal("0.3"), diamonds = 3, N_LMT = N_LMT, k_eff = k_eff_Rb)

    for momentum, state in zip(interferometer.upper_momentum + interferometer.lower_momentum, interferometer.upper_internal_state + interferometer.lower_internal_state, strict = True):
        if N_LMT % 2 == 1:
            assert (momentum != 0) == (state == "e")

        else:
            assert state == "g"


''' Absorption (g -> e) kicks the atom along the light, stimulated emission (e -> g) against it, and each photon changes the internal state.
With an odd n, the kicked arm is in e between the pulses, and all pulses come from the laser of the given direction. With an even n, both arms are in g between the pulses:
The closing pulse kicks the lower arm (in g) against the direction of the first pulse, so its light comes from the other laser.
Note (previous version): With an even n, the kicked arm was in e between the pulses, and all pulses came from the same laser. '''
@pytest.mark.parametrize("n", [3, 2])
@pytest.mark.parametrize("direction, sign", [("Up", 1), ("Down", -1)])
def test_mach_zehnder_kicks_along_the_light(direction: str, sign: int, n: int) -> None:
    interferometer = mach_zehnder(T = 1, k_vector = k_eff_Rb, n = n, interaction_type = "Single_Photon", clock = True, direction = direction)

    if direction == "Up":
        other_direction = "Down"

    else:
        other_direction = "Up"

    directions = list[str | None]()
    for index in range(len(interferometer.pulses)):
        assert interferometer.pulses[index].type == "Single_Photon"
        directions.append(interferometer.pulses[index].direction)

    assert interferometer.upper_momentum == [0, n * sign, 0, 0]
    assert interferometer.lower_momentum == [0, 0, n * sign, 0]

    if n % 2 == 1:
        assert interferometer.upper_internal_state == ["g", "e", "g", "g"]
        assert interferometer.lower_internal_state == ["g", "g", "e", "g"]
        assert directions == [direction, direction, direction]

    else:
        assert interferometer.upper_internal_state == interferometer.lower_internal_state == ["g"] * 4
        assert directions == [direction, direction, other_direction]


''' The same for the multi-diamond geometry: With an even N_LMT, only the last pulse comes from the other laser. The pulses in between kick both arms (in g) in opposite directions,
the split pulses start with the arm that is kicked along the light (see split_lmt_pulses in numerical_interferometer.py). '''
@pytest.mark.parametrize("N_LMT", [3, 2])
@pytest.mark.parametrize("direction, sign", [("Up", 1), ("Down", -1)])
def test_create_MZI_kicks_along_the_light(direction: str, sign: int, N_LMT: int) -> None:
    interferometer = create_MZI(time = 1, diamonds = 2, N_LMT = N_LMT, k_eff = k_eff_Rb, direction = direction)

    if direction == "Up":
        other_direction = "Down"

    else:
        other_direction = "Up"

    directions = list[str | None]()
    for index in range(len(interferometer.pulses)):
        directions.append(interferometer.pulses[index].direction)

    assert interferometer.upper_momentum == [0, N_LMT * sign, 0, N_LMT * sign, 0, 0]
    assert interferometer.lower_momentum == [0, 0, N_LMT * sign, 0, N_LMT * sign, 0]

    if N_LMT % 2 == 1:
        assert directions == [direction] * 5

    else:
        assert directions == [direction] * 4 + [other_direction]


def test_create_MZI_rejects_unknown_direction() -> None:
    with pytest.raises(ValueError, match = "Up"):
        create_MZI(time = 1, diamonds = 1, N_LMT = 1, k_eff = k_eff_Rb, direction = "Sideways")


''' Two-photon pulses of mach_zehnder are Bragg pulses: The internal state of both arms stays "g". They have no light direction (fixed geometry of laser 1 and laser 2). '''
def test_two_photon_mach_zehnder_has_no_light_direction() -> None:
    interferometer = mach_zehnder(T = 1, k_vector = [k_eff_Rb / 2, k_eff_Rb / 2])

    assert len(interferometer.pulses) == 3
    for index in range(len(interferometer.pulses)):
        assert interferometer.pulses[index].type == "Bragg"
        assert interferometer.pulses[index].direction is None
        assert interferometer.pulses[index].k_vector == [k_eff_Rb / 2, k_eff_Rb / 2]

    assert interferometer.upper_internal_state == interferometer.lower_internal_state == ["g"] * 4


''' With clock = True, the kicked arm is in the excited state, i.e. the two-photon pulses change the internal state: They are Raman pulses. A Raman pulse changes the internal state
once, also with several photon momenta (n = 2), unlike single photon pulses. '''
@pytest.mark.parametrize("n", [1, 2])
def test_two_photon_clock_mach_zehnder_has_raman_pulses(n: int) -> None:
    interferometer = mach_zehnder(T = 1, k_vector = [k_eff_Rb / 2, k_eff_Rb / 2], n = n, clock = True)

    for index in range(len(interferometer.pulses)):
        assert interferometer.pulses[index].type == "Raman"
        assert interferometer.pulses[index].direction is None

    assert interferometer.upper_internal_state == ["g", "e", "g", "g"]


''' mach_zehnder knows the interaction types "Two_Photon" and "Single_Photon". The types "Bragg" and "Raman" of a LightPulse follow from clock. '''
@pytest.mark.parametrize("interaction_type", ["Bragg", "Raman", "single_photon"])
def test_mach_zehnder_rejects_unknown_interaction_type(interaction_type):
    with pytest.raises(ValueError, match = "\"Two_Photon\" or \"Single_Photon\""):
        mach_zehnder(T = 1, k_vector = [k_eff_Rb / 2, k_eff_Rb / 2], interaction_type = interaction_type)


def test_mach_zehnder_rejects_unknown_direction() -> None:
    with pytest.raises(ValueError, match = "Up"):
        mach_zehnder(T = 1, k_vector = k_eff_Rb, interaction_type = "Single_Photon", direction = "Sideways")


@pytest.mark.parametrize("geometry", [
    lambda **laser: mach_zehnder(T = 1, k_vector = k_eff_Rb, interaction_type = "Single_Photon", **laser),
    lambda **laser: create_MZI(time = 1, diamonds = 2, N_LMT = 1, k_eff = k_eff_Rb, **laser),
])
def test_geometries_pass_the_laser_geometry(geometry: Callable[..., Interferometer]) -> None:
    assert geometry().upper_laser_height == Decimal(11)
    assert geometry(lower_laser_height = -5, baseline = 20).upper_laser_height == Decimal(15)


# END OF FILE

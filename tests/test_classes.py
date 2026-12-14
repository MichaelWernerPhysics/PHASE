'''
@author: Michael

Tests for the classes of the project (src/phase/classes/classes.py).
'''

from datetime import datetime
from decimal import Decimal
from typing import Any

import numpy as np
import pytest
import scipy.constants as scp
from scipy.constants import astronomical_unit, hour

from phase.classes import (
    GGN_Noise_Model,
    GravWave,
    GW_strain,
    Interferometer,
    LightPulse,
    location,
    zeroGW,
)
from phase.decimal_additional_functions import pi

# ~~~~~~~~~~~~~~~~~~~~~~
# ~~~ Interferometer ~~~
# ~~~~~~~~~~~~~~~~~~~~~~

k_clock = Decimal(2 * scp.pi * 6.8 * 10 ** 9) / Decimal(scp.speed_of_light)  # Single photon k-vector [1/m]


def light_pulses(
        type = "Single_Photon",
        k_vector = k_clock,
        directions = (None, None, None)
    ):

    """ One LightPulse per entry of directions, all of the same type and k-vector, without detuning. """
    pulses = list[LightPulse]()
    for index in range(len(directions)):
        pulses.append(
            LightPulse(
                type = type,
                k_vector = k_vector,
                direction = directions[index],
                detuning = 0
            )
        )

    return pulses


def mzi_settings(**changes: Any) -> dict[str, Any]:
    settings: dict[str, Any] = dict(
        name = "MZI",
        time_intervals = [1, 1],
        upper_momentum = [0, 1, 0, 0],
        lower_momentum = [0, 0, 1, 0],
        upper_internal_state = ["g"] * 4,
        lower_internal_state = ["g"] * 4,
        pulses = light_pulses()
    )
    settings.update(changes)
    return settings


def test_interferometer_defaults():
    interferometer = Interferometer(**mzi_settings())

    assert interferometer.nucleon_number == 87
    assert interferometer.noise is None
    assert interferometer.upper_relaunches is None and interferometer.lower_relaunches is None
    assert float(interferometer.clock_frequency) == pytest.approx(2 * np.pi * 6.8 * 10 ** 9)
    assert len(interferometer.pulses) == 3
    # The lower laser (or retro-reflection mirror) at -1 m and the upper laser one baseline of 12 m above it.
    assert (interferometer.lower_laser_height, interferometer.baseline, interferometer.upper_laser_height) == (-1, 12, Decimal(11))


''' A LightPulse has no default type and k-vector. Without the finite speed of light, a single photon pulse needs no light direction, and the detuning is 0 by default.
The duration (the minimum time between two split LMT pulses, see split_lmt_pulses) is 1 us by default. '''
def test_light_pulse_defaults():
    light_pulse = LightPulse(type = "Single_Photon", k_vector = k_clock)

    assert light_pulse.direction is None
    assert light_pulse.detuning == 0
    assert light_pulse.duration == Decimal("1e-6")

    with pytest.raises(TypeError, match = "k_vector"):
        LightPulse(type = "Single_Photon")  # type: ignore[call-arg]

    with pytest.raises(TypeError, match = "type"):
        LightPulse(k_vector = k_clock)  # type: ignore[call-arg]


''' Single photon pulses transfer the momentum hbar k of one photon, Bragg and Raman pulses hbar (k_1 + k_2) of two counter-propagating photons. '''
def test_light_pulse_number_of_photons_and_effective_k_vector():
    k_1 = Decimal("8.05e6")
    k_2 = Decimal("8.06e6")

    single_photon = LightPulse(type = "Single_Photon", k_vector = k_clock, direction = "Up")
    bragg = LightPulse(type = "Bragg", k_vector = [k_1, k_2])
    raman = LightPulse(type = "Raman", k_vector = [k_1, k_2])

    assert single_photon.number_of_photons() == 1
    assert bragg.number_of_photons() == 2
    assert raman.number_of_photons() == 2
    assert single_photon.effective_k_vector() == k_clock
    assert bragg.effective_k_vector() == k_1 + k_2
    assert raman.effective_k_vector() == k_1 + k_2


''' The former two-photon type "Two_Photon" is split into "Bragg" (no change of the internal state) and "Raman" (change of the internal state). Bloch oscillations are not implemented yet. '''
@pytest.mark.parametrize("type", ["Two_Photon", "single_photon", "Bloch"])
def test_light_pulse_rejects_unknown_types(type):
    with pytest.raises(ValueError, match = "\"Single_Photon\", \"Bragg\" or \"Raman\""):
        LightPulse(type = type, k_vector = k_clock)


''' Two-photon pulses need the k-vectors of both beams, [k_1, k_2] with k_eff = k_1 + k_2. Single photon pulses need the k-vector of one photon. '''
@pytest.mark.parametrize("type, k_vector, message", [
    ("Bragg", 2 * k_clock, "k_vector = \\[k_1, k_2\\]"),
    ("Raman", 2 * k_clock, "k_vector = \\[k_1, k_2\\]"),
    ("Bragg", [k_clock, k_clock, k_clock], "k_vector = \\[k_1, k_2\\]"),
    ("Raman", [k_clock], "k_vector = \\[k_1, k_2\\]"),
    ("Single_Photon", [k_clock / 2, k_clock / 2], "not a list"),
])
def test_light_pulse_rejects_wrong_k_vectors(type, k_vector, message):
    with pytest.raises(ValueError, match = message):
        LightPulse(type = type, k_vector = k_vector)


''' The light direction of a single photon pulse is "Up" or "Down" (upper or lower case). Two-photon pulses have the fixed geometry of laser 1 (retro-reflected) and laser 2 (direct), i.e. no direction. '''
@pytest.mark.parametrize("type, k_vector, direction, message", [
    ("Single_Photon", k_clock, "Sideways", "\"Up\" or \"Down\""),
    ("Bragg", [k_clock / 2, k_clock / 2], "Up", "has to be None"),
    ("Raman", [k_clock / 2, k_clock / 2], "Down", "has to be None"),
])
def test_light_pulse_rejects_invalid_directions(type, k_vector, direction, message):
    with pytest.raises(ValueError, match = message):
        LightPulse(type = type, k_vector = k_vector, direction = direction)


''' The duration of a LightPulse is the minimum time between two pulses and has to be positive. '''
@pytest.mark.parametrize("duration", [0, -1e-6])
def test_light_pulse_rejects_non_positive_durations(duration):
    with pytest.raises(ValueError, match = "has to be positive"):
        LightPulse(type = "Bragg", k_vector = [k_clock / 2, k_clock / 2], duration = duration)


def test_upper_laser_height_is_one_baseline_above_the_lower_laser() -> None:
    interferometer = Interferometer(**mzi_settings(lower_laser_height = Decimal("-2.5"), baseline = 30.25))

    assert interferometer.upper_laser_height == Decimal("27.75")


@pytest.mark.parametrize("baseline", [0, -5])
def test_interferometer_rejects_non_positive_baseline(baseline: int) -> None:
    with pytest.raises(ValueError, match = "baseline"):
        Interferometer(**mzi_settings(baseline = baseline))


''' For P pulses (length of pulses): P + 1 momentum and internal state entries per arm and P - 1 time intervals between consecutive pulses.
The propagation after the last pulse is the detection_time of numerical_phases, i.e. time_intervals has no entry for it (also no 0). '''
@pytest.mark.parametrize("changes, message", [
    (dict(upper_internal_state = ["g"] * 3), "upper_internal_state has 3"),
    (dict(lower_momentum = [0, 0, 1]), "lower_momentum has 3"),
    (dict(pulses = light_pulses(directions = (None, None, None, None))), "upper_momentum has 4"),
    (dict(time_intervals = [1, 1, 0]), "time_intervals needs 2 entries"),
    (dict(time_intervals = [1]), "time_intervals needs 2 entries"),
])
def test_interferometer_rejects_inconsistent_lists(changes, message):
    with pytest.raises(ValueError, match = message):
        Interferometer(**mzi_settings(**changes))


def clock_mzi(
        upper_momentum,
        lower_momentum,
        directions,
        type = "Single_Photon"
    ):

    """ Clock MZI: the kicked arm is in the excited state. Two-photon pulses (Bragg, Raman) get the beams [k / 2, k / 2] and no direction. """
    if type == "Single_Photon":
        k_vector: Decimal | list[Decimal] = k_clock

    else:
        k_vector = [k_clock / 2, k_clock / 2]

    return Interferometer(
        name = "Clock MZI",
        time_intervals = [1, 1],
        upper_momentum = upper_momentum,
        lower_momentum = lower_momentum,
        upper_internal_state = ["g", "e", "g", "g"],
        lower_internal_state = ["g", "g", "e", "g"],
        pulses = light_pulses(
            type = type,
            k_vector = k_vector,
            directions = directions
        )
    )


''' Absorption (g -> e) kicks the atom along the light, stimulated emission (e -> g) against it. A clock MZI that kicks the excited arm up therefore needs light travelling up in every pulse,
the mirrored MZI light travelling down. The direction is case-insensitive. Pulses without direction are not checked: the direction is only needed with the finite speed of light,
and numerical_phases asks for it there. Raman pulses have no direction. '''
def test_interferometer_accepts_consistent_light_directions():
    upward = clock_mzi(upper_momentum = [0, 1, 0, 0], lower_momentum = [0, 0, 1, 0], directions = ("Up", "Up", "Up"))
    downward = clock_mzi(upper_momentum = [0, -1, 0, 0], lower_momentum = [0, 0, -1, 0], directions = ("down", "Down", "DOWN"))
    partly_without_direction = clock_mzi(upper_momentum = [0, 1, 0, 0], lower_momentum = [0, 0, 1, 0], directions = ("Up", None, "Up"))
    raman = clock_mzi(upper_momentum = [0, 1, 0, 0], lower_momentum = [0, 0, 1, 0], directions = (None, None, None), type = "Raman")

    assert upward.pulses[2].direction == "Up"
    assert downward.pulses[2].direction == "DOWN"
    assert partly_without_direction.pulses[1].direction is None
    assert raman.pulses[0].type == "Raman"


@pytest.mark.parametrize("pulse", [0, 1, 2])
def test_interferometer_rejects_light_direction_against_the_kick(pulse):
    directions = ["Up", "Up", "Up"]
    directions[pulse] = "Down"

    with pytest.raises(ValueError, match = "the direction of pulse " + str(pulse) + " is Down"):
        clock_mzi(upper_momentum = [0, 1, 0, 0], lower_momentum = [0, 0, 1, 0], directions = directions)


''' A Bragg pulse keeps the internal state of both arms: two-photon pulses that change it are Raman pulses. '''
def test_interferometer_rejects_bragg_pulses_that_change_the_internal_state():
    with pytest.raises(ValueError, match = "Pulse 0 is a Bragg pulse, but changes the internal state"):
        clock_mzi(upper_momentum = [0, 1, 0, 0], lower_momentum = [0, 0, 1, 0], directions = (None, None, None), type = "Bragg")


''' A Raman pulse changes the internal state of at least one arm: two-photon pulses that keep it are Bragg pulses. '''
def test_interferometer_rejects_raman_pulses_that_keep_the_internal_state():
    with pytest.raises(ValueError, match = "Pulse 0 is a Raman pulse, but changes the internal state of neither arm"):
        Interferometer(**mzi_settings(pulses = light_pulses(type = "Raman", k_vector = [k_clock / 2, k_clock / 2])))


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# ~~~ Gravitational waves ~~~
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

def test_zero_gravitational_wave_has_no_strain():
    for time in [0, 0.3, 17]:
        assert GW_strain(gw = zeroGW, time = time) == 0


''' Default phase offset pi/2: s(t) = h cos(2 pi f t). The float phase offset np.pi / 2 limits the precision to ~1e-16 h. '''
def test_gravitational_wave_strain():
    strain = Decimal("1e-20")
    gw = GravWave(frequency = 2, strain = strain)
    tolerance = strain * Decimal("1e-15")

    assert abs(GW_strain(gw = gw, time = 0) - strain) < tolerance
    assert abs(GW_strain(gw = gw, time = Decimal(1) / 8)) < tolerance                   # Quarter period
    assert abs(GW_strain(gw = gw, time = Decimal(1) / 4) + strain) < tolerance          # Half period
    assert abs(GW_strain(gw = gw, time = Decimal("0.13")) - GW_strain(gw = gw, time = Decimal("3.13"))) < tolerance  # Periodicity


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~
# ~~~ Further containers ~~~
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~


def test_ggn_noise_model_draws_seed_if_none_given():
    seed = GGN_Noise_Model(type = "NLNM", frequencies = np.array([0.1]), rng = None).rng

    assert isinstance(seed, int)
    assert 0 <= seed < 2 ** 32
    assert GGN_Noise_Model(type = "NLNM", frequencies = np.array([0.1]), rng = 17).rng == 17
    assert GGN_Noise_Model().model == "underground"


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# ~~~ Sun and Moon positions ~~~
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

''' Hannover at the vernal equinox 2024: The Sun culminates at about 90° - 52.4° = 37.6°. '''
@pytest.mark.slow
def test_sun_and_moon_positions_in_hannover():
    hannover = location(starttime = datetime(2024, 3, 20, 10, 0, 0), location_lon = 9.7, location_lat = 52.4, name = "Hannover", length = 4 * hour, resolution = hour)

    assert len(hannover.alt) == len(hannover.distance) == len(hannover.moonalt) == len(hannover.moondistance) == 4
    assert max(hannover.alt) == pytest.approx(90 - 52.4, abs = 1.5)
    assert all(0.983 < distance / astronomical_unit < 1.017 for distance in hannover.distance)
    assert all(356 * 10 ** 6 < distance < 407 * 10 ** 6 for distance in hannover.moondistance)


@pytest.mark.usefixtures("phase_precision")
def test_decimal_pi_is_used_for_gravitational_waves():
    assert abs(pi() - Decimal("3.14159265358979323846264338327950288419716939937510")) < Decimal("1e-43")


# END OF FILE

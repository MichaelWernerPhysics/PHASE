'''
@author: Michael

Tests for the numerical interferometer (src/phase/numerical_interferometer.py).

The central check: A Mach-Zehnder interferometer (MZI) in a homogeneous gravitational field has the phase -N k g T^2.
Dividing the numerical phase by -N k T^2 therefore has to give back the local g of the gravitational model, up to small correction terms (finite speed of light, gravity gradients, ...).
'''

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, getcontext, localcontext
from typing import Any

import numpy as np
import pytest
import scipy.constants as scp

import phase.gravitational_model.gravitational_model as gm
import phase.laser_phase_noise_model.laser_phase_noise_model as lpn
import phase.numerical_interferometer as ni
from phase.classes import (
    GGN_Noise_Model,
    GravWave,
    Interferometer,
    LightPulse,
    StanfordMassSimplified,
    TestMass as TungstenTestMass,  # Renamed, so that pytest does not try to collect it as a test class.
)
from phase.decimal_additional_functions import precision
from phase.geometries import create_MZI, mach_zehnder
from phase.gravitational_model import DEFAULT_G, DEFAULT_GRAVITY_GRADIENT, GravityModel
from phase.laser_phase_noise_model import phase_noise
from phase.numerical_interferometer import (
    num_phase_with_origin,
    numerical_differential_interferometer,
    numerical_phases,
    numerical_same_interferometer_height_difference,
    plot_trajectories,
)

pytestmark = pytest.mark.usefixtures("phase_precision")

''' Define some constants. '''
c = Decimal(scp.speed_of_light)
with localcontext(prec = precision):
    k_clock = Decimal(2 * scp.pi * 6.8 * 10 ** 9) / c    # Single photon k-vector used in the old tests [1/m]
k_Rb = Decimal(4 * scp.pi / (780 * 10 ** -9))            # Two-photon k_eff of Rubidium at 780 nm, for Bragg and Raman pulses [1/m]
k_Sr = Decimal(2 * scp.pi / (698 * 10 ** -9))            # Single photon k-vector of the Sr clock transition (698 nm) [1/m]


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# ~~~ Interferometer Geometries ~~~
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

def light_pulses(
        number: int,
        type: str,
        k_vector: Decimal | list[Decimal],
        direction: str | None = None
    ) -> list[LightPulse]:

    """ number light pulses of the same type, k-vector and light direction, without detuning. Each pulse is its own LightPulse object, s.t. a test can change one of them. """
    pulses = list[LightPulse]()
    for _ in range(number):
        pulses.append(
            LightPulse(
                type = type,
                k_vector = k_vector,
                direction = direction,
                detuning = 0
            )
        )

    return pulses


def mzi(
        T: Decimal | float | int = 1,
        n: int = 1,
        interaction_type: str = "Single_Photon",
        clock: bool = False,
        nucleon_number: int = 87,
        k_vector: Decimal | list[Decimal] = k_clock,
        lower_laser_height: Decimal | float | int = -1,
        baseline: Decimal | float | int = 12
    ) -> Interferometer:

    """ Mach-Zehnder interferometer with pulse separation T and n photon momenta per beam splitter. If clock = True, the kicked arm is in the excited state.
    Single photon pulses come from the lower laser (light travelling up), s.t. the absorption g -> e kicks the atom up and the stimulated emission e -> g kicks it down.
    Each photon of a single photon pulse changes the internal state, so with the finite speed of light, clock = True needs an odd n (mach_zehnder in geometries.py also covers even n),
    and clock = False is rejected. Without it, the photon momenta of clock = False are imprinted in a single instant without a change of the internal state.
    interaction_type "Two_Photon" gives Raman pulses if clock = True and Bragg pulses otherwise.
    The atoms have to stay between the lasers: Tests that launch them far up or down use a larger baseline. """
    if interaction_type == "Single_Photon":
        pulse_type = "Single_Photon"
        direction: str | None = "Up"

    elif clock:
        pulse_type = "Raman"
        direction = None

    else:
        pulse_type = "Bragg"
        direction = None

    return Interferometer(
        name = "MZI",
        time_intervals = [T, T],
        upper_momentum = [0, n, 0, 0],
        lower_momentum = [0, 0, n, 0],
        upper_internal_state = ["g", "e", "g", "g"] if clock else ["g"] * 4,
        lower_internal_state = ["g", "g", "e", "g"] if clock else ["g"] * 4,
        pulses = light_pulses(
            number = 3,
            type = pulse_type,
            k_vector = k_vector,
            direction = direction
        ),
        nucleon_number = nucleon_number,
        lower_laser_height = lower_laser_height,
        baseline = baseline
    )


def mirrored_clock_mzi(T: Decimal | float | int = 1) -> Interferometer:

    """ Clock MZI with the light coming from the upper laser (travelling down): The absorption g -> e kicks the "upper" arm down, i.e. it is the spatially lower arm. """
    return Interferometer(
        name = "Mirrored clock MZI",
        time_intervals = [T, T],
        upper_momentum = [0, -1, 0, 0],
        lower_momentum = [0, 0, -1, 0],
        upper_internal_state = ["g", "e", "g", "g"],
        lower_internal_state = ["g", "g", "e", "g"],
        pulses = light_pulses(
            number = 3,
            type = "Single_Photon",
            k_vector = k_clock,
            direction = "Down"
        )
    )


def clock_mzi(T: Decimal | float | int, direction: str) -> Interferometer:
    return mzi(T = T, n = 1, clock = True) if direction == "Up" else mirrored_clock_mzi(T = T)


def swapped_mzi(
        T: Decimal | float | int = 1,
        clock: bool = False
    ) -> Interferometer:

    """ The same MZI as above (n = 1), but upper and lower arm are exchanged. """
    if clock:
        upper_internal_state = ["g", "g", "e", "g"]
        lower_internal_state = ["g", "e", "g", "g"]

    else:
        upper_internal_state = ["g"] * 4
        lower_internal_state = ["g"] * 4

    return Interferometer(
        name = "Swapped MZI",
        time_intervals = [T, T],
        upper_momentum = [0, 0, 1, 0],
        lower_momentum = [0, 1, 0, 0],
        upper_internal_state = upper_internal_state,
        lower_internal_state = lower_internal_state,
        pulses = light_pulses(
            number = 3,
            type = "Single_Photon",
            k_vector = k_clock,
            direction = "Up"
        )
    )


def total_phase(**kwargs: Any) -> Decimal:

    """ Sum of propagation, separation and kick phase. Default: Homogeneous field, no FSL, no Doppler effect, launched with 10 m/s from z = 0. """
    settings: dict[str, Any] = dict(
        initial_height = 0,
        initial_velocity = 10,
        gravity_model = "homogeneous",
        include_FSL_contribution = False,
        include_Doppler_effect = False,
    )
    settings.update(kwargs)
    phases = numerical_phases(**settings)
    return phases[0] + phases[1] + phases[2]


def g_estimate(
        phase: Decimal,
        n: int,
        k: Decimal,
        T: Decimal | float | int,
        diamonds: int = 1
    ) -> Decimal:

    """ Invert phase = - Q N k g T^2 for g. """
    return - phase / (diamonds * n * k * Decimal(T) ** 2)


def relative_deviation(
        value: Decimal,
        reference: Decimal
    ) -> float:

    return float(abs(value / reference - 1))


# ~~~~~~~~~~~~~~~~~~~~~~~~
# ~~~ Helper functions ~~~
# ~~~~~~~~~~~~~~~~~~~~~~~~

def test_photon_trajectory():
    assert ni.photon_trajectory(start_height = Decimal(1), direction = "up", time_step = Decimal(2)) == Decimal(1) + 2 * c
    assert ni.photon_trajectory(start_height = Decimal(1), direction = "down", time_step = Decimal(2)) == Decimal(1) - 2 * c


def test_photon_trajectory_rejects_unknown_direction():
    with pytest.raises(ValueError):
        ni.photon_trajectory(start_height = Decimal(1), direction = "sideways", time_step = Decimal(2))


''' In a homogeneous field, one step of atom_step is the exact free fall z + v dt - g dt^2 / 2, v - g dt, for any step length.
Note (previous version): The test called atom_trajectory and atom_velocity, which atom_step replaces. '''
@pytest.mark.parametrize("time_step", [Decimal("1e-3"), Decimal("0.5"), Decimal(2)])
def test_atom_step_is_free_fall(time_step):
    start_height = Decimal("1.5")
    start_velocity = Decimal(7)

    height_and_velocity = ni.atom_step(
        start_height = start_height,
        start_velocity = start_velocity,
        model = "homogeneous",
        time_step = time_step,
        absolute_time = Decimal(0),
        additional_acceleration = Decimal(0)
    )

    assert height_and_velocity[0] == start_height + start_velocity * time_step - DEFAULT_G * time_step ** 2 / 2
    assert height_and_velocity[1] == start_velocity - DEFAULT_G * time_step


''' One step of atom_step is a step of the velocity Verlet method. In the constant gradient g(z) = g0 - Gamma z (DEFAULT_G, DEFAULT_GRAVITY_GRADIENT), the exact motion is
z(t) = g0 / Gamma + (z0 - g0 / Gamma) cosh(w t) + v0 / w sinh(w t) and v(t) = (z0 - g0 / Gamma) w sinh(w t) + v0 cosh(w t), with w = sqrt(Gamma).
The error of one step dt is of third order: Gamma v0 dt^3 / 6 for the height (atom_step holds the acceleration at its start value) and Gamma g(z0) dt^3 / 12 for the velocity
(atom_step takes the mean of the accelerations at both ends, the trapezoidal rule), i.e. 3.6e-15 m and 2.5e-15 m/s for dt = 1 ms.
The numerical errors agree with them to 3.5e-4 (height, the next order is - g dt / (4 v0) relative) and 1e-9 (velocity).
Note (previous version): In the free propagation, the velocity used the acceleration at the height after the step. Its error was - Gamma v0 dt^2 / 2 per step,
i.e. of second order (- 1.1e-11 m/s for dt = 1 ms), and the trajectories after a fixed time were first order in dt. '''
@pytest.mark.parametrize("time_step", [Decimal(10) ** -3, Decimal(5) * Decimal(10) ** -4, Decimal(25) * Decimal(10) ** -5])
def test_atom_step_is_velocity_verlet_in_a_gravity_gradient(time_step):
    start_height = Decimal("1.5")
    start_velocity = Decimal(7)

    """ Exact motion in the constant gradient. """
    w = DEFAULT_GRAVITY_GRADIENT.sqrt()
    cosh = ((w * time_step).exp() + (- w * time_step).exp()) / 2
    sinh = ((w * time_step).exp() - (- w * time_step).exp()) / 2
    exact_height = DEFAULT_G / DEFAULT_GRAVITY_GRADIENT + (start_height - DEFAULT_G / DEFAULT_GRAVITY_GRADIENT) * cosh + start_velocity / w * sinh
    exact_velocity = (start_height - DEFAULT_G / DEFAULT_GRAVITY_GRADIENT) * w * sinh + start_velocity * cosh

    """ One step of the code. """
    height_and_velocity = ni.atom_step(
        start_height = start_height,
        start_velocity = start_velocity,
        model = "constant gradient",
        time_step = time_step,
        absolute_time = Decimal(0),
        additional_acceleration = Decimal(0)
    )
    end_height = height_and_velocity[0]
    end_velocity = height_and_velocity[1]

    height_error = DEFAULT_GRAVITY_GRADIENT * start_velocity * time_step ** 3 / 6
    velocity_error = DEFAULT_GRAVITY_GRADIENT * (DEFAULT_G - DEFAULT_GRAVITY_GRADIENT * start_height) * time_step ** 3 / 12

    assert relative_deviation(value = exact_height - end_height, reference = height_error) < 10 ** -3
    assert relative_deviation(value = exact_velocity - end_velocity, reference = velocity_error) < 10 ** -6


''' Note (previous version): The flight time was searched in steps down to 1e-37 s, and the test allowed 1e-36 s. '''
def test_photon_travel_time_through_full_baseline():
    travel_time = ni.propagation_time_photon_full_baseline(height_upper = Decimal(11), height_lower = Decimal(-1))

    assert abs(travel_time - Decimal(12) / c) < Decimal("1e-50")


''' A photon meets a falling atom. The interaction time is the root of a quadratic equation, which photon_atom_interaction_time solves in a form without cancellation.
The test takes the textbook form of the root, which loses about 15 digits by cancellation, at 80 digits. Both agree to 4e-53 s (the 45 digits of the phases).
Note (previous version): photon_atom_interaction_time searched the root in steps down to 1e-37 s, and the test allowed 1e-36 s. '''
def test_photon_atom_interaction_time_downwards_photon():
    laser_height, atom_height, atom_velocity = Decimal(11), Decimal(5), Decimal(3)

    # laser_height - c t = atom_height + atom_velocity t - g t^2 / 2
    with localcontext(prec = 80):
        a, b, c0 = DEFAULT_G / 2, - (c + atom_velocity), laser_height - atom_height
        exact_time = (- b - (b * b - 4 * a * c0).sqrt()) / (2 * a)

    numerical_time = ni.photon_atom_interaction_time(photon_start_height = laser_height, light_direction = "down", target_height = atom_height, target_velocity = atom_velocity, trajectory_gravity_model = "homogeneous")

    assert abs(numerical_time - exact_time) < Decimal("1e-50")


def test_photon_atom_interaction_time_upwards_photon():
    mirror_height, atom_height, atom_velocity = Decimal(-1), Decimal(5), Decimal(3)

    # mirror_height + c t = atom_height + atom_velocity t - g t^2 / 2
    with localcontext(prec = 80):
        a, b, c0 = DEFAULT_G / 2, c - atom_velocity, mirror_height - atom_height
        exact_time = (- b + (b * b - 4 * a * c0).sqrt()) / (2 * a)

    numerical_time = ni.photon_atom_interaction_time(photon_start_height = mirror_height, light_direction = "up", target_height = atom_height, target_velocity = atom_velocity, trajectory_gravity_model = "homogeneous")

    assert abs(numerical_time - exact_time) < Decimal("1e-50")


''' light_travel_step in a gravity gradient against the exact motion, for the light travel times of 30 m and 200 m of light path. With the accelerations at the start, in the middle
and at the end of the step, the height agrees to the 45 digits (here 1e-43 m), and the velocity misses only - Gamma^2 v dt^4 / 72 from the height in the middle of the step
(see light_travel_mid_acceleration), i.e. - 1.3e-40 m/s and - 2.7e-37 m/s, to 6e-5 and 4e-8.
Note (previous version): The light travel steps used atom_step (velocity Verlet), which misses Gamma v dt^3 / 6 of the height and Gamma g dt^3 / 12 of the velocity,
here 5.1e-27 m and 2.5e-27 m/s (30 m) and 1.5e-24 m and 7.6e-25 m/s (200 m). '''
@pytest.mark.parametrize("time_step", [Decimal(10) ** -7, Decimal("6.7") * Decimal(10) ** -7])
def test_light_travel_step_in_a_gravity_gradient(time_step):
    start_height = Decimal(10)
    start_velocity = Decimal(10)

    """ Exact motion in the constant gradient. """
    with localcontext(prec = 80):
        w = DEFAULT_GRAVITY_GRADIENT.sqrt()
        cosh = ((w * time_step).exp() + (- w * time_step).exp()) / 2
        sinh = ((w * time_step).exp() - (- w * time_step).exp()) / 2
        exact_height = DEFAULT_G / DEFAULT_GRAVITY_GRADIENT + (start_height - DEFAULT_G / DEFAULT_GRAVITY_GRADIENT) * cosh + start_velocity / w * sinh
        exact_velocity = (start_height - DEFAULT_G / DEFAULT_GRAVITY_GRADIENT) * w * sinh + start_velocity * cosh
        velocity_error = - DEFAULT_GRAVITY_GRADIENT ** 2 * start_velocity * time_step ** 4 / 72

    height_and_velocity = ni.light_travel_step(
        start_height = start_height,
        start_velocity = start_velocity,
        model = "constant gradient",
        time_step = time_step,
        absolute_time = Decimal(0),
        additional_acceleration = Decimal(0)
    )

    assert abs(height_and_velocity[0] - exact_height) < Decimal("1e-42")
    assert relative_deviation(value = height_and_velocity[1] - exact_velocity, reference = velocity_error) < 10 ** -3


''' In a homogeneous field without test masses, the corrections of light_travel_step vanish exactly, and it gives the same numbers as atom_step. '''
@pytest.mark.parametrize("time_step", [Decimal(10) ** -7, Decimal(10) ** -3])
def test_light_travel_step_is_atom_step_in_a_homogeneous_field(time_step):
    settings: dict[str, Any] = dict(
        start_height = Decimal(10),
        start_velocity = Decimal(10),
        model = "homogeneous",
        time_step = time_step,
        absolute_time = Decimal(0),
        additional_acceleration = Decimal(0)
    )
    light_travel = ni.light_travel_step(**settings)
    velocity_verlet = ni.atom_step(**settings)

    assert light_travel[0] == velocity_verlet[0]
    assert light_travel[1] == velocity_verlet[1]


''' In a gravity gradient, photon_atom_interaction_time lets the photon meet the atom where light_travel_step puts it, and numerical_phases places the atom with this step.
Both agree to the 45 digits (here 2e-43 m). The travel time agrees with the exact meeting time (Newton's method on the exact motion, at 80 digits) to 1.1e-51 s,
for 30 m and 200 m of light path, up and down.
Note (previous version): The search stepped down to 1e-37 s along many atom_step steps and found the exact meeting time to 1e-37 s. numerical_phases then placed the atom
with a single atom_step (velocity Verlet) over the travel time, which misses Gamma v t^3 / 6 of the height: Photon and placed atom were 5.1e-27 m (30 m) and 1.5e-24 m (200 m) apart. '''
@pytest.mark.parametrize("direction", ["up", "down"])
@pytest.mark.parametrize("light_path", [30, 200])
def test_photon_atom_interaction_time_in_a_gravity_gradient(direction, light_path):
    atom_height = Decimal(10)
    atom_velocity = Decimal(10)
    if direction == "up":
        photon_height = atom_height - light_path
        direction_value = 1

    else:
        photon_height = atom_height + light_path
        direction_value = -1

    travel_time = ni.photon_atom_interaction_time(
        photon_start_height = photon_height,
        light_direction = direction,
        target_height = atom_height,
        target_velocity = atom_velocity,
        trajectory_gravity_model = "constant gradient"
    )

    """ The photon meets the atom at the height of light_travel_step over the travel time. """
    height_and_velocity = ni.light_travel_step(
        start_height = atom_height,
        start_velocity = atom_velocity,
        model = "constant gradient",
        time_step = travel_time,
        absolute_time = Decimal(0),
        additional_acceleration = Decimal(0)
    )
    photon_height_at_meeting = ni.photon_trajectory(start_height = photon_height, direction = direction, time_step = travel_time)

    assert abs(photon_height_at_meeting - height_and_velocity[0]) < Decimal("1e-40")

    """ Exact meeting time in the constant gradient, by Newton's method from the travel time. """
    with localcontext(prec = 80):
        w = DEFAULT_GRAVITY_GRADIENT.sqrt()
        exact_time = travel_time
        for _ in range(3):
            cosh = ((w * exact_time).exp() + (- w * exact_time).exp()) / 2
            sinh = ((w * exact_time).exp() - (- w * exact_time).exp()) / 2
            exact_height = DEFAULT_G / DEFAULT_GRAVITY_GRADIENT + (atom_height - DEFAULT_G / DEFAULT_GRAVITY_GRADIENT) * cosh + atom_velocity / w * sinh
            exact_velocity = (atom_height - DEFAULT_G / DEFAULT_GRAVITY_GRADIENT) * w * sinh + atom_velocity * cosh
            exact_photon_height = photon_height + direction_value * c * exact_time
            exact_time = exact_time - (exact_photon_height - exact_height) / (direction_value * c - exact_velocity)

        deviation = exact_time - travel_time

    assert abs(deviation) < Decimal("1e-49")


''' With a test mass, the search and the placement see the same accelerations: The photon meets the atom where light_travel_step puts it (to the 45 digits),
here with the simplified Stanford mass at 4 m, the atom at 3.5 m and 10 m and 30 m of light path.
Note (previous version): The search left out test masses, the placement did not. The photon missed the placed atom by about the test mass acceleration times t^2 / 2,
here 1.8e-25 m (10 m) and 1.6e-24 m (30 m). '''
@pytest.mark.parametrize("light_path", [10, 30])
def test_photon_atom_interaction_time_with_a_test_mass(light_path):
    test_mass = TungstenTestMass(experiment = StanfordMassSimplified(), radial_distance = 0.0)
    atom_height = Decimal("3.5")
    atom_velocity = Decimal(10)
    photon_height = atom_height - light_path

    travel_time = ni.photon_atom_interaction_time(
        photon_start_height = photon_height,
        light_direction = "up",
        target_height = atom_height,
        target_velocity = atom_velocity,
        trajectory_gravity_model = "constant gradient",
        test_mass = test_mass,
        tungsten_positions = [4.0]
    )
    height_and_velocity = ni.light_travel_step(
        start_height = atom_height,
        start_velocity = atom_velocity,
        model = "constant gradient",
        time_step = travel_time,
        absolute_time = Decimal(0),
        additional_acceleration = Decimal(0),
        test_mass = test_mass,
        tungsten_positions = [4.0]
    )
    photon_height_at_meeting = ni.photon_trajectory(start_height = photon_height, direction = "up", time_step = travel_time)

    assert abs(photon_height_at_meeting - height_and_velocity[0]) < Decimal("1e-40")


@pytest.mark.parametrize("photon_height, direction", [(Decimal(1), "down"), (Decimal(9), "up")])
def test_photon_atom_interaction_time_raises_if_photon_already_passed(photon_height, direction):
    with pytest.raises(ni.AtomOutsideBaselineError, match = "cannot reach the atom"):
        ni.photon_atom_interaction_time(photon_start_height = photon_height, light_direction = direction, target_height = Decimal(5), target_velocity = Decimal(0), trajectory_gravity_model = "homogeneous")


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# ~~~ Mach-Zehnder Gravimeter: phase = -N k g T^2 ~~~
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

''' Run a MZI as a gravimeter and estimate the value of g from phase / (-N k T^2).
Without FSL and in a homogeneous field, the result has to be exact up to the rounding of the Decimal arithmetic (below 1e-33 for these cases). '''
@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("T", [Decimal("0.1"), Decimal("0.5"), Decimal(1)])
def test_mzi_measures_g(T, n):
    phase = total_phase(interferometer = mzi(T = T, n = n))

    assert relative_deviation(value = g_estimate(phase = phase, n = n, k = k_clock, T = T), reference = DEFAULT_G) < 1e-30


''' Single photon clock MZI with the light travelling in the direction s (+1 = up, -1 = down). The MZI measures - s k g T^2 (1 + O(1/c)).
With the finite speed of light (FSL), the laser phase only depends on the emission times and the signal comes from the different times both arms spend in the excited state.
Analytic result to first order in 1/c with x = s (g T - v0) / c:
- Without FSL: g (1 + 2 x). This is the redshift of the excited state, i.e. its mass defect in the kinetic and potential energy.
- FSL: g (1 - x), with and without the Doppler effect. The photon travel times change the time in the excited state by - 3 x. The imprinted laser phase is the phase of the laser at the emission,
  s.t. the Doppler tuned laser frequency does not enter the phase.
With FSL, the recoil replaces v0 by the mean velocity of both arms after the first pulse (v0 + v_r / 2 for light up), which is ~1e-19 of g for k_clock.
The propagation phase integrates the redshift exactly along each time step, the remaining deviation (~1e-15) is of second order in 1/c.
Note (previous version): FSL with Doppler effect gave g (1 + 2 x), since the spatial kick phase lacked the first order Doppler shift of the light that the temporal part had. '''
@pytest.mark.parametrize("include_FSL, include_Doppler", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("T, initial_velocity", [
    (Decimal("0.1"), Decimal(10)),
    (Decimal("0.1"), Decimal(0)),
    (Decimal(1), Decimal(10)),
    (Decimal(1), Decimal(14)),
    (Decimal(1), DEFAULT_G),
])
@pytest.mark.parametrize("direction", ["Up", "Down"])
def test_clock_mzi_measures_g(direction, T, initial_velocity, include_FSL, include_Doppler):
    # Light direction s: +1 = up, -1 = down.
    if direction == "Up":
        s = 1

    else:
        s = -1

    phase = total_phase(
        interferometer = clock_mzi(T = T, direction = direction),
        initial_velocity = initial_velocity,
        include_FSL_contribution = include_FSL,
        include_Doppler_effect = include_Doppler,
        include_internal_state_changes = True
    )

    x = s * (DEFAULT_G * T - initial_velocity) / c

    if include_FSL:
        expected_g = DEFAULT_G * (1 - x)

    else:
        expected_g = DEFAULT_G * (1 + 2 * x)

    g_measured = s * g_estimate(phase = phase, n = 1, k = k_clock, T = T)

    assert relative_deviation(value = g_measured, reference = expected_g) < 10 ** -13


''' Along the light ray, the laser phase s k_i (z - z_laser) - w_i t of a single photon pulse only depends on the emission time. With the FSL, the imprinted phase is the laser phase at the emission:
The spatial and temporal kick phase cancel exactly, also with the Doppler chirp, which tunes the laser to one frequency w_i = w (1 + s v_i / c) per pulse (v_i = v0 - g t_i, k_i = w_i / c in both parts).
Without the FSL and without the chirp, the kick phase carries the full signal - s k g T^2 (with the chirp, the wave numbers k_i change it by order v / c).
Note (previous version): With the FSL, the kick phase was 0 only up to the tiny mass defect of the excited state in the kick velocity (tolerance 1e-9), and the test ran without the Doppler chirp only. '''
@pytest.mark.parametrize("include_Doppler", [False, True])
@pytest.mark.parametrize("initial_velocity", [Decimal(10), Decimal(12), Decimal(14)])
@pytest.mark.parametrize("direction", ["Up", "Down"])
def test_single_photon_laser_phase_does_not_depend_on_trajectory(direction, initial_velocity, include_Doppler):
    if direction == "Up":
        s = 1

    else:
        s = -1

    settings: dict[str, Any] = dict(
        interferometer = clock_mzi(T = 1, direction = direction),
        initial_height = 0,
        initial_velocity = initial_velocity,
        gravity_model = "homogeneous",
        include_Doppler_effect = include_Doppler,
        include_internal_state_changes = True
    )

    kick_with_fsl = numerical_phases(include_FSL_contribution = True, **settings)[2]
    kick_without_fsl = numerical_phases(include_FSL_contribution = False, **settings)[2]

    assert abs(kick_with_fsl) < Decimal(10) ** -35

    if not include_Doppler:
        assert relative_deviation(value = kick_without_fsl, reference = - s * k_clock * DEFAULT_G) < 10 ** -9


''' Single photon LMT with the finite speed of light: Each pulse of the clock MZI is split into single photon pulses with alternating light directions (split_lmt_pulses), and each photon
changes the internal state. The MZI measures - s n k g T^2 with the light direction s of the first pulse, to first order in 1 / c:
- Odd n: g (1 - x / n) with x = s (g T - v_0) / c. The kicked arm is in the excited state between the pulses as for n = 1 (see test_clock_mzi_measures_g), and the photon travel times
  of one photon per pulse remain. The other n - 1 photons come from both lasers in turns, s.t. their travel times cancel.
- Even n: g + (v_0 + s v_rec / 2 - g T) d / T^2 with d = duration + baseline / c and the recoil velocity v_rec of the n photon momenta. The kicked arm is back in g after each pulse,
  and the photon travel times cancel within each pulse (as many photons from each laser). Both arms are in g at the mirror pulse and need opposite kicks, so it takes one split pulse more
  than the beam splitters, and its photons are on average d / 2 later. This timing asymmetry gives the term (2e-8 of g for v_0 = 10 m/s, 5e-7 for 14 m/s).
k_clock makes the recoil terms negligible. The rest is of second order, 2e-14 for odd n and up to 3e-12 for even n (n d^2 / T^2).
Note (previous version): LMT was imprinted in a single instant (one photon for the internal state change and n - 1 LMT pairs), the test used n = 3 and n = 100 with internal states,
and n = 2 without (all photon momenta LMT pairs). It measured g to 1e-8. '''
@pytest.mark.parametrize("initial_velocity", [Decimal(10), Decimal(14)])
@pytest.mark.parametrize("direction", ["Up", "Down"])
@pytest.mark.parametrize("n", [2, 3, 4, 101])
def test_single_photon_lmt_measures_g(n, direction, initial_velocity):
    T = Decimal(1)
    if direction == "Up":
        s = 1

    else:
        s = -1

    phase = total_phase(
        interferometer = mach_zehnder(
            T = T,
            k_vector = k_clock,
            n = n,
            interaction_type = "Single_Photon",
            clock = True,
            direction = direction
        ),
        initial_velocity = initial_velocity,
        include_FSL_contribution = True,
        include_Doppler_effect = True,
        include_internal_state_changes = True
    )

    if n % 2 == 1:
        x = s * (DEFAULT_G * T - initial_velocity) / c
        expected_g = DEFAULT_G * (1 - x / n)

    else:
        recoil_velocity = n * Decimal(scp.hbar) * k_clock / (87 * Decimal(scp.proton_mass))
        d = Decimal(10) ** -6 + Decimal(12) / c
        expected_g = DEFAULT_G + (initial_velocity + s * recoil_velocity / 2 - DEFAULT_G * T) * d / T ** 2

    g_measured = s * g_estimate(phase = phase, n = n, k = k_clock, T = T)

    assert relative_deviation(value = g_measured, reference = expected_g) < 10 ** -11


''' Without the finite speed of light, the n photon momenta of a pulse are imprinted in a single instant. With an even n, all of them are LMT pairs (absorption from one laser,
stimulated emission into the other one), whose laser phase k z refers to the middle between both lasers. The closing pulse of the clock MZI, whose light comes from the other laser
(see mach_zehnder), therefore needs no correction, and the MZI measures g exactly, also with the internal states (measured 1.6e-35).
With the LMT pairs referred to the laser of the pulse, the closing pulse added n k baseline (3400 rad for n = 2).
Note (previous version): With the internal states, the deviation was 1.2e-19 and the test allowed 1e-18. This was not a term of second order in v / c, as stated here, but the rounding
of the rest energy - c^2 in the propagation phase, which action_per_mass leaves out now: The action of each arm, about - c^2 * 2 s = - 1.8e17 m^2/s, was summed up in about 2000 time steps,
each rounded at 1e-27 m^2/s, i.e. 1.4e-18 rad, which added up to 3e-16 rad of the 2800 rad. With 60 instead of 45 digits, the previous version gave 1e-34 as well. '''
@pytest.mark.parametrize("include_internal_state_changes", [False, True])
@pytest.mark.parametrize("direction", ["Up", "Down"])
@pytest.mark.parametrize("n", [2, 4])
def test_single_photon_lmt_with_an_even_n_measures_g_without_fsl(n, direction, include_internal_state_changes):
    if direction == "Up":
        s = 1

    else:
        s = -1

    phase = total_phase(
        interferometer = mach_zehnder(
            T = 1,
            k_vector = k_clock,
            n = n,
            interaction_type = "Single_Photon",
            clock = True,
            direction = direction
        ),
        include_internal_state_changes = include_internal_state_changes
    )
    g_measured = s * g_estimate(phase = phase, n = n, k = k_clock, T = 1)

    assert relative_deviation(value = g_measured, reference = DEFAULT_G) < 10 ** -30


def test_two_photon_mzi_measures_g():
    phase = total_phase(interferometer = mzi(T = 1, n = 1, interaction_type = "Two_Photon", k_vector = [k_Rb / 2, k_Rb / 2]))

    assert relative_deviation(value = g_estimate(phase = phase, n = 1, k = k_Rb, T = 1), reference = DEFAULT_G) < 1e-12


''' In the two-photon MZI, the pulse reaches the atom with the beam reflected at the lower mirror, i.e. coming from below. Contrary to the single photon clock MZI above, the laser phase k_eff z of the two
counter-propagating beams does not cancel along the light ray and carries the signal. The photon travel times then shift the pulses in time and the MZI measures g (1 - 3 (g T - v) / c),
with the mean velocity v = v0 + v_rec / 2 of both arms after the first beam splitter (v_rec = n hbar k / m for n photon momenta).
The correction is independent of k. A tiny k (no recoil, no arm separation) checks that both arms are timed equally and no k-independent phase remains.
k_Rb with n = 100 (v_rec = 1.17 m/s) checks the recoil term, which is 6e-9 of g there (6e-11 for n = 1).
LMT: With the finite speed of light, each beam splitter with n > 1 photon momenta is split into n first-order Bragg pulses, emitted one duration delta = 1 us apart (split_lmt_pulses).
The upper arm gets + 1 at j delta and - 1 at T + j delta, the lower arm + 1 at T + j delta and - 1 at 2 T + j delta (j = 0, ..., n - 1). Without the finite speed of light,
this sequence gives - n k g T^2 for any delta in a homogeneous field (the kicks of both arms are shifted copies of each other). To first order in 1 / c, delaying a kick of c_kick photon momenta
on the arm s (+1 upper, -1 lower) by dt changes the phase by s c_kick k v dt, where v is the mean velocity of the arm before and after the kick (the derivative of the action with respect to the kick time).
With the delay (z_upper_laser - 2 z_mirror + z) / c, the sum over all kicks gives the additional term - (n - 1) delta (3 g T + (n + 1) v_1) / (2 T c) with v_1 = v_rec / n, i.e. the recoil
velocity of one photon momentum. Mostly, the split pulses happen (n - 1) delta / 2 later on average, when the atoms are slower by g (n - 1) delta / 2. For n = 100 and T = 0.1 s, the term is -5e-12 of g. '''
@pytest.mark.parametrize("k", [Decimal("1e-3"), k_clock, k_Rb])
@pytest.mark.parametrize("n", [1, 100])
@pytest.mark.parametrize("T, initial_velocity", [
    (Decimal("0.1"), Decimal(10)),
    (Decimal("0.1"), Decimal(0)),
    (Decimal(1), Decimal(10)),
    (Decimal(1), DEFAULT_G),
])
def test_two_photon_mzi_measures_g_with_finite_speed_of_light(T, initial_velocity, n, k):
    phase = total_phase(interferometer = mzi(T = T, n = n, interaction_type = "Two_Photon", k_vector = [k / 2, k / 2]), initial_velocity = initial_velocity, include_FSL_contribution = True, include_Doppler_effect = True)

    single_recoil_velocity = Decimal(scp.hbar) * k / (87 * Decimal(scp.proton_mass))
    v_rec = n * single_recoil_velocity
    delta = Decimal(10) ** -6
    lmt_sequence_term = (n - 1) * delta * (3 * DEFAULT_G * T + (n + 1) * single_recoil_velocity) / (2 * T * c)
    expected_g = DEFAULT_G * (1 - 3 * (DEFAULT_G * T - initial_velocity - v_rec / 2) / c - lmt_sequence_term)

    assert relative_deviation(value = g_estimate(phase = phase, n = n, k = k, T = T), reference = expected_g) < 1e-12


''' The laser phase of two-photon pulses does not see the Doppler tuning: Each laser runs on its untuned frequency and is only tuned right at its own emission, s.t. the imprinted phase is the
phase of each untuned laser at its own emission (see "One laser frequency per pulse" in numerical_phases). These are the fixed laser frequencies of Dimopoulos et al., Phys. Rev. D 78,
042003 (2008), doi:10.1103/PhysRevD.78.042003. include_Doppler_effect therefore changes no part of the phase of a Bragg or Raman MZI, with and without the finite speed of light
(measured: exactly zero). The mirror is at -30 m, s.t. the height above the mirror, which the previous version multiplied with the tuned wave numbers, is large.
Note (previous version): The laser phase was the one of tuned lasers. With the Doppler effect, the Bragg MZI differed by 7.5e-8 rad (v0 = 0) and 5.2e-7 rad (v0 = g T), with and without
the finite speed of light, and the resonant Raman MZI by 1.4e-4 rad (v0 = 0) and 4.4e-7 rad (v0 = g T) with it. '''
@pytest.mark.parametrize("include_FSL", [False, True])
@pytest.mark.parametrize("initial_velocity", [Decimal(0), DEFAULT_G])
@pytest.mark.parametrize("pulse_type", ["Bragg", "Raman"])
def test_two_photon_laser_phase_does_not_see_the_doppler_tuning(pulse_type, initial_velocity, include_FSL):
    if pulse_type == "Raman":
        clock_frequency = Decimal(2 * scp.pi * 6.8 * 10 ** 9)
        k_vector = [k_Rb / 2 + clock_frequency / (2 * c), k_Rb / 2 - clock_frequency / (2 * c)]

    else:
        k_vector = [k_Rb / 2, k_Rb / 2]

    settings: dict[str, Any] = dict(
        interferometer = mzi(
            T = 1,
            interaction_type = "Two_Photon",
            clock = pulse_type == "Raman",
            k_vector = k_vector,
            lower_laser_height = -30,
            baseline = 60
        ),
        initial_height = 0,
        initial_velocity = initial_velocity,
        gravity_model = "homogeneous",
        include_FSL_contribution = include_FSL,
        include_internal_state_changes = pulse_type == "Raman"
    )
    tuned = numerical_phases(include_Doppler_effect = True, **settings)
    untuned = numerical_phases(include_Doppler_effect = False, **settings)

    for part in range(3):
        assert abs(tuned[part] - untuned[part]) < Decimal(10) ** -35


''' Raman pulses change the internal state. With the internal states (include_internal_state_changes) and a resonant pair of beams, k_1 - k_2 = w_a / c, the Raman MZI differs from the
Bragg MZI with the same k_eff by the rows 13, 14 and 26 of Table I of Dimopoulos et al., Phys. Rev. D 78, 042003 (2008), doi:10.1103/PhysRevD.78.042003. In the sign of this code
(upper minus lower arm, leading phase - k_eff g T^2): - 2 w_a g^2 T^3 / c^2 + 2 w_a g v_0 T^2 / c^2 + hbar k_eff w_a g T^2 / (m c^2), with the launch velocity v_0 before the first pulse.
Without the finite speed of light, the remainder is the next order of the mass defect, - clock_mass_gain = - 3.4e-16 of the last row (measured, the same for all cases below).
With the finite speed of light, the rows change at the order v / c: measured up to 2.8e-11 rad (5.2e-4 of the last row).
Note (previous version): The spatial kick phase used the wave number k_eff / (1 + clock_mass_gain) for an arm in the excited state after the pulse. The phase of the light
does not depend on the mass of the atom: This added clock_mass_gain k_eff T (v_0 - g T / 2) to the phase (-/+ 2.7e-8 rad for T = 1 s and v_0 = 0 / g T), i.e. half of the last row. '''
@pytest.mark.parametrize("include_FSL", [False, True])
@pytest.mark.parametrize("T, initial_velocity", [
    (Decimal(1), Decimal(0)),
    (Decimal(1), DEFAULT_G),
    (Decimal("0.5"), Decimal(10)),
])
def test_raman_mzi_differs_from_bragg_mzi_by_the_internal_energy_terms(T, initial_velocity, include_FSL):
    clock_frequency = Decimal(2 * scp.pi * 6.8 * 10 ** 9)
    hbar_over_m = Decimal(scp.hbar / (87 * scp.proton_mass))
    settings: dict[str, Any] = dict(
        initial_velocity = initial_velocity,
        include_FSL_contribution = include_FSL,
        include_Doppler_effect = True
    )
    raman_phase = total_phase(
        interferometer = mzi(
            T = T,
            interaction_type = "Two_Photon",
            clock = True,
            k_vector = [k_Rb / 2 + clock_frequency / (2 * c), k_Rb / 2 - clock_frequency / (2 * c)],
            lower_laser_height = -30,
            baseline = 60
        ),
        include_internal_state_changes = True,
        **settings
    )
    bragg_phase = total_phase(
        interferometer = mzi(
            T = T,
            interaction_type = "Two_Photon",
            k_vector = [k_Rb / 2, k_Rb / 2],
            lower_laser_height = -30,
            baseline = 60
        ),
        **settings
    )

    row_13 = - 2 * clock_frequency * DEFAULT_G ** 2 * T ** 3 / c ** 2
    row_14 = 2 * clock_frequency * DEFAULT_G * initial_velocity * T ** 2 / c ** 2
    row_26 = hbar_over_m * k_Rb * clock_frequency * DEFAULT_G * T ** 2 / c ** 2
    remainder = raman_phase - bragg_phase - (row_13 + row_14 + row_26)

    assert abs(row_26) > Decimal(10) ** -8

    if include_FSL:
        assert abs(remainder / row_26) < Decimal(10) ** -3

    else:
        assert abs(remainder / row_26) < Decimal(10) ** -15


''' In a homogeneous field, the total phase does not depend on the detection time: The propagation phase accumulated after the last pulse is cancelled by the change of the separation phase.
detection_time = 0 and detection_time > 0 run through different code paths, and both arms have to end at the same time. Measured: below 3.2e-34 rad.
Note (previous version): The test allowed 1e-15, and the phases differed by up to 2.5e-18 rad, also for the two-photon MZI (all in g). This was the rounding of the rest energy - c^2,
which the propagation phase contained with include_internal_state_changes and which action_per_mass leaves out now. '''
@pytest.mark.parametrize("interferometer", [
    mzi(T = 1, n = 1, interaction_type = "Single_Photon", clock = True),
    mirrored_clock_mzi(T = 1),
    mzi(T = 1, n = 1, interaction_type = "Two_Photon", k_vector = [k_Rb / 2, k_Rb / 2]),
])
@pytest.mark.parametrize("detection_time", [Decimal("0.01"), Decimal("0.1")])
def test_phase_does_not_depend_on_detection_time(interferometer: Interferometer, detection_time: Decimal) -> None:
    settings: dict[str, Any] = dict(interferometer = interferometer, include_FSL_contribution = True, include_Doppler_effect = True, include_internal_state_changes = True)

    assert abs(total_phase(detection_time = detection_time, **settings) - total_phase(**settings)) < 10 ** -30


''' Detection: Both arms end detection_time after the interaction of the later arm with the last pulse; the earlier arm catches up and no arm is propagated backwards.
This also holds for detection times shorter than one time window (T / 1000), which were ignored before, and between one time window and one time window plus the
photon travel time, which gave a negative last step before. '''
@pytest.mark.parametrize("detection_time", [Decimal(0), Decimal("1e-4"), Decimal("0.001") + Decimal("1e-8"), Decimal("0.05")])
def test_detection_time_is_counted_from_the_later_arm(detection_time: Decimal) -> None:
    settings: dict[str, Any] = dict(interferometer = mzi(1, 1, "Two_Photon", k_vector = [k_Rb / 2, k_Rb / 2]), initial_height = 0, initial_velocity = 10)
    reference = numerical_phases(**settings)
    phases = numerical_phases(detection_time = detection_time, **settings)

    later_arm = max(sum(entry[1] for entry in reference[3]), sum(entry[1] for entry in reference[4]))
    for arm in (phases[3], phases[4]):
        assert sum(entry[1] for entry in arm) == later_arm + detection_time
        assert all(entry[1] >= 0 for entry in arm)


def test_negative_detection_time_is_rejected() -> None:
    with pytest.raises(ValueError, match = "detection time"):
        total_phase(interferometer = mzi(), detection_time = Decimal("-0.1"))


''' The propagation after the last pulse (detection_time) uses time windows of the length of the last pulse separation. With unequal pulse separations,
the stored time windows and the trajectory steps used to come from different intervals, s.t. the phase depended on the detection time. '''
@pytest.mark.parametrize("detection_time", [Decimal("0.01"), Decimal("0.1")])
def test_detection_time_with_unequal_pulse_separations(detection_time: Decimal) -> None:
    interferometer = Interferometer(
        name = "Asymmetric MZI",
        time_intervals = [Decimal("0.8"), Decimal("1.2")],
        upper_momentum = [0, 1, 0, 0],
        lower_momentum = [0, 0, 1, 0],
        upper_internal_state = ["g"] * 4,
        lower_internal_state = ["g"] * 4,
        pulses = light_pulses(
            number = 3,
            type = "Bragg",
            k_vector = [k_Rb / 2, k_Rb / 2]
        )
    )
    settings: dict[str, Any] = dict(interferometer = interferometer)

    assert abs(total_phase(detection_time = detection_time, **settings) - total_phase(**settings)) < Decimal("1e-15")


''' Butterfly: pulses at 0, T, 3T and 4T, the arms cross at 2T and close at 4T. To first order, it does not respond to a constant acceleration: The phase vanishes in a homogeneous field.
The pulse separations are unequal, so the time steps have different lengths in the segments. A sum of the Lagrangian at the end points of the steps left 2 k g T^2 / time_discretization
(7.9e4 rad for 1000 steps here), which only cancels between the arms for symmetric geometries such as the Mach-Zehnder interferometer. '''
@pytest.mark.parametrize("time_discretization", [100, 1000])
def test_butterfly_phase_vanishes_in_homogeneous_field(time_discretization: int) -> None:
    T = Decimal("0.5")
    butterfly = Interferometer(
        name = "Butterfly",
        time_intervals = [T, 2 * T, T],
        upper_momentum = [0, 1, 0, 1, 0],
        lower_momentum = [0, 0, 1, 0, 0],
        upper_internal_state = ["g"] * 5,
        lower_internal_state = ["g"] * 5,
        pulses = light_pulses(
            number = 4,
            type = "Bragg",
            k_vector = [k_Rb / 2, k_Rb / 2]
        )
    )
    # Launched with 2 g T, the atoms rise to 4.9 m and return to z = 0 at 4T.
    phase = total_phase(interferometer = butterfly, initial_velocity = 2 * DEFAULT_G * T, time_discretization = time_discretization)

    assert abs(phase) < Decimal("1e-25")


''' Butterfly with the finite speed of light: the pulses reach the atoms (z_i - z_mirror) / c later, during which they move by v_i (z_i - z_mirror) / c.
With the kick coefficients (+1, -2, +2, -1), the velocities (2gT, gT, -gT, -2gT) and the heights (0, 3/2 g T^2, 3/2 g T^2, 0) at the pulses, this gives -6 k g^2 T^3 / c.
The mirror height drops out, since the sum of the kick coefficients times the velocities vanishes. The rest is of higher order in 1 / c. '''
def test_butterfly_measures_the_light_travel_time() -> None:
    T = Decimal("0.5")
    butterfly = Interferometer(
        name = "Butterfly",
        time_intervals = [T, 2 * T, T],
        upper_momentum = [0, 1, 0, 1, 0],
        lower_momentum = [0, 0, 1, 0, 0],
        upper_internal_state = ["g"] * 5,
        lower_internal_state = ["g"] * 5,
        pulses = light_pulses(
            number = 4,
            type = "Bragg",
            k_vector = [k_Rb / 2, k_Rb / 2]
        )
    )
    phase = total_phase(interferometer = butterfly, initial_velocity = 2 * DEFAULT_G * T, include_FSL_contribution = True)
    expected = -6 * k_Rb * DEFAULT_G ** 2 * T ** 3 / c

    assert relative_deviation(value = phase, reference = expected) < 1e-8


''' Two-pulse sequences (no middle pulse) with the finite speed of light: The upper arm receives one photon momentum at the first pulse and gives it back at the second one.
In the clock sequence (single photon pulses from the lower laser, a Ramsey sequence), the upper arm is excited from its first to its second interaction. Its kick phase holds the carrier
phases of both emissions, w T (see laser_carrier_phase), and its propagation phase the clock phase - w (time in the excited state). Without the finite speed of light, the kick phase
also holds the laser phase k (z_1 - z_2) of both pulses. With it, the kick phase is the carrier phase alone, and the time in the excited state grows by the light travel time of the
second pulse minus the one of the first, (z_2 - z_1) / c, so the clock phase changes by - k (z_2 - z_1) instead (Graham et al. 2013, doi:10.1103/PhysRevLett.110.171102).
For the Bragg sequence, the finite speed of light only adds small corrections.
In both cases, the total phase with the finite speed of light and the Doppler effect equals the one without up to terms of order k z v / c (measured: 2e-6 to 7e-6 rad).
If the light travel step of the last pulse was counted in the ground state, the clock phase would change by w (z_2 - z_laser) / c, i.e. by 150 to 870 rad here.
Note (previous version): The light travel step of the last pulse took its internal state with the leftover loop index of the middle pulses. Without middle pulses,
this index was out of range: Two-pulse sequences raised an IndexError with the finite speed of light. '''
@pytest.mark.parametrize("T, initial_velocity", [
    (Decimal("0.5"), Decimal(10)),
    (Decimal("0.5"), Decimal(5)),
    (Decimal(1), Decimal(10)),
    (Decimal(1), Decimal(5)),
])
@pytest.mark.parametrize("interaction_type", ["Single_Photon", "Bragg"])
def test_two_pulse_sequence_with_finite_speed_of_light(interaction_type, T, initial_velocity):
    if interaction_type == "Single_Photon":
        upper_internal_state = ["g", "e", "g"]
        k_vector: Decimal | list[Decimal] = k_clock
        direction: str | None = "Up"

    else:
        upper_internal_state = ["g", "g", "g"]
        k_vector = [k_clock / 2, k_clock / 2]
        direction = None

    sequence = Interferometer(
        name = "Two pulses",
        time_intervals = [T],
        upper_momentum = [0, 1, 0],
        lower_momentum = [0, 0, 0],
        upper_internal_state = upper_internal_state,
        lower_internal_state = ["g", "g", "g"],
        pulses = light_pulses(
            number = 2,
            type = interaction_type,
            k_vector = k_vector,
            direction = direction
        )
    )
    phases_with_FSL = numerical_phases(
        interferometer = sequence,
        initial_height = 0,
        initial_velocity = initial_velocity,
        gravity_model = "homogeneous",
        include_FSL_contribution = True,
        include_Doppler_effect = True,
        include_internal_state_changes = True
    )

    ''' The height list holds [height, time step, internal state] per step. The upper arm is the later arm at the last pulse (the light comes from below),
    so with detection_time = 0 its list ends with the light travel step of the last pulse and the state directly after the pulse (time step 0).
    The first entry is the light travel step of the first pulse, before the pulse. All steps in between are in the state between both pulses. '''
    upper_heights = phases_with_FSL[3]
    assert upper_heights[-1][1] == 0
    assert upper_heights[-1][2] == upper_internal_state[2]
    assert upper_heights[-2][1] > 0
    assert upper_heights[0][2] == upper_internal_state[0]

    for index in range(1, len(upper_heights) - 1):
        assert upper_heights[index][2] == upper_internal_state[1]

    phase_with_FSL = phases_with_FSL[0] + phases_with_FSL[1] + phases_with_FSL[2]
    phase_without_FSL = total_phase(
        interferometer = sequence,
        initial_velocity = initial_velocity,
        include_internal_state_changes = True
    )

    assert abs(phase_with_FSL - phase_without_FSL) < Decimal(10) ** -4


''' Multi-diamond clock interferometer from the GW analysis: Q diamonds in a homogeneous field give Q times the MZI phase, i.e. phase = -Q N k g T^2.
The launch velocity v_0 = Q g T makes the fountain symmetric. For N > 1, each pulse is split into single photon pulses (see above).
With an even N, both arms are in g between the pulses, and every pulse between the first and the last one takes one split pulse more (both arms need opposite kicks).
As in the MZI, this timing asymmetry changes g by (v_0 + v_rec / 2 - Q g T) d / (Q T^2), i.e. by d v_rec / (2 Q T^2) with the symmetric launch (d = duration + baseline / c,
v_rec = N hbar k / m, 3e-8 of g for N = 2 and Q = 1). The rest is 2e-11 for odd N and up to 8e-11 for even N.
Note (previous version): The test used N = 1 and N = 2, imprinted in a single instant, and measured g to 1e-9. '''
@pytest.mark.parametrize("n", [1, 2, 3, 4])
@pytest.mark.parametrize("diamonds", [1, 2, 3])
def test_multi_diamond_interferometer_measures_g(diamonds, n):
    T = Decimal("0.2")
    phase = total_phase(
        interferometer = create_MZI(time = T, diamonds = diamonds, N_LMT = n, k_eff = k_Rb),
        initial_velocity = diamonds * DEFAULT_G * T,
        include_FSL_contribution = True,
        include_Doppler_effect = True,
        include_internal_state_changes = True
    )

    if n % 2 == 1:
        expected_g = DEFAULT_G

    else:
        recoil_velocity = n * Decimal(scp.hbar) * k_Rb / (87 * Decimal(scp.proton_mass))
        d = Decimal(10) ** -6 + Decimal(12) / c
        expected_g = DEFAULT_G + d * recoil_velocity / (2 * diamonds * T ** 2)

    assert relative_deviation(value = g_estimate(phase = phase, n = n, k = k_Rb, T = T, diamonds = diamonds), reference = expected_g) < 10 ** -10


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# ~~~ LMT as a sequence of light pulses (split_lmt_pulses, FSL) ~~~
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

''' A single photon clock MZI with n = 3 photon momenta per pulse (light up) becomes 9 single photon pulses. The light alternates up, down, up, and each photon changes the internal state
of the arm it kicks: absorption (g -> e) kicks along the light, stimulated emission (e -> g) against it, so all three photons of a pulse kick the arm in the same direction.
The split pulses are emitted one duration (1 us) plus baseline / c apart, since the light direction flips each time, and the following interval shrinks accordingly. '''
def test_split_lmt_pulses_of_a_clock_mzi():
    T = Decimal(1)
    split, original_interval_lengths = ni.split_lmt_pulses(interferometer = mzi(T = T, n = 3, clock = True))
    interval = Decimal(10) ** -6 + Decimal(12) / c

    directions = list[str | None]()
    for pulse in split.pulses:
        directions.append(pulse.direction)

    assert directions == ["Up", "Down", "Up"] * 3
    assert split.upper_momentum == [0, 1, 2, 3, 2, 1, 0, 0, 0, 0]
    assert split.lower_momentum == [0, 0, 0, 0, 1, 2, 3, 2, 1, 0]
    assert split.upper_internal_state == ["g", "e", "g", "e", "g", "e", "g", "g", "g", "g"]
    assert split.lower_internal_state == ["g", "g", "g", "g", "e", "g", "e", "g", "e", "g"]
    assert split.time_intervals == [interval, interval, T - 2 * interval, interval, interval, T - 2 * interval, interval, interval]
    assert original_interval_lengths == [T] * 8


''' With an even n, each pulse brings the kicked arm back to g. The clock MZI with n = 2 (light up) becomes 7 single photon pulses:
- Beam splitter: up, down. The upper arm absorbs (g -> e) and emits (e -> g), both kicks point up.
- Mirror: up, down, up. Both arms are in g and need opposite kicks: Absorption kicks along the light, so the lower arm (kick up) starts with the first split pulse
  and the upper arm (kick down) with the second one. The light down of the second split pulse stimulates the emission of the lower arm and is absorbed by the upper arm.
- Closing pulse: down, up. The lower arm in g is kicked down, so the light of mach_zehnder comes from the upper laser in the closing pulse.
The mirror takes 3 split pulses, the following interval shrinks by 2 intervals. '''
@pytest.mark.parametrize("direction", ["Up", "Down"])
def test_split_lmt_pulses_of_a_clock_mzi_with_an_even_number_of_photon_momenta(direction: str) -> None:
    T = Decimal(1)
    interferometer = mach_zehnder(
        T = T,
        k_vector = k_clock,
        n = 2,
        interaction_type = "Single_Photon",
        clock = True,
        direction = direction
    )
    split, original_interval_lengths = ni.split_lmt_pulses(interferometer = interferometer)
    interval = Decimal(10) ** -6 + Decimal(12) / c

    if direction == "Up":
        sign = 1
        other_direction = "Down"

    else:
        sign = -1
        other_direction = "Up"

    directions = list[str | None]()
    for pulse in split.pulses:
        directions.append(pulse.direction)

    upper_momentum = list[int]()
    for momentum in [0, 1, 2, 2, 1, 0, 0, 0]:
        upper_momentum.append(sign * momentum)

    lower_momentum = list[int]()
    for momentum in [0, 0, 0, 1, 2, 2, 1, 0]:
        lower_momentum.append(sign * momentum)

    assert interferometer.upper_internal_state == interferometer.lower_internal_state == ["g"] * 4
    assert directions == [direction, other_direction, direction, other_direction, direction, other_direction, direction]
    assert split.upper_momentum == upper_momentum
    assert split.lower_momentum == lower_momentum
    assert split.upper_internal_state == ["g", "e", "g", "g", "e", "g", "g", "g"]
    assert split.lower_internal_state == ["g", "g", "g", "e", "g", "g", "e", "g"]
    assert split.time_intervals == [interval, T - interval, interval, interval, T - 2 * interval, interval]
    assert original_interval_lengths == [T] * 6


''' A Bragg MZI with n = 3 photon momenta per pulse becomes 9 first-order Bragg pulses with the same beams, emitted one duration apart (two-photon pulses have no light direction that could flip).
Each split pulse has the type, k-vector, detuning and duration of its pulse, and the relaunch of a pulse acts on its last split pulse. '''
def test_split_lmt_pulses_of_a_bragg_mzi():
    T = Decimal(1)
    duration = Decimal(10) ** -6
    interferometer = mzi(
        T = T,
        n = 3,
        interaction_type = "Two_Photon",
        k_vector = [k_Rb / 2, k_Rb / 2]
    )
    interferometer.pulses[0].duration = 2 * duration
    interferometer.pulses[1].detuning = Decimal("0.01")
    interferometer.upper_relaunches = [Decimal("0.1"), Decimal("0.3")]
    split, original_interval_lengths = ni.split_lmt_pulses(interferometer = interferometer)

    types = list[str]()
    directions = list[str | None]()
    detunings = list[int | float | Decimal]()
    for pulse in split.pulses:
        types.append(pulse.type)
        directions.append(pulse.direction)
        detunings.append(pulse.detuning)
        assert pulse.k_vector == [k_Rb / 2, k_Rb / 2]

    assert types == ["Bragg"] * 9
    assert directions == [None] * 9
    assert detunings == [0, 0, 0, Decimal("0.01"), Decimal("0.01"), Decimal("0.01"), 0, 0, 0]
    assert split.upper_momentum == [0, 1, 2, 3, 2, 1, 0, 0, 0, 0]
    assert split.lower_momentum == [0, 0, 0, 0, 1, 2, 3, 2, 1, 0]
    assert split.upper_internal_state == ["g"] * 10
    assert split.lower_internal_state == ["g"] * 10
    assert split.time_intervals == [2 * duration, 2 * duration, T - 4 * duration, duration, duration, T - 2 * duration, duration, duration]
    assert original_interval_lengths == [T] * 8
    assert split.upper_relaunches == [0, 0, Decimal("0.1"), 0, 0, Decimal("0.3"), 0, 0, 0]
    assert split.lower_relaunches is None


''' Interferometers without LMT (at most one photon momentum per arm and pulse) stay as they are. '''
@pytest.mark.parametrize("interferometer", [
    mzi(T = 1, n = 1, clock = True),
    mzi(T = 1, n = 1, interaction_type = "Two_Photon", k_vector = [k_Rb / 2, k_Rb / 2]),
])
def test_split_lmt_pulses_keeps_interferometers_without_lmt(interferometer):
    split, original_interval_lengths = ni.split_lmt_pulses(interferometer = interferometer)

    assert split is interferometer
    assert original_interval_lengths == [Decimal(1), Decimal(1)]


def interferometer_with_unequal_photon_numbers() -> Interferometer:

    """ Bragg MZI with 3 photon momenta per pulse on the upper arm and 1, 2 and 3 photon momenta on the lower arm (in the order of the pulses). """
    interferometer = mzi(
        T = 1,
        n = 3,
        interaction_type = "Two_Photon",
        k_vector = [k_Rb / 2, k_Rb / 2]
    )
    interferometer.lower_momentum = [0, 1, 3, 0]

    return interferometer


def single_photon_interferometer_with_unequal_photon_numbers() -> Interferometer:

    """ Clock MZI (light up) whose mirror pulse kicks the upper arm down with 3 photon momenta (e -> g) and the lower arm up with 1 photon momentum (g -> e).
    Both arms start with light travelling up: Stimulated emission from e kicks against the light, absorption from g along it. """
    return Interferometer(
        name = "MZI",
        time_intervals = [1, 1],
        upper_momentum = [0, 3, 0, 0],
        lower_momentum = [0, 0, 1, 0],
        upper_internal_state = ["g", "e", "g", "g"],
        lower_internal_state = ["g", "g", "e", "g"],
        pulses = light_pulses(
            number = 3,
            type = "Single_Photon",
            k_vector = k_clock,
            direction = "Up"
        ),
        clock_frequency = k_clock * c
    )


''' Both arms may receive different numbers of photon momenta in one pulse. An arm that receives photon momenta gets one per split pulse, and the arm with fewer photon momenta
takes part in the first of its split pulses only:
- In the Bragg MZI, the lower arm gets 1 of the 3 split pulses of the first pulse and 2 of the 3 split pulses of the mirror pulse.
- In the clock MZI, the light of the mirror pulse alternates up, down, up. The upper arm emits, absorbs and emits, the lower arm absorbs the first photon.
  Its closing pulse has one photon momentum and is not split. '''
def test_split_lmt_pulses_with_different_photon_numbers_on_the_arms():
    T = Decimal(1)
    duration = Decimal(10) ** -6
    interval = duration + Decimal(12) / c

    bragg, bragg_interval_lengths = ni.split_lmt_pulses(interferometer = interferometer_with_unequal_photon_numbers())

    assert bragg.upper_momentum == [0, 1, 2, 3, 2, 1, 0, 0, 0, 0]
    assert bragg.lower_momentum == [0, 1, 1, 1, 2, 3, 3, 2, 1, 0]
    assert bragg.time_intervals == [duration, duration, T - 2 * duration, duration, duration, T - 2 * duration, duration, duration]
    assert bragg_interval_lengths == [T] * 8

    clock, clock_interval_lengths = ni.split_lmt_pulses(interferometer = single_photon_interferometer_with_unequal_photon_numbers())
    directions = list[str | None]()
    for pulse in clock.pulses:
        directions.append(pulse.direction)

    assert directions == ["Up", "Down", "Up", "Up", "Down", "Up", "Up"]
    assert clock.upper_momentum == [0, 1, 2, 3, 2, 1, 0, 0]
    assert clock.lower_momentum == [0, 0, 0, 0, 1, 1, 1, 0]
    assert clock.upper_internal_state == ["g", "e", "g", "e", "g", "e", "g", "g"]
    assert clock.lower_internal_state == ["g", "g", "g", "g", "e", "e", "e", "g"]
    assert clock.time_intervals == [interval, interval, T - 2 * interval, interval, interval, T - 2 * interval]
    assert clock_interval_lengths == [T] * 6


def bragg_mzi_with_short_duration() -> Interferometer:
    interferometer = mzi(
        T = 1,
        n = 3,
        interaction_type = "Two_Photon",
        k_vector = [k_Rb / 2, k_Rb / 2]
    )
    for pulse in interferometer.pulses:
        pulse.duration = 5 * Decimal(10) ** -8

    return interferometer


def even_clock_mzi_with_closing_light_up() -> Interferometer:

    """ Clock MZI with n = 2 (light up), whose closing pulse comes from the lower laser as well. The lower arm in g is kicked down there, which needs light travelling down. """
    interferometer = mach_zehnder(
        T = 1,
        k_vector = k_clock,
        n = 2,
        interaction_type = "Single_Photon",
        clock = True
    )
    interferometer.pulses[2].direction = "Up"

    return interferometer


''' The split pulses follow from the internal states. The splitting fails if
- a Raman pulse transfers several photon momenta (the effective k-vector would have to alternate, not supported yet),
- the photon momenta do not fit the internal states: Each photon of a single photon pulse changes the internal state, so an odd number of photon momenta has to change it
  (it does not in mzi with clock = False) and an even number has to keep it (it does not in mzi with clock = True and n = 2),
- no arm can start with the light direction of the pulse, i.e. it is not the light direction of the first photon,
- the duration of a Bragg pulse is shorter than the light travel time 2 baseline / c (80 ns for 12 m), s.t. the next pulse could reach the atom before the previous one,
- the split sequence does not fit into the interval to the next pulse (3 pulses take 2 us).
Note (previous version): Both arms had to receive the same number of photon momenta (or none), and both had to start with the first split pulse. The sequences of the tests
test_split_lmt_pulses_of_a_clock_mzi_with_an_even_number_of_photon_momenta and test_split_lmt_pulses_with_different_photon_numbers_on_the_arms were rejected. '''
@pytest.mark.parametrize("interferometer, message", [
    (mzi(T = 1, n = 3, interaction_type = "Two_Photon", clock = True, k_vector = [k_Rb / 2, k_Rb / 2]), "Raman pulse with 3 photon momenta"),
    (mzi(T = 1, n = 3, clock = False), "so an odd number changes it, but the upper arm stays in g"),
    (mzi(T = 1, n = 2, clock = True), "so an even number keeps it, but the upper arm goes from g to e"),
    (even_clock_mzi_with_closing_light_up(), "the first photon of each arm needs light travelling down"),
    (bragg_mzi_with_short_duration(), "the duration has to be longer"),
    (mzi(T = Decimal("1.5e-6"), n = 3, interaction_type = "Two_Photon", k_vector = [k_Rb / 2, k_Rb / 2]), "the interval to the next pulse is only"),
])
def test_split_lmt_pulses_rejects_sequences_that_do_not_fit(interferometer, message):
    with pytest.raises(ValueError, match = message):
        ni.split_lmt_pulses(interferometer = interferometer)


def written_out_clock_mzi(mirror_shift: Decimal) -> Interferometer:

    """ The clock MZI with n = 2 photon momenta per pulse (light up), written out pulse by pulse as split_lmt_pulses splits it (see above): one photon momentum per arm and LightPulse.
    The 3 pulses of the mirror are emitted mirror_shift earlier. """
    T = Decimal(1)
    interval = Decimal(10) ** -6 + Decimal(12) / c
    directions = ["Up", "Down", "Up", "Down", "Up", "Down", "Up"]

    pulses = list[LightPulse]()
    for index in range(len(directions)):
        pulses.append(
            LightPulse(
                type = "Single_Photon",
                k_vector = k_clock,
                direction = directions[index],
                detuning = 0
            )
        )

    return Interferometer(
        name = "Written out MZI",
        time_intervals = [interval, T - interval - mirror_shift, interval, interval, T - 2 * interval + mirror_shift, interval],
        upper_momentum = [0, 1, 2, 2, 1, 0, 0, 0],
        lower_momentum = [0, 0, 0, 1, 2, 2, 1, 0],
        upper_internal_state = ["g", "e", "g", "g", "e", "g", "g", "g"],
        lower_internal_state = ["g", "g", "g", "e", "g", "g", "e", "g"],
        pulses = pulses
    )


''' Any other sequence of light pulses can be written out pulse by pulse, with at most one photon momentum per arm and LightPulse. split_lmt_pulses keeps it, and numerical_phases
computes it as given:
- The clock MZI with n = 2, written out as split_lmt_pulses splits it, has the phase of mach_zehnder with n = 2. Both agree to 1.2e-31 rad (each written out interval of 1 us
  has 1000 time steps instead of one).
  Note (previous version): Both differed by up to 3.2e-17 rad, and the test allowed 1e-15. This was not the number of time steps, as stated here, but the rounding of the
  rest energy - c^2 in the propagation phase, which action_per_mass leaves out now.
- With the mirror pulse half an interval d = duration + baseline / c earlier, its photons are centered between the beam splitters. The timing asymmetry of the split pulses
  (see test_single_photon_lmt_measures_g) then vanishes: The MZI measures g to 3e-13 instead of g + (v_0 + v_rec / 2 - g T) d / T^2. '''
@pytest.mark.parametrize("initial_velocity", [Decimal(10), Decimal(14)])
def test_written_out_lmt_sequence_is_computed_as_given(initial_velocity):
    T = Decimal(1)
    d = Decimal(10) ** -6 + Decimal(12) / c
    settings: dict[str, Any] = dict(
        initial_velocity = initial_velocity,
        include_FSL_contribution = True,
        include_Doppler_effect = True,
        include_internal_state_changes = True
    )

    written_out = written_out_clock_mzi(mirror_shift = Decimal(0))
    split, _ = ni.split_lmt_pulses(interferometer = written_out)

    automatic_phase = total_phase(
        interferometer = mach_zehnder(
            T = T,
            k_vector = k_clock,
            n = 2,
            interaction_type = "Single_Photon",
            clock = True
        ),
        **settings
    )
    written_out_phase = total_phase(interferometer = written_out, **settings)
    centered_phase = total_phase(interferometer = written_out_clock_mzi(mirror_shift = d / 2), **settings)

    recoil_velocity = 2 * Decimal(scp.hbar) * k_clock / (87 * Decimal(scp.proton_mass))
    expected_g = DEFAULT_G + (initial_velocity + recoil_velocity / 2 - DEFAULT_G * T) * d / T ** 2

    assert split is written_out
    assert abs(written_out_phase - automatic_phase) < 10 ** -29
    assert relative_deviation(value = g_estimate(phase = automatic_phase, n = 2, k = k_clock, T = T), reference = expected_g) < 10 ** -11
    assert relative_deviation(value = g_estimate(phase = centered_phase, n = 2, k = k_clock, T = T), reference = DEFAULT_G) < 10 ** -12


''' Without the finite speed of light, numerical_phases keeps the single instant: The clock MZI with n = 3 measures g in the kick phase (- 3 k g T^2), as before the split pulses existed.
With the finite speed of light, the split pulses imprint the phase of the light at their emission, so the kick phase vanishes (as for n = 1) and the signal is in the propagation phase. '''
def test_numerical_phases_splits_lmt_pulses_only_with_fsl():
    settings: dict[str, Any] = dict(
        interferometer = mzi(T = 1, n = 3, clock = True),
        initial_height = 0,
        initial_velocity = 10,
        include_Doppler_effect = False,
        include_internal_state_changes = True
    )

    without_fsl = numerical_phases(include_FSL_contribution = False, **settings)
    with_fsl = numerical_phases(include_FSL_contribution = True, **settings)

    assert relative_deviation(value = g_estimate(phase = without_fsl[2], n = 3, k = k_clock, T = 1), reference = DEFAULT_G) < 10 ** -6
    assert abs(with_fsl[2]) < 10 ** -9


''' Each interval of a split sequence (1 us plus baseline / c) gets its share of the time steps of the original interval, at least one, and the long intervals keep their 1000 steps.
In the trajectory of each arm, a split interval adds three entries: one time step (the interval minus the light travel time, which the time counter already contains), the final step
of zero length that ends each interval at the next emission, and the light travel time of the next pulse. The clock MZI with n = 3 has 6 split intervals, i.e. 18 entries more than with n = 1.
With 1000 steps per split interval, it would be about 6000 more. '''
def test_split_lmt_pulses_get_their_share_of_the_time_steps():
    settings: dict[str, Any] = dict(
        initial_height = 0,
        initial_velocity = 10,
        include_FSL_contribution = True,
        include_internal_state_changes = True,
        time_discretization = 1000
    )

    split = numerical_phases(interferometer = mzi(T = 1, n = 3, clock = True), **settings)
    single = numerical_phases(interferometer = mzi(T = 1, n = 1, clock = True), **settings)

    assert len(split[3]) - len(single[3]) == 18
    assert len(split[4]) - len(single[4]) == 18


''' Gravitational wave response of the gradiometer of Fig. 3 of Werner, Alibabaei and Gaaloul, doi:10.48550/arXiv.2609.01227 (see test_gradiometer_gravitational_wave_response_matches_analytical_formula),
now with n = 3 and n = 4 photon momenta per pulse: 2 Q n k h L sinc(n w L / 2c) cos(w (n - 1) L / 2c) cos(w L / 2c). Each pulse is split into single photon pulses with alternating light directions, and each photon
crosses the baseline between the ensembles, so the response grows with n. With n = 4, the kicked arm is back in g after each pulse, and the pulses between the first and the last one
take 5 split pulses (both arms in g need opposite kicks, see split_lmt_pulses).
The sum of the propagation, separation and kick phase agrees with the formula to 9e-11 for n = 3 and to 2.1e-10 for n = 4, with 100 and with 1000 time steps. The kick phase does not see the wave.
The separation phase depends on n:
- n = 3: It carries the part s v_end / (n c) of the response (see test_gradiometer_gravitational_wave_response_matches_analytical_formula), measured to 1.1e-6 for light up and
  1.6e-6 for light down. Only the photon that changes the internal state at the end leaves its light travel time, so this part does not grow with n.
- n = 4: It does not see the wave (1e-14 of the response). As many photons come from each laser in each pulse, so their light travel times cancel (see test_single_photon_lmt_measures_g).
Note (previous version): The n photon momenta were imprinted in a single instant. Only the photon that changes the internal state carried the light travel time, the other n - 1 were LMT pairs,
and the response was 1 / n of the analytical one (0.333333 for n = 3).
Note (previous version): The test compared the propagation phase alone with the formula (tolerance 1e-6), 3e-8 for n = 3 and 2e-10 for n = 4. '''
@pytest.mark.slow
@pytest.mark.parametrize("n", [3, 4])
@pytest.mark.parametrize("direction, kick", [("Up", 1), ("Down", -1)])
def test_gradiometer_gravitational_wave_response_with_lmt_matches_analytical_formula(direction, kick, n):
    response = gradiometer_gravitational_wave_response(
        direction = direction,
        kick = kick,
        n = n
    )
    total_response = response["Propagation"] + response["Separation"] + response["Kick"]

    assert relative_deviation(value = - kick * total_response, reference = response["Analytical"]) < 5 * 10 ** -10
    assert abs(response["Kick"]) < Decimal(10) ** -30

    if n % 2 == 1:
        assert relative_deviation(value = response["Separation"], reference = kick * response["Final velocity"] / (n * c) * total_response) < 10 ** -5

    else:
        assert abs(response["Separation"] / total_response) < 10 ** -12


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# ~~~ Scaling laws and symmetries of the MZI ~~~
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

def test_phase_is_linear_in_k():
    ratio = total_phase(interferometer = mzi(k_vector = 2 * k_clock)) / total_phase(interferometer = mzi())

    assert abs(ratio - 2) < Decimal("1e-12")


@pytest.mark.parametrize("n", [2, 3, 5])
def test_phase_is_linear_in_momentum_quanta(n):
    ratio = total_phase(interferometer = mzi(T = 1, n = n)) / total_phase(interferometer = mzi(T = 1, n = 1))

    assert abs(ratio - n) < Decimal("1e-12")


def test_phase_is_quadratic_in_pulse_separation():
    ratio = total_phase(interferometer = mzi(T = Decimal("0.8"))) / total_phase(interferometer = mzi(T = Decimal("0.4")))

    assert abs(ratio - 4) < Decimal("1e-12")


@pytest.mark.parametrize("initial_height, initial_velocity", [(0, 4), (3, 10), (-2, 15)])
def test_phase_does_not_depend_on_launch_conditions_in_homogeneous_field(initial_height, initial_velocity):
    # Lasers at -20 m and 20 m: The atoms stay inside the baseline for all launches.
    reference = total_phase(interferometer = mzi(lower_laser_height = -20, baseline = 40))
    phase = total_phase(interferometer = mzi(lower_laser_height = -20, baseline = 40), initial_height = initial_height, initial_velocity = initial_velocity)

    assert abs(phase - reference) < Decimal("1e-20")


def test_phase_does_not_depend_on_absolute_time_offset():
    reference = total_phase(interferometer = mzi())
    phase = total_phase(interferometer = mzi(), absolute_time_offset = Decimal("0.37"))

    assert abs(phase - reference) < Decimal("1e-20")


''' With a test mass (tungsten), both arms have to feel its gravity in every propagation step. Exchanging the arms then flips the sign of the phase exactly,
for the detection directly after the last pulse and after a detection time. With the FSL, the last propagation step before a pulse is shorter than a time window
(it has zero length without the FSL), which covers this step as well.
Note (previous version): The test used the MZI with single photon pulses without a change of the internal state, which the FSL no longer accepts. '''
@pytest.mark.parametrize("include_FSL", [False, True])
@pytest.mark.parametrize("detection_time", [Decimal(0), Decimal("0.05")])
def test_test_mass_acts_on_both_arms(detection_time: Decimal, include_FSL: bool) -> None:
    settings: dict[str, Any] = dict(detection_time = detection_time, include_FSL_contribution = include_FSL, include_internal_state_changes = True)
    test_mass: dict[str, Any] = dict(test_mass = TungstenTestMass(experiment = StanfordMassSimplified(), radial_distance = 0.0), tungsten_positions = [4.0])
    phase = total_phase(interferometer = mzi(clock = True), **settings, **test_mass)
    swapped = total_phase(interferometer = swapped_mzi(clock = True), **settings, **test_mass)

    assert abs(phase - total_phase(interferometer = mzi(clock = True), **settings)) > Decimal("1e-10")
    assert abs(phase + swapped) < Decimal("1e-20")


''' The propagation phase integrates the Lagrangian along each time step (Simpson's rule on the parabola of the step), so the localized signal of a test mass hardly depends on
time_discretization: 1000 and 2000 steps agree to 8e-10 (5e-10 with the first order trajectories before velocity Verlet; the difference does not decrease regularly with the step).
A sum of the Lagrangian at the end points of the steps differed by 0.5 % and needed the extrapolation 2 signal(2 n) - signal(n). '''
def test_test_mass_signal_does_not_depend_on_the_time_step() -> None:
    test_mass: dict[str, Any] = dict(test_mass = TungstenTestMass(experiment = StanfordMassSimplified(), radial_distance = 0.0), tungsten_positions = [4.0])

    def signal(time_discretization: int) -> Decimal:
        return total_phase(interferometer = mzi(), time_discretization = time_discretization, **test_mass) - total_phase(interferometer = mzi(), time_discretization = time_discretization)

    assert relative_deviation(value = signal(time_discretization = 1000), reference = signal(time_discretization = 2000)) < 1e-8
    # The default is 1000 time steps.
    assert total_phase(interferometer = mzi(), **test_mass) == total_phase(interferometer = mzi(), time_discretization = 1000, **test_mass)


''' The signal of a test mass is the phase with the test mass minus the phase without it (two runs). In first order perturbation theory, it is - (m / hbar) times the integral
of the potential of the test mass along both arms, upper minus lower. We integrate this potential along the trajectories that numerical_phases returns (trapezoidal rule
over the time steps) and compare it to the difference of the total phases. For the simplified Stanford mass at 4 m (signal - 1.6818e-3 rad), both agree to 7e-7 to 9e-7 for 400 time steps per free propagation, with and without the finite speed of light
and a gravity gradient. This remainder is the error of the trapezoidal rule: The perturbation theory itself holds to 1e-7 here.
Note (previous version): The former argument only_tungsten = True gave this integral as the propagation phase of a single run (to 3e-11 to 1e-7 of the difference of the two runs),
next to the separation and the kick phase of the full field. '''
@pytest.mark.parametrize("include_FSL", [False, True])
@pytest.mark.parametrize("gravity_model", ["homogeneous", "constant gradient"])
def test_test_mass_signal_is_the_integral_of_its_potential_along_the_arms(gravity_model, include_FSL):
    test_mass = TungstenTestMass(experiment = StanfordMassSimplified(), radial_distance = 0.0)
    tungsten_positions = [4.0]
    initial_height = Decimal(0)
    settings: dict[str, Any] = dict(
        interferometer = mzi(interaction_type = "Two_Photon", k_vector = [k_Rb / 2, k_Rb / 2]),
        initial_height = initial_height,
        initial_velocity = 10,
        gravity_model = gravity_model,
        include_FSL_contribution = include_FSL,
        time_discretization = 400
    )

    phases_without_test_mass = numerical_phases(**settings)
    phases_with_test_mass = numerical_phases(test_mass = test_mass, tungsten_positions = tungsten_positions, **settings)
    signal = sum(phases_with_test_mass[:3]) - sum(phases_without_test_mass[:3])

    def test_mass_potential(height: Decimal) -> Decimal:

        """ Potential of the test mass alone: the potential with minus the potential without the test mass. """
        potential_with_test_mass = gm.model_phi(h = height, model = gravity_model, absolute_time = Decimal(0), test_mass = test_mass, tungsten_positions = tungsten_positions)
        potential_without_test_mass = gm.model_phi(h = height, model = gravity_model, absolute_time = Decimal(0))
        return potential_with_test_mass - potential_without_test_mass

    def potential_integral(trajectory: list) -> Decimal:

        """ Integral of the test mass potential over time along one arm. Each entry of the trajectory is [height at the end of a step, length of the step, internal state]. """
        integral = Decimal(0)
        start_potential = test_mass_potential(height = initial_height)
        for step_index in range(len(trajectory)):
            end_potential = test_mass_potential(height = trajectory[step_index][0])
            integral += trajectory[step_index][1] * (start_potential + end_potential) / 2
            start_potential = end_potential

        return integral

    hbar_over_m = Decimal(scp.hbar / (87 * scp.proton_mass))
    upper_integral = potential_integral(trajectory = phases_with_test_mass[3])
    lower_integral = potential_integral(trajectory = phases_with_test_mass[4])
    first_order_signal = - (upper_integral - lower_integral) / hbar_over_m

    assert abs(signal) > 10 ** -3
    assert relative_deviation(value = first_order_signal, reference = signal) < 2 * 10 ** -6


''' The phase is second order in the time step (velocity Verlet, see atom_step): In the constant gradient, each part (propagation, separation and kick phase)
of a Bragg MZI (k_Rb, T = 1 s) changes 4 times as much from 250 to 500 steps as from 500 to 1000 steps (measured 4.000000 for each part, 3.9997 for the total).
With 1000 steps, the kick and the propagation phase are each still off by about 4e-5 rad, with opposite signs, s.t. they cancel in the total.
Note (previous version): With the semi-implicit Euler steps (velocity from the acceleration at the height after the step), the ratios were about 2 (first order),
and the propagation and the separation phase each differed by about 0.12 rad between 1000 and 2000 steps (with opposite signs). '''
def test_phase_is_second_order_in_the_time_step():
    interferometer = mzi(interaction_type = "Two_Photon", k_vector = [k_Rb / 2, k_Rb / 2])

    phases = list()
    for time_discretization in [250, 500, 1000]:
        phases.append(
            numerical_phases(
                interferometer = interferometer,
                initial_height = 0,
                initial_velocity = 10,
                gravity_model = "constant gradient",
                include_FSL_contribution = False,
                include_Doppler_effect = False,
                time_discretization = time_discretization
            )
        )

    """ Ratio of the changes for each part (index 0 to 2) and for the total. """
    for part in range(3):
        ratio = (phases[0][part] - phases[1][part]) / (phases[1][part] - phases[2][part])
        assert abs(ratio - 4) < 10 ** -3

    totals = list()
    for index in range(len(phases)):
        totals.append(phases[index][0] + phases[index][1] + phases[index][2])

    assert abs((totals[0] - totals[1]) / (totals[1] - totals[2]) - 4) < 10 ** -2


def test_swapping_the_arms_flips_the_sign():
    assert abs(total_phase(interferometer = mzi()) + total_phase(interferometer = swapped_mzi())) < Decimal("1e-20")


def test_single_and_two_photon_transitions_agree_without_fsl():
    single = total_phase(interferometer = mzi(T = 1, n = 1, interaction_type = "Single_Photon", k_vector = k_Rb))
    double = total_phase(interferometer = mzi(T = 1, n = 1, interaction_type = "Two_Photon", k_vector = [k_Rb / 2, k_Rb / 2]))

    assert abs(single / double - 1) < Decimal("1e-20")


''' In a homogeneous field (and without FSL) the propagation phase and separation phase of a closed MZI vanish. The full phase is the laser (kick) phase. '''
def test_only_kick_phase_survives_in_homogeneous_field():
    propagation, separation, kick, _, _ = numerical_phases(
        interferometer = mzi(),
        initial_height = 0,
        initial_velocity = 10,
        gravity_model = "homogeneous",
        include_FSL_contribution = False,
        include_Doppler_effect = False
    )

    assert abs(propagation) < Decimal("1e-25")
    assert abs(separation) < Decimal("1e-25")
    assert kick < 0


# ~~~~~~~~~~~~~~~~~~~~~~~~~~
# ~~~ Correction terms ~~~
# ~~~~~~~~~~~~~~~~~~~~~~~~~~

''' Gravity gradient Gamma = DEFAULT_GRAVITY_GRADIENT: phase = -k g T^2 + k Gamma T^2 (z0 + (v0 + v_rec / 2) T - 7/12 g T^2) (e.g. Peters et al., Metrologia 38, 25 (2001),
doi:10.1088/0026-1394/38/1/4). The formula is first order in Gamma. The terms of order Gamma^2 T^2 make up the remaining relative deviation of ~2e-6. '''
@pytest.mark.parametrize("initial_height, initial_velocity", [(0, 10), (2, 8), (0, 0)])
def test_gravity_gradient_correction(initial_height, initial_velocity):
    T = Decimal(1)
    interferometer = mzi(T = T, lower_laser_height = -20, baseline = 40)  # The dropped atoms (v0 = 0) fall to -19.6 m.
    homogeneous = total_phase(interferometer = interferometer, initial_height = initial_height, initial_velocity = initial_velocity)
    gradient = total_phase(interferometer = interferometer, initial_height = initial_height, initial_velocity = initial_velocity, gravity_model = "constant gradient")

    v_rec = Decimal(scp.hbar) * k_clock / (87 * Decimal(scp.proton_mass))
    expected = k_clock * DEFAULT_GRAVITY_GRADIENT * T ** 2 * (Decimal(initial_height) + (Decimal(initial_velocity) + v_rec / 2) * T - Decimal(7) / 12 * DEFAULT_G * T ** 2)

    assert relative_deviation(value = gradient - homogeneous, reference = expected) < 1e-5


''' Equivalence principle: In a homogeneous field the phase must not depend on the mass of the atom. '''
def test_phase_does_not_depend_on_mass_in_homogeneous_field():
    light = total_phase(interferometer = mzi(T = Decimal("0.2"), n = 5, k_vector = k_Rb), initial_velocity = 2)
    heavy = total_phase(interferometer = mzi(T = Decimal("0.2"), n = 5, nucleon_number = 87 * 10 ** 6, k_vector = k_Rb), initial_velocity = 2)

    assert abs(light - heavy) < Decimal("1e-20")


''' Recoil x gradient: The kicked arm is on average v_rec T / 2 higher, which adds hbar (N k)^2 Gamma T^3 / (2 m) to the gradient correction (Peters et al., Metrologia 38, 25 (2001),
doi:10.1088/0026-1394/38/1/4). Without FSL it is the only mass dependent term, i.e. the phase difference between Rb and a practically infinitely heavy atom.
The separation phase has to use the output velocities after the last pulse, also without detection time (otherwise it cancels the term exactly). '''
@pytest.mark.parametrize("detection_time", [Decimal(0), Decimal("0.01")])
def test_recoil_gravity_gradient_term(detection_time: Decimal) -> None:
    T, n, nucleon_number = Decimal("0.2"), 5, 87
    settings: dict[str, Any] = dict(initial_velocity = 2, gravity_model = "constant gradient", detection_time = detection_time)

    light = total_phase(interferometer = mzi(T = T, n = n, nucleon_number = nucleon_number, k_vector = k_Rb), **settings)
    heavy = total_phase(interferometer = mzi(T = T, n = n, nucleon_number = nucleon_number * 10 ** 6, k_vector = k_Rb), **settings)

    expected = Decimal(scp.hbar) * (n * k_Rb) ** 2 * DEFAULT_GRAVITY_GRADIENT * T ** 3 / (2 * nucleon_number * Decimal(scp.proton_mass))

    assert relative_deviation(value = light - heavy, reference = expected) < 10 ** -5


''' A constant additional acceleration (e.g. from the Sun and the Moon) has to shift the g estimate by exactly this acceleration. '''
@pytest.mark.parametrize("model", ["homogeneous", "constant gradient"])
def test_additional_acceleration_shifts_g_estimate(model):
    acceleration = Decimal("1e-3")
    without = total_phase(interferometer = mzi(), gravity_model = model)
    with_acceleration = total_phase(interferometer = mzi(), gravity_model = model, add_gravity = acceleration)

    shift = g_estimate(phase = with_acceleration - without, n = 1, k = k_clock, T = 1)

    assert relative_deviation(value = shift, reference = acceleration) < 10 ** -5


''' The test above does not see on which g the trajectory is based: Without FSL, the total MZI phase only depends on the g of the potential, since kick and propagation phase compensate the g of the trajectory.
Hence the trajectory itself: With an additional acceleration a, the atoms fall a (2 T)^2 / 2 further until the end of the MZI. '''
@pytest.mark.parametrize("model", ["homogeneous", "constant gradient"])
def test_additional_acceleration_accelerates_the_atoms(model: str) -> None:
    acceleration, T = Decimal("1e-6"), Decimal(1)
    settings: dict[str, Any] = dict(interferometer = mzi(T = T), initial_height = 0, initial_velocity = 10, gravity_model = model, include_FSL_contribution = False, include_Doppler_effect = False)

    without = numerical_phases(**settings)
    with_acceleration = numerical_phases(add_gravity = acceleration, **settings)

    for arm in (3, 4):
        assert relative_deviation(value = with_acceleration[arm][-1][0] - without[arm][-1][0], reference = - acceleration * (2 * T) ** 2 / 2) < 10 ** -5


''' gravity_model sets the field for the potential and the trajectories. trajectory_gravity_model only overrides it for the trajectories, which then differ. '''
def test_trajectory_gravity_model_defaults_to_gravity_model() -> None:
    settings: dict[str, Any] = dict(interferometer = mzi(), initial_height = 0, initial_velocity = 10, include_FSL_contribution = False, include_Doppler_effect = False)

    default = numerical_phases(gravity_model = "constant gradient", **settings)
    explicit = numerical_phases(gravity_model = "constant gradient", trajectory_gravity_model = "constant gradient", **settings)
    unperturbed_trajectories = numerical_phases(gravity_model = "constant gradient", trajectory_gravity_model = "homogeneous", **settings)

    assert default == explicit
    assert default[3] != unperturbed_trajectories[3]


''' The former names ideal_potential and ideal_trajectory still work until version 1.0, with a DeprecationWarning. Both had the default "homogeneous",
so a former name alone has to give the same result as before, also through the wrappers. '''
@pytest.mark.parametrize("former, potential, trajectory", [
    (dict(ideal_potential = "constant gradient"), "constant gradient", "homogeneous"),
    (dict(ideal_trajectory = "constant gradient"), "homogeneous", "constant gradient"),
    (dict(ideal_potential = "constant gradient", ideal_trajectory = "constant gradient"), "constant gradient", "constant gradient"),
])
def test_former_gravity_model_names_are_deprecated(former: dict[str, Any], potential: GravityModel, trajectory: GravityModel) -> None:
    settings: dict[str, Any] = dict(interferometer = mzi(), include_FSL_contribution = False, include_Doppler_effect = False)
    expected = numerical_phases(initial_height = 0, initial_velocity = 10, gravity_model = potential, trajectory_gravity_model = trajectory, **settings)

    with pytest.warns(DeprecationWarning, match = "gravity_model"):
        assert numerical_phases(initial_height = 0, initial_velocity = 10, **former, **settings) == expected
    with pytest.warns(DeprecationWarning, match = "gravity_model"):
        assert ni.num_phase_with_origin(init_height = 0, init_velocity = 10, **former, **settings) == expected[0] + expected[1] + expected[2]


def test_former_and_new_gravity_model_names_are_not_mixed() -> None:
    former: dict[str, Any] = dict(ideal_trajectory = "homogeneous")
    with pytest.raises(TypeError, match = "not both"):
        numerical_phases(interferometer = mzi(), initial_height = 0, initial_velocity = 10, gravity_model = "constant gradient", **former)


''' The removed argument print_trajectory is still accepted until version 1.0, with a DeprecationWarning. It no longer has an effect: The phases are those of a call
without it, also through the wrappers, and no figure is opened (plot_trajectories shows the plot now). '''
@pytest.mark.parametrize("print_trajectory", [True, False])
def test_removed_argument_print_trajectory_is_deprecated(print_trajectory):
    import matplotlib.pyplot as mpl

    settings: dict[str, Any] = dict(interferometer = mzi(), include_FSL_contribution = False, include_Doppler_effect = False, time_discretization = 20)
    expected = numerical_phases(initial_height = 0, initial_velocity = 10, **settings)
    expected_gradiometer = numerical_same_interferometer_height_difference(init_height = Decimal(0), init_velocity = Decimal(10), height_delta = Decimal(1), **settings)

    # The removed argument is passed as a dictionary, since the signatures (and with them the type checker) no longer know it.
    removed: dict[str, Any] = dict(print_trajectory = print_trajectory)

    with pytest.warns(DeprecationWarning, match = "plot_trajectories"):
        assert numerical_phases(initial_height = 0, initial_velocity = 10, **removed, **settings) == expected

    with pytest.warns(DeprecationWarning, match = "plot_trajectories"):
        assert num_phase_with_origin(init_height = 0, init_velocity = 10, **removed, **settings) == expected[0] + expected[1] + expected[2]

    with pytest.warns(DeprecationWarning, match = "plot_trajectories"):
        assert numerical_same_interferometer_height_difference(init_height = Decimal(0), init_velocity = Decimal(10), height_delta = Decimal(1), **removed, **settings) == expected_gradiometer

    assert len(mpl.get_fignums()) == 0


''' The removed argument only_tungsten is still accepted until version 1.0 with its former default False, with a DeprecationWarning and the same phases, also through the wrappers.
only_tungsten = True raises a ValueError instead: Ignoring it would silently return the full propagation phase instead of the part of the test mass. '''
def test_removed_argument_only_tungsten_is_deprecated():
    settings: dict[str, Any] = dict(
        interferometer = mzi(),
        include_FSL_contribution = False,
        include_Doppler_effect = False,
        time_discretization = 20,
        test_mass = TungstenTestMass(experiment = StanfordMassSimplified(), radial_distance = 0.0),
        tungsten_positions = [4.0]
    )
    expected = numerical_phases(initial_height = 0, initial_velocity = 10, **settings)

    # The removed argument is passed as a dictionary, since the signatures (and with them the type checker) no longer know it.
    former_default: dict[str, Any] = dict(only_tungsten = False)
    removed_option: dict[str, Any] = dict(only_tungsten = True)

    with pytest.warns(DeprecationWarning, match = "only_tungsten"):
        assert numerical_phases(initial_height = 0, initial_velocity = 10, **former_default, **settings) == expected

    with pytest.warns(DeprecationWarning, match = "only_tungsten"):
        assert num_phase_with_origin(init_height = 0, init_velocity = 10, **former_default, **settings) == expected[0] + expected[1] + expected[2]

    with pytest.raises(ValueError, match = "minus the phase without it"):
        numerical_phases(initial_height = 0, initial_velocity = 10, **removed_option, **settings)

    with pytest.raises(ValueError, match = "minus the phase without it"):
        num_phase_with_origin(init_height = 0, init_velocity = 10, **removed_option, **settings)


''' plot_trajectories calls numerical_phases with the given arguments and plots the trajectories that it returns: one line per arm (upper arm black, lower arm red),
which starts at the initial height at t = 0 and then follows the heights at the ends of the time steps. The other arguments are passed on to numerical_phases:
Here the number of time steps sets the number of points, and the gravity gradient changes the heights.
Note (previous version): The plot was the argument print_trajectory of numerical_phases and its wrappers, without a test. '''
@pytest.mark.parametrize("include_FSL", [True, False])
def test_plot_trajectories_shows_both_arms_of_numerical_phases(include_FSL):
    initial_height = Decimal("0.5")
    settings: dict[str, Any] = dict(
        interferometer = mzi(interaction_type = "Two_Photon", k_vector = [k_Rb / 2, k_Rb / 2]),
        initial_height = initial_height,
        initial_velocity = 10,
        gravity_model = "constant gradient",
        detection_time = Decimal("0.1"),
        include_FSL_contribution = include_FSL,
        time_discretization = 20
    )

    phases = numerical_phases(**settings)
    figure = plot_trajectories(show = False, **settings)

    assert len(figure.axes) == 1
    lines = figure.axes[0].get_lines()
    assert len(lines) == 2
    assert lines[0].get_color() == "black"
    assert lines[1].get_color() == "red"
    assert lines[0].get_label() == "Upper arm"
    assert lines[1].get_label() == "Lower arm"

    for arm in range(2):
        trajectory = phases[3 + arm]
        plotted_times = np.asarray(lines[arm].get_xdata(), dtype = float)
        plotted_heights = np.asarray(lines[arm].get_ydata(), dtype = float)

        """ The two free propagations between the pulses have 20 steps each. With the start, the plot has one point more than the trajectory has steps. """
        assert len(trajectory) > 2 * 20
        assert len(plotted_times) == len(trajectory) + 1
        assert len(plotted_heights) == len(trajectory) + 1

        assert plotted_times[0] == 0
        assert plotted_heights[0] == float(initial_height)

        time = Decimal(0)
        for step_index in range(len(trajectory)):
            time += trajectory[step_index][1]
            assert plotted_times[step_index + 1] == float(time)
            assert plotted_heights[step_index + 1] == float(trajectory[step_index][0])

        """ Both arms end at the detection, 2 T + 0.1 s after the first pulse (plus the light travel times with the finite speed of light, below 10 ** -7 s). """
        assert abs(plotted_times[-1] - 2.1) < 10 ** -6

    """ The arms separate by v_rec T = hbar k T / m for T = 1 s and close again. """
    upper_heights = np.asarray(lines[0].get_ydata(), dtype = float)
    lower_heights = np.asarray(lines[1].get_ydata(), dtype = float)
    largest_separation = 0.0
    for step_index in range(len(upper_heights)):
        largest_separation = max(largest_separation, upper_heights[step_index] - lower_heights[step_index])

    recoil_separation = float(scp.hbar * float(k_Rb) / (87 * scp.proton_mass))
    assert abs(largest_separation / recoil_separation - 1) < 10 ** -3
    assert abs(upper_heights[-1] - lower_heights[-1]) < 10 ** -6


''' plot_trajectories opens the plot window (matplotlib.pyplot.show) by default and only builds the figure with show = False. '''
def test_plot_trajectories_opens_the_window_only_with_show(monkeypatch):
    import matplotlib.pyplot as mpl

    show_calls = list[int]()
    monkeypatch.setattr(mpl, "show", lambda: show_calls.append(1))

    settings: dict[str, Any] = dict(
        interferometer = mzi(),
        initial_height = 0,
        initial_velocity = 10,
        include_FSL_contribution = False,
        time_discretization = 5
    )

    plot_trajectories(show = False, **settings)
    assert len(show_calls) == 0

    plot_trajectories(**settings)
    assert len(show_calls) == 1


''' The noise list knows 'Mirror Jitter' and 'Laser Phase'. Unknown entries, e.g. the removed 'Gravity' noise, the former name 'Seismic' of the mirror jitter or typos,
are rejected instead of being ignored silently. '''
@pytest.mark.parametrize("noise_source", ["Gravity", "Seismic", "mirror jitter"])
def test_unknown_noise_source_is_rejected(noise_source: str) -> None:
    interferometer = mzi()
    interferometer.noise = [noise_source]

    with pytest.raises(ValueError, match = "Unknown noise source"):
        total_phase(interferometer = interferometer)


def test_gravitational_wave_response_is_linear_in_strain():
    settings = dict(interferometer = mzi(clock = True), include_FSL_contribution = True, include_Doppler_effect = True, include_internal_state_changes = True)
    reference = total_phase(**settings)
    response_1 = total_phase(gw = GravWave(frequency = 0.3, strain = 10 ** -12), **settings) - reference
    response_2 = total_phase(gw = GravWave(frequency = 0.3, strain = 2 * 10 ** -12), **settings) - reference

    assert response_1 != 0
    assert abs(response_2 / response_1 - 2) < Decimal("1e-6")


def test_gravitational_wave_without_strain_changes_nothing():
    settings = dict(interferometer = mzi(clock = True), include_FSL_contribution = True, include_Doppler_effect = True, include_internal_state_changes = True)

    assert total_phase(gw = GravWave(frequency = 0.3, strain = 0), **settings) == total_phase(**settings)


''' Precision of the propagation phase with internal states: The gravitational wave response of the gradiometer of Fig. 3 of Werner, Alibabaei and Gaaloul, doi:10.48550/arXiv.2609.01227
(Sr, Q = 5, n = 1, T = 0.5 s, f = 1 Hz, L = 69.3274 m, see gradiometer_gravitational_wave_response) is linear in the strain down to h = 1e-24, i.e. a response of 6e-15 rad.
Measured deviation from the response at h = 1e-15: 3.7e-14 (light up) and 2.4e-14 (light down). Further down, the 45 digits of the phases limit the response to about 1e-28 rad
(h = 1e-27: 3.6e-11 and 1.6e-11, h = 1e-30: 3.1e-8 and 4.2e-8, h = 1e-33: 3.6e-6 and 2.6e-5).
Note (previous version): photon_atom_interaction_time searched the interaction time in steps down to 1e-37 s, i.e. 2.7e-22 rad of the clock frequency per pulse.
This limited the response to about 1e-21 rad: The deviation was 2.4e-8 (light up) and 6.7e-8 (light down) at h = 1e-24, 8.1e-5 and 5.7e-6 at h = 1e-27
and 14 % and 9 % at h = 1e-30, and the test allowed 1e-6.
Note (previous version): The Lagrangian contained the rest energy - c^2 of the atoms, about - 4.5e17 m^2/s for each arm of 2 Q T = 5 s. With 45 digits, the action of each arm was rounded
to 1e-27 m^2/s, i.e. 1.38e-18 rad, and small responses were multiples of this step. The deviation was 5.8e-4 (light up) and 1.2e-3 (light down) at h = 1e-24,
and h = 1e-27 and h = 1e-30 gave +2.8e-18 rad and +1.4e-18 rad instead of -6.2e-18 rad and -6.2e-21 rad (light up). '''
@pytest.mark.parametrize("direction", ["Up", "Down"])
def test_clock_gradiometer_gravitational_wave_response_is_linear_down_to_small_strain(direction):
    settings: dict[str, Any] = dict(
        interferometer = create_MZI(
            time = Decimal("0.5"),
            diamonds = 5,
            N_LMT = 1,
            k_eff = k_Sr,
            lower_laser_height = -1,
            baseline = 102,
            direction = direction
        ),
        height_delta = Decimal("69.3274"),
        init_height = Decimal(0),
        init_velocity = Decimal("24.525"),
        include_internal_state_changes = True,
        time_discretization = 100,
    )
    large_strain = Decimal(10) ** -15
    small_strain = Decimal(10) ** -24

    reference = numerical_same_interferometer_height_difference(**settings)
    large_response = numerical_same_interferometer_height_difference(
        gw = GravWave(
            frequency = 1,
            strain = large_strain
        ),
        **settings
    ) - reference
    small_response = numerical_same_interferometer_height_difference(
        gw = GravWave(
            frequency = 1,
            strain = small_strain
        ),
        **settings
    ) - reference

    assert relative_deviation(value = small_response / small_strain, reference = large_response / large_strain) < 10 ** -12


def gradiometer_gravitational_wave_response(
        direction: str,
        kick: int,
        n: int
    ) -> dict[str, Decimal]:

    """ Gravitational wave response (phase with minus without the wave) of the gradiometer of Fig. 3 of Werner, Alibabaei and Gaaloul, doi:10.48550/arXiv.2609.01227, with n photon momenta per pulse, light in the direction
    "Up" (kick = 1) or "Down" (kick = -1). Lower minus upper ensemble, as numerical_same_interferometer_height_difference.
    Returns a dictionary with the response of the propagation, separation and kick phase ("Propagation", "Separation", "Kick"),
    the analytical response 2 Q n k h L sinc(n w L / 2c) cos(w (n - 1) L / 2c) cos(w L / 2c) ("Analytical") and the velocity v_end = v0 - 2 Q g T of the atoms at the last pulse ("Final velocity"). """
    T = Decimal("0.5")
    Q = 5
    L = Decimal("69.3274")
    h = 10 ** -15
    f = 1
    recoil_velocity = n * Decimal(scp.hbar) * k_Sr / (87 * Decimal(scp.m_p))
    # Launch velocity g Q T (the atoms fall back after 2 Q T), reduced by the recoil of the first pulse along its kick direction, as in the code of the paper.
    initial_velocity = Decimal("9.81") * Q * T - kick * recoil_velocity
    settings: dict[str, Any] = dict(
        interferometer = create_MZI(
            time = T,
            diamonds = Q,
            N_LMT = n,
            k_eff = k_Sr,
            lower_laser_height = -1,
            baseline = 102,
            direction = direction
        ),
        height_delta = L,
        init_height = Decimal(0),
        init_velocity = initial_velocity,
        include_internal_state_changes = True,
        time_discretization = 100,
    )

    response = dict[str, Decimal]()
    for phase_output in ("Propagation", "Separation", "Kick"):
        phase_with_gw = numerical_same_interferometer_height_difference(
            gw = GravWave(frequency = f, strain = h),
            phase_output = phase_output,
            **settings
        )
        phase_without_gw = numerical_same_interferometer_height_difference(
            phase_output = phase_output,
            **settings
        )
        response[phase_output] = phase_with_gw - phase_without_gw

    x = 2 * np.pi * f * float(L) / (2 * scp.speed_of_light)
    response["Analytical"] = Decimal(2 * Q * n * float(k_Sr) * h * float(L) * np.sin(n * x) / (n * x) * np.cos((n - 1) * x) * np.cos(x))
    # The atoms fall in the default field of the wrapper, DEFAULT_G.
    response["Final velocity"] = initial_velocity - 2 * Q * DEFAULT_G * T

    return response


''' Absolute gravitational wave response of a gradiometer, set up as in Fig. 3 of Werner, Alibabaei and Gaaloul, "Terrestrial gravitational wave detection with atom interferometers", doi:10.48550/arXiv.2609.01227:
Sr clock transition (698 nm), Q = 5 diamonds, n = 1, T = 0.5 s, f = 1 Hz, both ensembles separated by L = 69.3274 m. The strain h sin(w t + pi/2) gives the full response on resonance,
2 Q n k h L sinc(n w L / 2c) cos(w (n - 1) L / 2c) cos(w L / 2c). Both light directions give the same magnitude, the response has the opposite sign of the momentum transfer.
The sum of the propagation, separation and kick phase agrees with the formula to 7e-12 (light up) and 5e-11 (light down), with 100 and with 1000 time steps.
These relative deviations scale with the strain (checked from h = 1e-21 to h = 1e-9).
Their split is bookkeeping:
- The kick phase does not see the wave, since the imprinted phase is the laser phase at the emission.
- The separation phase carries the part s v_end / (n c) of the response (s = +1 for light up, -1 for light down; v_end = v0 - 2 Q g T is the velocity at the last pulse, about - v0).
  Measured to 4e-8 (light up) and 2.3e-7 (light down), 1.6e-6 for n = 3 (see test_gradiometer_gravitational_wave_response_with_lmt_matches_analytical_formula).
- The propagation phase carries the rest.
Note (previous version): The test compared the propagation phase alone with the formula (tolerance 1e-6). Its deviation of 8e-8 was the part v_end / c of the separation phase. '''
@pytest.mark.parametrize("direction, kick", [("Up", 1), ("Down", -1)])
def test_gradiometer_gravitational_wave_response_matches_analytical_formula(direction, kick):
    n = 1
    response = gradiometer_gravitational_wave_response(
        direction = direction,
        kick = kick,
        n = n
    )
    total_response = response["Propagation"] + response["Separation"] + response["Kick"]

    assert relative_deviation(value = - kick * total_response, reference = response["Analytical"]) < 2 * 10 ** -10
    assert abs(response["Kick"]) < Decimal(10) ** -30
    assert relative_deviation(value = response["Separation"], reference = kick * response["Final velocity"] / (n * c) * total_response) < 10 ** -6


''' Gravitational wave response of a single clock MZI (6.8 GHz transition, Q diamonds with T = 1 / 2f, launched with Q g T from z = 0, lasers at z = -1 m and z = 101 m), as in Fig. 6 of
Werner, Alibabaei and Gaaloul, doi:10.48550/arXiv.2609.01227. To leading order, the strain h sin(w t + pi/2) stretches the light path from the emitting laser to the atom at the pulse i (time t_i, height z_i)
by h |z_i - z_laser| / 2. With the weights c_i = -1 of the first and the last pulse and c_i = 2 (-1)^(i + 1) of the pulses in between, this gives the estimate
    - k / 2 sum_i c_i |z_i - z_laser| h sin(w t_i + pi/2).
Measured deviation: 6e-9 (light up) and 1.6e-9 (light down) at 1 Hz (Q = 5), 5.8e-9 and 1.7e-9 at 8 Hz (Q = 42). The remaining difference is the same for both light directions,
1.8e-11 rad at 1 Hz and 1.6e-10 rad at 8 Hz.
The response depends on the position of the emitting laser: Light up starts at the lower laser (z = -1 m), light down at the upper laser (z = 101 m), far from the atoms.
With light down, the response is 3.8 times (1 Hz) and 3.3 times (8 Hz) larger. '''
@pytest.mark.parametrize("direction", ["Up", "Down"])
@pytest.mark.parametrize("f, Q", [(1, 5), pytest.param(8, 42, marks = pytest.mark.slow)])
def test_single_clock_mzi_gravitational_wave_response_matches_leading_order_estimate(f, Q, direction):
    T = 1 / Decimal(2 * f)
    h = 10 ** -7
    lower_laser_height = Decimal(-1)
    baseline = Decimal(102)
    initial_velocity = DEFAULT_G * Q * T
    settings: dict[str, Any] = dict(
        interferometer = create_MZI(
            time = T,
            diamonds = Q,
            N_LMT = 1,
            k_eff = k_clock,
            lower_laser_height = lower_laser_height,
            baseline = baseline,
            direction = direction
        ),
        initial_velocity = initial_velocity,
        include_FSL_contribution = True,
        include_Doppler_effect = True,
        include_internal_state_changes = True
    )
    response = total_phase(gw = GravWave(frequency = f, strain = h), **settings) - total_phase(**settings)

    if direction == "Up":
        laser_height = lower_laser_height

    else:
        laser_height = lower_laser_height + baseline

    estimate = Decimal(0)
    for i in range(2 * Q + 1):
        t = i * T
        z = initial_velocity * t - DEFAULT_G * t ** 2 / 2
        if i == 0 or i == 2 * Q:
            weight = -1

        else:
            weight = 2 * (-1) ** (i + 1)

        estimate += weight * abs(z - laser_height) * Decimal(h) * Decimal(np.sin(2 * np.pi * f * float(t) + np.pi / 2))

    estimate = - k_clock * estimate / 2

    assert relative_deviation(value = response, reference = estimate) < 10 ** -8


''' Gravitational wave response of a two-photon gradiometer: Rb MZI (k_eff = 4 pi / 780 nm, T = 0.5 s, launched with g T), both ensembles separated by L = 69.3274 m, mirror at z = -1 m,
upper laser at z = 101 m. The strain h sin(w t + pi/2) with f = 1 Hz gives the full response on resonance, 2 k_eff h L, as for single photon pulses
(test_gradiometer_gravitational_wave_response_matches_analytical_formula); the response has the opposite sign of the momentum transfer.
The sum of the propagation, separation and kick phase agrees with it to 1e-11, with 100 and with 1000 time steps. Unlike for single photon pulses, the signal is in the kick phase:
The atom gives the photon energy back to laser 2 at once and keeps only hbar (w_1 - w_2), while laser 2 is emitted later than laser 1 by 2 (z - z_mirror) (1 + h / 2) / c
(see two_photon_height_above_mirror in numerical_interferometer.py).
- Bragg: The propagation and the separation phase cancel up to the kinetic energy, 2e-11 of the response.
- Raman (resonant pair, k_1 - k_2 = w_0 / c): The propagation phase carries the share (k_1 - k_2) / (k_1 + k_2) = 8.8e-6 of the response (internal energy of the excited state),
  measured to 2e-6 (the kinetic part of Bragg).
Note (previous version): The spatial kick phase used the height above the mirror without the wave. Both gradiometers responded with 1e-11 of 2 k_eff h L. '''
@pytest.mark.parametrize("pulse_type", ["Bragg", "Raman"])
def test_two_photon_gradiometer_gravitational_wave_response_matches_analytical_formula(pulse_type):
    T = Decimal("0.5")
    L = Decimal("69.3274")
    h = 10 ** -15
    f = 1
    clock_frequency = Decimal(2 * scp.pi * 6.8 * 10 ** 9)

    if pulse_type == "Raman":
        k_vector = [k_Rb / 2 + clock_frequency / (2 * c), k_Rb / 2 - clock_frequency / (2 * c)]
        internal_state_share = (k_vector[0] - k_vector[1]) / k_Rb

    else:
        k_vector = [k_Rb / 2, k_Rb / 2]
        internal_state_share = Decimal(0)

    settings: dict[str, Any] = dict(
        interferometer = mzi(
            T = T,
            interaction_type = "Two_Photon",
            clock = pulse_type == "Raman",
            k_vector = k_vector,
            lower_laser_height = -1,
            baseline = 102
        ),
        height_delta = L,
        init_height = Decimal(0),
        init_velocity = DEFAULT_G * T,
        include_FSL_contribution = True,
        include_Doppler_effect = True,
        include_internal_state_changes = pulse_type == "Raman",
        time_discretization = 100,
    )

    response = dict[str, Decimal]()
    for phase_output in ("Propagation", "Separation", "Kick"):
        phase_with_gw = numerical_same_interferometer_height_difference(
            gw = GravWave(frequency = f, strain = h),
            phase_output = phase_output,
            **settings
        )
        phase_without_gw = numerical_same_interferometer_height_difference(
            phase_output = phase_output,
            **settings
        )
        response[phase_output] = phase_with_gw - phase_without_gw

    total_response = response["Propagation"] + response["Separation"] + response["Kick"]
    atom_response = response["Propagation"] + response["Separation"]
    analytical_response = - 2 * k_Rb * Decimal(h) * L

    assert relative_deviation(value = total_response, reference = analytical_response) < 10 ** -10

    if pulse_type == "Raman":
        assert relative_deviation(value = atom_response, reference = internal_state_share * total_response) < 10 ** -5

    else:
        assert abs(atom_response / total_response) < 10 ** -9


''' Gravitational wave response of a single two-photon MZI (Rb, k_eff = 4 pi / 780 nm, T = 0.5 s, f = 1 Hz, launched with g T from z = 0, upper laser B = 102 m above the mirror).
To leading order, the strain h sin(w t + pi/2) stretches the height of the atom above the retro-reflection mirror, as the light measures it, by h (z_i - z_mirror) / 2 at the pulse i
(time t_i, mean height z_i of both arms: the trajectory without recoil plus half the recoil displacement v_rec t_i). With the weights 1, -2, 1 of the pulses this gives the estimate
    k_eff / 2 sum_i c_i (z_i - z_mirror) h sin(w t_i + pi/2).
A Raman pulse (resonant pair, k_1 - k_2 = w_0 / c) excites the atom when laser 1 arrives, after the way via the mirror: The whole baseline adds
    (k_1 - k_2) B / 2 sum_i c_i h sin(w t_i + pi/2)
to the response (2.9e-3 rad here, in the propagation phase), which cancels in a gradiometer.
Measured deviation: 6e-10 (mirror at z = -1 m) and 4e-11 (mirror at z = -30 m), for Bragg and Raman, with and without the Doppler effect; the remaining difference of 3e-9 rad is
the kinetic part of the propagation phase. The response depends on the position of the mirror: It is 19 times larger with the mirror at z = -30 m.
Note (previous version): The test covered Bragg pulses only (test_single_bragg_mzi_gravitational_wave_response_matches_leading_order_estimate). For Raman pulses, the temporal kick phase
cancelled the baseline term of the propagation phase. '''
@pytest.mark.parametrize("include_Doppler_effect", [True, False])
@pytest.mark.parametrize("mirror_height", [-1, -30])
@pytest.mark.parametrize("pulse_type", ["Bragg", "Raman"])
def test_single_two_photon_mzi_gravitational_wave_response_matches_leading_order_estimate(pulse_type, mirror_height, include_Doppler_effect):
    T = Decimal("0.5")
    h = 10 ** -7
    f = 1
    baseline = Decimal(102)
    initial_velocity = DEFAULT_G * T
    recoil_velocity = Decimal(scp.hbar) * k_Rb / (87 * Decimal(scp.m_p))
    clock_frequency = Decimal(2 * scp.pi * 6.8 * 10 ** 9)

    if pulse_type == "Raman":
        k_vector = [k_Rb / 2 + clock_frequency / (2 * c), k_Rb / 2 - clock_frequency / (2 * c)]

    else:
        k_vector = [k_Rb / 2, k_Rb / 2]

    settings: dict[str, Any] = dict(
        interferometer = mzi(
            T = T,
            interaction_type = "Two_Photon",
            clock = pulse_type == "Raman",
            k_vector = k_vector,
            lower_laser_height = mirror_height,
            baseline = baseline
        ),
        initial_velocity = initial_velocity,
        include_FSL_contribution = True,
        include_Doppler_effect = include_Doppler_effect,
        include_internal_state_changes = pulse_type == "Raman"
    )
    response = total_phase(gw = GravWave(frequency = f, strain = h), **settings) - total_phase(**settings)

    weights = [1, -2, 1]
    height_estimate = Decimal(0)
    baseline_estimate = Decimal(0)
    for i in range(3):
        t = i * T
        z = initial_velocity * t - DEFAULT_G * t ** 2 / 2 + recoil_velocity * t / 2
        strain = Decimal(h) * Decimal(np.sin(2 * np.pi * f * float(t) + np.pi / 2))
        height_estimate += weights[i] * (z - mirror_height) * strain
        baseline_estimate += weights[i] * baseline * strain

    estimate = k_Rb * height_estimate / 2 + (k_vector[0] - k_vector[1]) * baseline_estimate / 2

    assert relative_deviation(value = response, reference = estimate) < 10 ** -8


''' The GGN phases are drawn from the seed of the GGN_Noise_Model, so the same seed has to give the same noise realization. '''
@pytest.mark.slow
@pytest.mark.parametrize("model, noise_type", [("seismic", "NLNM"), ("atmospheric", "low")])
def test_ggn_noise_realization_is_fixed_by_seed(model, noise_type):
    frequencies = np.linspace(0.1, 1, 10)
    settings = dict(interferometer = mzi(T = Decimal("0.1")), initial_velocity = 1)
    reference = total_phase(**settings)

    noise_1 = total_phase(GGN_noise = GGN_Noise_Model(type = noise_type, frequencies = frequencies, rng = 5, model = model), **settings) - reference
    noise_2 = total_phase(GGN_noise = GGN_Noise_Model(type = noise_type, frequencies = frequencies, rng = 5, model = model), **settings) - reference
    noise_3 = total_phase(GGN_noise = GGN_Noise_Model(type = noise_type, frequencies = frequencies, rng = 6, model = model), **settings) - reference

    assert noise_1 != 0
    assert noise_1 == noise_2
    assert noise_1 != noise_3


# ~~~~~~~~~~~~~~~~~~~~~~~~~
# ~~~ Laser phase noise ~~~
# ~~~~~~~~~~~~~~~~~~~~~~~~~

def laser_noise_mzi(T: Decimal | float | int = 1, n: int = 1) -> Interferometer:

    """ The clock MZI (light up) with the laser phase noise switched on. It only contributes if random phases are passed.
    Note (previous version): The MZI had single photon pulses without a change of the internal state. """
    interferometer = mach_zehnder(
        T = T,
        k_vector = k_clock,
        n = n,
        interaction_type = "Single_Photon",
        clock = True
    )
    interferometer.noise = ["Laser Phase"]
    return interferometer


def random_laser_phases(seed: int) -> list[float]:
    return np.random.default_rng(seed).uniform(0, 2 * np.pi, len(lpn.frequencies_and_noise)).tolist()


''' The laser phase travels with the light, so the atom picks up the laser phase noise of the emission times -- not of the (photon travel time later) interaction times.
In the clock MZI with n = 3, each pulse is split into 3 single photon pulses, emitted at j d after the pulse (j = 0, 1, 2, d = duration + baseline / c) with alternating light
directions (see split_lmt_pulses). Absorption imprints + phi and stimulated emission - phi, so the photons of an arm alternate in sign, and the MZI combines them to
the sum of (-1)^j (phi(j d) - 2 phi(T + j d) + phi(2T + j d)). It differs from phi(0) - 2 phi(T) + phi(2T) by about the noise slope times d (1e-7 rad).
Note (previous version): The MZI had single photon pulses without a change of the internal state, imprinted in a single instant, and the test expected n (phi(0) - 2 phi(T) + phi(2T)). '''
def test_laser_phase_noise_is_imprinted_at_the_emission_times():
    n = 3
    T = Decimal(1)
    d = Decimal(10) ** -6 + Decimal(12) / c
    laser_phases = random_laser_phases(seed = 1)
    settings: dict[str, Any] = dict(interferometer = laser_noise_mzi(T = T, n = n), include_FSL_contribution = True, include_Doppler_effect = True, include_internal_state_changes = True)

    noise = total_phase(random_phases_laser_noise = laser_phases, **settings) - total_phase(**settings)

    expected = Decimal(0)
    for j in range(n):
        first_pulse = phase_noise(phase_noise_model_phases = laser_phases, time = j * d)
        mirror_pulse = phase_noise(phase_noise_model_phases = laser_phases, time = T + j * d)
        closing_pulse = phase_noise(phase_noise_model_phases = laser_phases, time = 2 * T + j * d)
        expected += (-1) ** j * (first_pulse - 2 * mirror_pulse + closing_pulse)

    nominal_times = phase_noise(phase_noise_model_phases = laser_phases, time = 0) - 2 * phase_noise(phase_noise_model_phases = laser_phases, time = T) + phase_noise(phase_noise_model_phases = laser_phases, time = 2 * T)

    assert expected != 0
    assert abs(noise - expected) < Decimal("1e-20")
    assert abs(noise - nominal_times) > Decimal("1e-9")


''' In the clock MZI, the laser phase is imprinted with + for the absorption and - for the stimulated emission, independent of the light direction: phi(0) - 2 phi(T) + phi(2T) in both cases.
(The gravity signal - s k g T^2 instead flips its sign with the light direction s.) '''
@pytest.mark.parametrize("direction", ["Up", "Down"])
def test_laser_phase_noise_sign_follows_absorption_and_emission(direction: str) -> None:
    T = Decimal(1)
    laser_phases = random_laser_phases(seed = 2)
    interferometer = clock_mzi(T = T, direction = direction)
    interferometer.noise = ["Laser Phase"]
    settings: dict[str, Any] = dict(interferometer = interferometer, include_FSL_contribution = True, include_Doppler_effect = True, include_internal_state_changes = True)

    noise = total_phase(random_phases_laser_noise = laser_phases, **settings) - total_phase(**settings)
    expected = phase_noise(phase_noise_model_phases = laser_phases, time = 0) - 2 * phase_noise(phase_noise_model_phases = laser_phases, time = T) + phase_noise(phase_noise_model_phases = laser_phases, time = 2 * T)

    assert expected != 0
    assert abs(noise - expected) < Decimal("1e-20")


''' Mirror jitter: A displacement x(t) of the retro-reflection mirror changes the path of the retro-reflected beam by 2 x(t), the direct beam is not affected.
The two-photon pulses pick up 2 k_1 x(t) (k_eff x(t) for k_1 = k_2 = k_eff / 2) and the MZI combines them to 2 k_1 (x(0) - 2 x(T) + x(2T)).
Unequal beams show that only the k-vector of the retro-reflected beam (k_1) enters. Single photon pulses do not use the mirror. '''
@pytest.mark.parametrize("k_1, k_2", [(k_Rb / 2, k_Rb / 2), (k_Rb / 4, 3 * k_Rb / 4)])
def test_mirror_jitter_is_imprinted_at_the_pulses(k_1: Decimal, k_2: Decimal) -> None:
    T = Decimal(1)
    random_phases = np.random.default_rng(3).uniform(0, 2 * np.pi, len(gm.frequencies_and_amplitudes)).tolist()
    interferometer = mzi(T, 1, "Two_Photon", k_vector = [k_1, k_2])
    interferometer.noise = ["Mirror Jitter"]
    settings: dict[str, Any] = dict(interferometer = interferometer)

    noise = total_phase(random_phases_mirror_jitter = random_phases, **settings) - total_phase(**settings)
    position = [Decimal(gm.create_displacement_noise_at_time(random_phases = random_phases, time = time)) for time in (0, T, 2 * T)]
    expected = 2 * k_1 * (position[0] - 2 * position[1] + position[2])

    assert expected != 0
    assert abs(noise - expected) < Decimal("1e-20")

    single_photon = mzi(T, 1, "Single_Photon")
    single_photon.noise = ["Mirror Jitter"]
    assert total_phase(interferometer = single_photon, random_phases_mirror_jitter = random_phases) == total_phase(interferometer = single_photon)


def mirror_jitter_mzi(
        T: Decimal | float | int = 1,
        n: int = 1
    ) -> Interferometer:

    """ Two-photon MZI (k_1 = k_2 = k_eff / 2) with the mirror jitter switched on. """
    interferometer = mzi(
        T = T,
        n = n,
        interaction_type = "Two_Photon",
        k_vector = [k_Rb / 2, k_Rb / 2]
    )
    interferometer.noise = ["Mirror Jitter"]

    return interferometer


def random_mirror_phases(seed: int) -> list[float]:
    return np.random.default_rng(seed).uniform(0, 2 * np.pi, len(gm.frequencies_and_amplitudes)).tolist()


''' With the finite speed of light, laser 1 (emitted by the upper laser at 0, T and 2 T) is reflected one baseline / c later. The mirror displacement enters at these reflection times,
not at the (later) interaction times. Without the Doppler effect, the k-vector of the reflected beam is k_1 for all pulses.
With LMT (n = 3), each pulse is split into n Bragg pulses, emitted at t + j delta (j = 0, ..., n - 1, delta = 1 us, see split_lmt_pulses), and each one picks up the mirror at its own reflection time.
Note (previous version): The n photon momenta were imprinted in a single instant, i.e. the mirror entered n times at the reflection times of 0, T and 2 T. '''
def test_mirror_jitter_is_taken_at_the_reflection_times():
    n = 3
    T = Decimal(1)
    baseline = Decimal(12)
    delta = Decimal(10) ** -6
    random_phases = random_mirror_phases(seed = 3)
    interferometer = mirror_jitter_mzi(
        T = T,
        n = n
    )

    noisy_phase = total_phase(
        interferometer = interferometer,
        random_phases_mirror_jitter = random_phases,
        include_FSL_contribution = True,
        include_Doppler_effect = False
    )
    noise_free_phase = total_phase(
        interferometer = interferometer,
        include_FSL_contribution = True,
        include_Doppler_effect = False
    )
    noise = noisy_phase - noise_free_phase

    """ Mirror displacement at the reflection times of laser 1, for each of the n split pulses of the pulses at 0, T and 2 T. """
    pulse_times = [Decimal(0), T, 2 * T]
    weights = [1, -2, 1]
    expected = Decimal(0)
    for j in range(n):
        for index in range(len(pulse_times)):
            position = Decimal(
                gm.create_displacement_noise_at_time(
                    random_phases = random_phases,
                    time = pulse_times[index] + j * delta + baseline / c
                )
            )
            expected += 2 * k_Rb / 2 * weights[index] * position

    assert expected != 0
    assert abs(noise - expected) < 10 ** -20


''' Both ensembles of a two-photon gradiometer see the mirror at the same reflection times, and the reflected beam of a pulse has the same untuned wave number k_1 for both
(see test_mirror_jitter_does_not_see_the_doppler_tuning). The mirror jitter therefore cancels exactly, with and without the Doppler effect. With the interaction times,
it would not: they differ by Delta z / c between both ensembles.
Note (previous version): With the Doppler effect, the reflected beam was tuned to the velocity of each arm at its interaction, which differs by g Delta z / c between the ensembles, i.e. the
k-vectors differed by g Delta z / c^2 = 5e-16 (relative) and the mirror jitter cancelled only up to this fraction. '''
def test_mirror_jitter_cancels_in_two_photon_gradiometer():
    interferometer = mirror_jitter_mzi(
        T = 1,
        n = 3
    )
    random_phases = random_mirror_phases(seed = 3)

    def gradiometer_noise(include_Doppler_effect: bool) -> Decimal:

        """ Gradiometer phase with minus without the mirror jitter. """
        noisy_phase = numerical_same_interferometer_height_difference(
            interferometer = interferometer,
            height_delta = Decimal(5),
            init_height = Decimal(0),
            init_velocity = Decimal(10),
            gravity_model = "homogeneous",
            include_Doppler_effect = include_Doppler_effect,
            random_phases_mirror_jitter = random_phases
        )
        noise_free_phase = numerical_same_interferometer_height_difference(
            interferometer = interferometer,
            height_delta = Decimal(5),
            init_height = Decimal(0),
            init_velocity = Decimal(10),
            gravity_model = "homogeneous",
            include_Doppler_effect = include_Doppler_effect
        )

        return noisy_phase - noise_free_phase

    noisy_phase = num_phase_with_origin(
        interferometer = interferometer,
        init_height = Decimal(0),
        init_velocity = Decimal(10),
        gravity_model = "homogeneous",
        random_phases_mirror_jitter = random_phases
    )
    noise_free_phase = num_phase_with_origin(
        interferometer = interferometer,
        init_height = Decimal(0),
        init_velocity = Decimal(10),
        gravity_model = "homogeneous"
    )
    single_interferometer_noise = noisy_phase - noise_free_phase

    assert abs(single_interferometer_noise) > 10 ** -3
    assert abs(gradiometer_noise(include_Doppler_effect = False)) < 10 ** -20
    assert abs(gradiometer_noise(include_Doppler_effect = True)) < 10 ** -20


''' The laser phase of two-photon pulses does not see the Doppler tuning (see "One laser frequency per pulse" in numerical_phases): Laser 1 runs on its untuned frequency, so the mirror jitter
enters with the untuned wave number k_1 of the reflected beam, i.e. the MZI picks up 2 k_1 w_i x(t_i + baseline / c) with the weights w = (1, -2, 1) at the reflection times,
with and without the Doppler effect. The relaunches change the velocities of the arms, but not the weights. The relaunch lists end before the last pulse: A relaunch at the last pulse has no effect.
Note (previous version): The weights were 2 k_1 (1 + v_i / c) w_i with the reference velocity v_i = v_0 - g t_i of pulse i at the nominal pulse time t_i, plus the relaunches of the
earlier pulses (mean of both arms), i.e. larger by up to 3.3e-8 (relative). The test was test_laser_frequency_is_tuned_to_the_reference_velocity_of_the_pulse. Only single photon pulses
use the reference velocity now (photon_wave_number). '''
@pytest.mark.parametrize("include_Doppler_effect", [True, False])
def test_mirror_jitter_does_not_see_the_doppler_tuning(include_Doppler_effect):
    T = Decimal(1)
    initial_velocity = Decimal(10)
    k_1 = k_Rb / 2
    baseline = Decimal(12)
    random_phases = random_mirror_phases(seed = 3)
    interferometer = mzi(
        T = T,
        interaction_type = "Two_Photon",
        k_vector = [k_1, k_1],
        baseline = baseline
    )
    interferometer.noise = ["Mirror Jitter"]
    interferometer.upper_relaunches = [Decimal("0.1"), Decimal("0.3")]
    interferometer.lower_relaunches = [Decimal("0.1"), Decimal("0.1")]

    noisy_phase = total_phase(
        interferometer = interferometer,
        initial_velocity = initial_velocity,
        random_phases_mirror_jitter = random_phases,
        include_FSL_contribution = True,
        include_Doppler_effect = include_Doppler_effect
    )
    noise_free_phase = total_phase(
        interferometer = interferometer,
        initial_velocity = initial_velocity,
        include_FSL_contribution = True,
        include_Doppler_effect = include_Doppler_effect
    )
    noise = noisy_phase - noise_free_phase

    weights = [1, -2, 1]

    expected = Decimal(0)
    for index in range(len(weights)):
        position = Decimal(
            gm.create_displacement_noise_at_time(
                random_phases = random_phases,
                time = index * T + baseline / c
            )
        )
        expected += 2 * k_1 * weights[index] * position

    assert expected != 0
    assert abs(noise - expected) < 10 ** -20


''' One random phase per line of the noise model: A shorter list would drop lines (laser phase noise) or fail with an IndexError (mirror jitter), a longer one would be cut.
Both lasers of two-photon pulses use the lines of the laser phase noise model. '''
@pytest.mark.parametrize("noise_source, argument", [
    ("Laser Phase", "random_phases_laser_noise"),
    ("Laser Phase", "random_phases_laser_noise_2"),
    ("Mirror Jitter", "random_phases_mirror_jitter"),
])
@pytest.mark.parametrize("difference", [-1, 1])
def test_random_phases_need_one_phase_per_line(noise_source, argument, difference):
    interferometer = mzi(
        T = 1,
        n = 1,
        interaction_type = "Two_Photon",
        k_vector = [k_Rb / 2, k_Rb / 2]
    )
    interferometer.noise = [noise_source]

    # Two-photon pulses with laser phase noise need the random phases of both lasers.
    if noise_source == "Laser Phase":
        number_of_lines = len(lpn.frequencies_and_noise)
        one_phase_per_line = dict(
            random_phases_laser_noise = [0.0] * number_of_lines,
            random_phases_laser_noise_2 = [0.0] * number_of_lines
        )

    else:
        number_of_lines = len(gm.frequencies_and_amplitudes)
        one_phase_per_line = dict(
            random_phases_mirror_jitter = [0.0] * number_of_lines
        )

    # The same phases, but the tested argument has one phase too few or too many.
    wrong_number_of_phases = dict(one_phase_per_line)
    wrong_number_of_phases[argument] = [0.0] * (number_of_lines + difference)

    with pytest.raises(ValueError, match = argument + " needs one random phase per line of the noise model, i.e. " + str(number_of_lines)):
        total_phase(interferometer = interferometer, **wrong_number_of_phases)

    # One phase per line is accepted.
    total_phase(interferometer = interferometer, **one_phase_per_line)


''' The number of lines is read at every call: set_white_phase_noise replaces the noise model, and the random phases have to follow it. '''
def test_random_phases_follow_the_number_of_lines_of_the_noise_model() -> None:
    interferometer = laser_noise_mzi()
    try:
        lpn.set_white_phase_noise(number_of_lines = 10)
        total_phase(interferometer = interferometer, random_phases_laser_noise = [0.0] * 10)
        with pytest.raises(ValueError, match = "i.e. 10"):
            total_phase(interferometer = interferometer, random_phases_laser_noise = [0.0] * lpn.DEFAULT_NUMBER_OF_LINES)
    finally:
        lpn.set_white_phase_noise()


''' Random phases of a noise source that is not in the noise list of the interferometer have no effect. A warning points this out. '''
def test_random_phases_without_noise_source_are_ignored_with_a_warning() -> None:
    random_phases = random_laser_phases(seed = 1)

    with pytest.warns(UserWarning, match = "random_phases_laser_noise is ignored"):
        phase = total_phase(interferometer = mzi(), random_phases_laser_noise = random_phases)

    assert phase == total_phase(interferometer = mzi())


''' Both ensembles of a single-photon gradiometer are driven by the same pulses of the same laser, so the laser phase noise cancels in the differential phase.
With LMT, both ensembles share the emission times of the split pulses, also with an even n (the mirror pulse takes one split pulse more, see split_lmt_pulses).
Note (previous version): The test used n = 1000 photon momenta in a single instant, without a change of the internal state. '''
@pytest.mark.parametrize("n", [1, 3, 4])
def test_laser_phase_noise_cancels_in_single_photon_gradiometer(n: int) -> None:
    settings: dict[str, Any] = dict(
        interferometer = laser_noise_mzi(T = 1, n = n),
        height_delta = Decimal(5),
        init_height = Decimal(0),
        init_velocity = Decimal(10),
        gravity_model = "constant gradient",
        include_internal_state_changes = True,
    )

    noisy_phase = numerical_same_interferometer_height_difference(random_phases_laser_noise = random_laser_phases(seed = 1), **settings)
    noise_free_phase = numerical_same_interferometer_height_difference(**settings)

    assert abs(noisy_phase - noise_free_phase) < Decimal("1e-20")


def two_photon_laser_noise_mzi(
        T: Decimal | float | int = 1,
        n: int = 1
    ) -> Interferometer:

    """ Two-photon MZI (k_1 = k_2 = k_eff / 2) with the laser phase noise switched on. """
    interferometer = mzi(
        T = T,
        n = n,
        interaction_type = "Two_Photon",
        k_vector = [k_Rb / 2, k_Rb / 2]
    )
    interferometer.noise = ["Laser Phase"]

    return interferometer


def laser_2_noise_of_two_photon_mzi(
        laser_phases_2: list[float],
        n: int,
        T: Decimal,
        initial_height: Decimal,
        initial_velocity: Decimal,
        lower_laser_height: Decimal = Decimal(-1),
        baseline: Decimal = Decimal(12)
    ) -> Decimal:

    """ Laser phase noise of laser 2 (direct beam) in the two-photon MZI of two_photon_laser_noise_mzi in a homogeneous field with the finite speed of light.
    Laser 1 is emitted at 0, T and 2 T, travels down to the mirror and up to the atom. Laser 2 is emitted 2 (z - z_mirror) / c later, with the height z of the atom at the interaction.
    With LMT (n > 1), each pulse is split into n Bragg pulses, emitted at t + j delta (j = 0, ..., n - 1, delta = 1 us, see split_lmt_pulses).
    The upper arm gets + 1 at j delta and - 1 at T + j delta, the lower arm + 1 at T + j delta and - 1 at 2 T + j delta. Each photon pair imprints p (phi_1 - phi_2), i.e. laser 2 enters with - p phi_2.
    Each kick takes place at its interaction time, the emission time plus the travel time of laser 1, which depends on the height at the interaction (and on the earlier kicks).
    phase_noise takes the time as a float, which resolves ~1e-22 s near the split pulses at a few us. There, the emission times of laser 2 have to be exact:
    With the kicks at the pulse times, this helper deviates from numerical_phases by 2e-20 rad in test_two_photon_laser_phase_noise_emission_times_with_fsl, at the interaction times by 1e-37 rad.
    Note (previous version): All n photon momenta of a pulse were imprinted in a single instant, and the kicks were taken at the pulse times instead of the interaction times.
    This changed the emission times of laser 2 by ~3e-18 s, below the float resolution of the time near 1 s (2e-16 s). """
    single_recoil_velocity = Decimal(scp.hbar / (87 * scp.proton_mass)) * k_Rb
    upper_laser_height = lower_laser_height + baseline
    delta = Decimal(10) ** -6

    """ Kicks of both arms: (emission time, photon momenta), in the order of the emission times. """
    upper_kicks = list[tuple[Decimal, int]]()
    lower_kicks = list[tuple[Decimal, int]]()
    for j in range(n):
        upper_kicks.append((j * delta, 1))
        lower_kicks.append((T + j * delta, 1))

    for j in range(n):
        upper_kicks.append((T + j * delta, -1))
        lower_kicks.append((2 * T + j * delta, -1))

    def height(
            kicks_done: list[tuple[Decimal, int]],
            time: Decimal
        ) -> Decimal:

        """ Height of the arm at time, with the kicks (interaction time, photon momenta) before this time. """
        arm_height = initial_height + initial_velocity * time - DEFAULT_G * time ** 2 / 2
        for index in range(len(kicks_done)):
            interaction_time = kicks_done[index][0]
            momenta = kicks_done[index][1]
            if interaction_time < time:
                arm_height += momenta * single_recoil_velocity * (time - interaction_time)

        return arm_height

    def emission_times_laser_2(kicks: list[tuple[Decimal, int]]) -> list[Decimal]:

        """ Emission time of laser 2 for each kick of one arm, t_2 = t_1 + 2 (z - z_mirror) / c with the height z of the arm at the interaction. """
        kicks_done = list[tuple[Decimal, int]]()
        emission_times = list[Decimal]()
        for index in range(len(kicks)):
            emission_time = kicks[index][0]
            momenta = kicks[index][1]
            travel_time = Decimal(0)
            interaction_height = height(
                kicks_done = kicks_done,
                time = emission_time
            )
            for _ in range(5):
                interaction_height = height(
                    kicks_done = kicks_done,
                    time = emission_time + travel_time
                )
                travel_time = (upper_laser_height - 2 * lower_laser_height + interaction_height) / c

            kicks_done.append((emission_time + travel_time, momenta))
            emission_times.append(emission_time + 2 * (interaction_height - lower_laser_height) / c)

        return emission_times

    def phi_2(time: Decimal) -> Decimal:
        return phase_noise(
            phase_noise_model_phases = laser_phases_2,
            time = time
        )

    """ The phase is upper minus lower arm: laser 2 enters the upper arm with - p phi_2 and the lower arm with + p phi_2. """
    noise = Decimal(0)
    upper_emission_times = emission_times_laser_2(kicks = upper_kicks)
    for index in range(len(upper_kicks)):
        noise -= upper_kicks[index][1] * phi_2(time = upper_emission_times[index])

    lower_emission_times = emission_times_laser_2(kicks = lower_kicks)
    for index in range(len(lower_kicks)):
        noise += lower_kicks[index][1] * phi_2(time = lower_emission_times[index])

    return noise


''' Two-photon pulses: absorption from laser 1 (retro-reflected beam) and stimulated emission into laser 2 (direct beam), both lasers with independent noise of the same PSD.
Without the finite speed of light, both are taken at the pulse times: n ((phi_1 - phi_2)(0) - 2 (phi_1 - phi_2)(T) + (phi_1 - phi_2)(2T)). '''
def test_two_photon_laser_phase_noise_of_both_lasers_without_fsl():
    n = 3
    T = Decimal(1)
    laser_phases_1 = random_laser_phases(seed = 1)
    laser_phases_2 = random_laser_phases(seed = 2)
    interferometer = two_photon_laser_noise_mzi(
        T = T,
        n = n
    )

    noisy_phase = total_phase(
        interferometer = interferometer,
        random_phases_laser_noise = laser_phases_1,
        random_phases_laser_noise_2 = laser_phases_2
    )
    noise_free_phase = total_phase(interferometer = interferometer)
    noise = noisy_phase - noise_free_phase

    def difference(time: Decimal) -> Decimal:

        """ phi_1(t) - phi_2(t) """
        noise_laser_1 = phase_noise(
            phase_noise_model_phases = laser_phases_1,
            time = time
        )
        noise_laser_2 = phase_noise(
            phase_noise_model_phases = laser_phases_2,
            time = time
        )
        return noise_laser_1 - noise_laser_2

    expected = n * (difference(time = Decimal(0)) - 2 * difference(time = T) + difference(time = 2 * T))

    assert expected != 0
    assert abs(noise - expected) < 10 ** -20


''' With the finite speed of light, laser 1 is still taken at the emission times 0, T and 2T, laser 2 is emitted 2 (z_atom - z_mirror) / c later (see laser_2_noise_of_two_photon_mzi).
Changing only one of both noise realizations separates both contributions. With LMT (n = 3), each pulse is split into n Bragg pulses, emitted at t + j delta (j = 0, ..., n - 1, delta = 1 us). '''
def test_two_photon_laser_phase_noise_emission_times_with_fsl():
    n = 3
    T = Decimal(1)
    delta = Decimal(10) ** -6
    phases_1 = random_laser_phases(seed = 1)
    other_phases_1 = random_laser_phases(seed = 2)
    phases_2 = random_laser_phases(seed = 3)
    other_phases_2 = random_laser_phases(seed = 4)
    interferometer = two_photon_laser_noise_mzi(
        T = T,
        n = n
    )

    def noisy_phase(
            laser_phases_1: list[float],
            laser_phases_2: list[float]
        ) -> Decimal:

        return total_phase(
            interferometer = interferometer,
            random_phases_laser_noise = laser_phases_1,
            random_phases_laser_noise_2 = laser_phases_2,
            include_FSL_contribution = True,
            include_Doppler_effect = True
        )

    def phi(
            laser_phases: list[float],
            time: Decimal
        ) -> Decimal:

        return phase_noise(
            phase_noise_model_phases = laser_phases,
            time = time
        )

    """ Only the realization of laser 1 changes: The noise of laser 2 cancels, laser 1 enters at the emission times t + j delta (t = 0, T, 2 T) with the weights 1, - 2 and 1. """
    laser_1_part = noisy_phase(laser_phases_1 = phases_1, laser_phases_2 = phases_2) - noisy_phase(laser_phases_1 = other_phases_1, laser_phases_2 = phases_2)

    weights = [1, -2, 1]
    expected_laser_1_part = Decimal(0)
    for j in range(n):
        for index in range(len(weights)):
            time = index * T + j * delta
            expected_laser_1_part += weights[index] * (phi(laser_phases = phases_1, time = time) - phi(laser_phases = other_phases_1, time = time))

    """ Only the realization of laser 2 changes: The noise of laser 1 cancels. """
    laser_2_part = noisy_phase(laser_phases_1 = phases_1, laser_phases_2 = phases_2) - noisy_phase(laser_phases_1 = phases_1, laser_phases_2 = other_phases_2)

    laser_2_noise = laser_2_noise_of_two_photon_mzi(
        laser_phases_2 = phases_2,
        n = n,
        T = T,
        initial_height = Decimal(0),
        initial_velocity = Decimal(10)
    )
    other_laser_2_noise = laser_2_noise_of_two_photon_mzi(
        laser_phases_2 = other_phases_2,
        n = n,
        T = T,
        initial_height = Decimal(0),
        initial_velocity = Decimal(10)
    )
    expected_laser_2_part = laser_2_noise - other_laser_2_noise

    assert expected_laser_1_part != 0
    assert expected_laser_2_part != 0
    assert abs(laser_1_part - expected_laser_1_part) < 10 ** -20
    assert abs(laser_2_part - expected_laser_2_part) < 10 ** -20


''' Both ensembles of a two-photon gradiometer see laser 1 at the same emission times, its noise cancels. Laser 2 is emitted 2 (z_atom - z_mirror) / c after laser 1, i.e. at different times for
both ensembles (2 Delta z / c = 33 ns for Delta z = 5 m), and its noise does not cancel. With the default white noise up to 100 Hz, it is about 5e-11 rad here. '''
def test_laser_phase_noise_does_not_cancel_in_two_photon_gradiometer():
    n = 3
    T = Decimal(1)
    height_delta = Decimal(5)
    initial_velocity = Decimal(10)
    phases_1 = random_laser_phases(seed = 1)
    other_phases_1 = random_laser_phases(seed = 2)
    phases_2 = random_laser_phases(seed = 3)
    interferometer = two_photon_laser_noise_mzi(
        T = T,
        n = n
    )

    def gradiometer_phase(
            laser_phases_1: list[float] | None,
            laser_phases_2: list[float] | None
        ) -> Decimal:

        return numerical_same_interferometer_height_difference(
            interferometer = interferometer,
            height_delta = height_delta,
            init_height = Decimal(0),
            init_velocity = initial_velocity,
            gravity_model = "homogeneous",
            random_phases_laser_noise = laser_phases_1,
            random_phases_laser_noise_2 = laser_phases_2
        )

    noise_free_phase = gradiometer_phase(
        laser_phases_1 = None,
        laser_phases_2 = None
    )
    noise = gradiometer_phase(laser_phases_1 = phases_1, laser_phases_2 = phases_2) - noise_free_phase
    other_noise = gradiometer_phase(laser_phases_1 = other_phases_1, laser_phases_2 = phases_2) - noise_free_phase
    laser_1_part = noise - other_noise

    """ The gradiometer phase is the lower minus the upper ensemble. The noise of laser 1 is the same in both ensembles and cancels, only laser 2 remains. """
    lower_ensemble_noise = laser_2_noise_of_two_photon_mzi(
        laser_phases_2 = phases_2,
        n = n,
        T = T,
        initial_height = Decimal(0),
        initial_velocity = initial_velocity
    )
    upper_ensemble_noise = laser_2_noise_of_two_photon_mzi(
        laser_phases_2 = phases_2,
        n = n,
        T = T,
        initial_height = height_delta,
        initial_velocity = initial_velocity
    )
    expected = lower_ensemble_noise - upper_ensemble_noise

    assert abs(laser_1_part) < 10 ** -20
    assert abs(expected) > 10 ** -11
    assert abs(noise - expected) < 10 ** -20


''' Two-photon pulses with laser phase noise need the random phases of both lasers: The phases of laser 1 alone raise a ValueError. '''
def test_two_photon_laser_phase_noise_needs_both_lasers():
    with pytest.raises(ValueError, match = "random_phases_laser_noise_2"):
        total_phase(
            interferometer = two_photon_laser_noise_mzi(),
            random_phases_laser_noise = random_laser_phases(seed = 1)
        )


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# ~~~ Laser carrier phase: open interferometers (T_1 != T_2) ~~~
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

def open_mzi(
        T_1: Decimal,
        T_2: Decimal,
        pulse_type: str,
        k_vector: Decimal | list[Decimal],
        kick: int = 1,
        n: int = 1
    ) -> Interferometer:

    """ MZI with the pulse separations T_1 and T_2 and n photon momenta per beam splitter, open for T_1 != T_2. kick = 1 kicks the first arm up, kick = -1 down.
    Single photon pulses travel along the kick (light "Up" for kick = 1, "Down" for kick = -1), s.t. the first pulse is an absorption. Raman pulses and single photon pulses
    (odd n) bring the kicked arm into the excited state, Bragg pulses keep the ground state. """
    if pulse_type == "Single_Photon":
        if kick == 1:
            direction: str | None = "Up"

        else:
            direction = "Down"

    else:
        direction = None

    if pulse_type == "Bragg":
        upper_internal_state = ["g"] * 4
        lower_internal_state = ["g"] * 4

    else:
        upper_internal_state = ["g", "e", "g", "g"]
        lower_internal_state = ["g", "g", "e", "g"]

    return Interferometer(
        name = "Open MZI",
        time_intervals = [T_1, T_2],
        upper_momentum = [0, kick * n, 0, 0],
        lower_momentum = [0, 0, kick * n, 0],
        upper_internal_state = upper_internal_state,
        lower_internal_state = lower_internal_state,
        pulses = light_pulses(
            number = 3,
            type = pulse_type,
            k_vector = k_vector,
            direction = direction
        ),
        lower_laser_height = -1,
        baseline = 12
    )


def phase_change_by_opening(
        pulse_type: str,
        k_vector: Decimal | list[Decimal],
        open_time: Decimal,
        include_FSL: bool,
        include_internal_state_changes: bool,
        kick: int = 1,
        n: int = 1
    ) -> Decimal:

    """ Change of the total phase when the second pulse separation grows from T = 1 s to T + open_time (launch with 10 m/s from z = 0, the Doppler effect together with the FSL). """
    closed_phase = total_phase(
        interferometer = open_mzi(
            T_1 = Decimal(1),
            T_2 = Decimal(1),
            pulse_type = pulse_type,
            k_vector = k_vector,
            kick = kick,
            n = n
        ),
        include_FSL_contribution = include_FSL,
        include_Doppler_effect = include_FSL,
        include_internal_state_changes = include_internal_state_changes
    )
    open_phase = total_phase(
        interferometer = open_mzi(
            T_1 = Decimal(1),
            T_2 = Decimal(1) + open_time,
            pulse_type = pulse_type,
            k_vector = k_vector,
            kick = kick,
            n = n
        ),
        include_FSL_contribution = include_FSL,
        include_Doppler_effect = include_FSL,
        include_internal_state_changes = include_internal_state_changes
    )

    return open_phase - closed_phase


''' The laser runs continuously and its carrier accumulates the phase - w t from t = 0 (see laser_carrier_phase). In an open clock MZI (pulse separations T and T + dT),
the lower arm stays dT longer in the excited state and accumulates the internal phase - w_0 dT more. For a laser on resonance (k c = clock_frequency), the carrier phases of the
emissions cancel it, as for the continuous laser of the literature: Antoine and Borde, Phys. Lett. A 306, 277 (2003), doi:10.1016/S0375-9601(02)01625-0, Eq. (19);
Dubetsky, arXiv:1710.00020, doi:10.48550/arXiv.1710.00020, Eq. (A10a); Wolf et al., Class. Quantum Grav. 28, 145017 (2011), doi:10.1088/0264-9381/28/14/145017, Eq. (2.20),
which gives (w_0 - w_L) (T_2 - T_1). Opening the clock MZI therefore changes the phase as it changes a Bragg MZI
with the same k_eff, mass and kick direction (the kinematic term - k v dT, 1.4e-3 rad for 1 us). The remainder is the redshift and the time dilation of w_0 in the excited state,
of the relative size (v^2 / 2 + g z) / c^2 ~ 1e-15 of w_0 dT (measured: up to 1e-14 with the split pulses of n = 3).
Before, the laser phase was zero at every emission, and the clock MZI changed by w_0 dT more than the Bragg MZI (4.3e4 rad for 1 us). '''
@pytest.mark.parametrize("open_time", [Decimal(10) ** -6, Decimal(10) ** -3])
@pytest.mark.parametrize("include_FSL, n", [(False, 1), (True, 1), (True, 3)])
@pytest.mark.parametrize("kick", [1, -1])
def test_open_clock_mzi_has_no_internal_phase_with_a_laser_on_resonance(kick, include_FSL, n, open_time):
    clock_frequency = k_clock * c

    clock_change = phase_change_by_opening(
        pulse_type = "Single_Photon",
        k_vector = k_clock,
        open_time = open_time,
        include_FSL = include_FSL,
        include_internal_state_changes = True,
        kick = kick,
        n = n
    )
    bragg_change = phase_change_by_opening(
        pulse_type = "Bragg",
        k_vector = [k_clock / 2, k_clock / 2],
        open_time = open_time,
        include_FSL = include_FSL,
        include_internal_state_changes = False,
        kick = kick,
        n = n
    )

    assert abs(bragg_change) > 10 ** -4
    assert abs(clock_change - bragg_change) / (clock_frequency * open_time) < 10 ** -13


''' Raman pulses take the carrier w_1 - w_2 = (k_1 - k_2) c of both beams (see laser_carrier_phase). A resonant pair, k_1 - k_2 = clock_frequency / c with the same k_eff,
cancels the internal phase of an open Raman MZI, as the clock laser does above (remainder 1.3e-15 of w_0 dT: redshift and time dilation, and the mass defect of the Raman kicks).
The usual beams [k_eff / 2, k_eff / 2] have w_1 = w_2 and are off resonance by w_0: The open Raman MZI then keeps w_0 (T_2 - T_1), as Wolf et al., Class. Quantum Grav. 28,
145017 (2011), doi:10.1088/0264-9381/28/14/145017, Eq. (2.20) gives for w_L = 0. With the finite speed of light, opening the MZI also shifts the interaction heights
and hence the light travel times, which changes the time in the excited state by ~ v dT / c (relative to w_0 dT: v / c = 3.2e-8 measured, not in Wolf's formula). '''
@pytest.mark.parametrize("open_time", [Decimal(10) ** -6, Decimal(10) ** -3])
@pytest.mark.parametrize("include_FSL", [False, True])
def test_open_raman_mzi_has_no_internal_phase_only_with_a_resonant_pair(include_FSL, open_time):
    clock_frequency = Decimal(2 * scp.pi * 6.8 * 10 ** 9)
    resonant_beams = [k_Rb / 2 + clock_frequency / (2 * c), k_Rb / 2 - clock_frequency / (2 * c)]
    equal_beams = [k_Rb / 2, k_Rb / 2]

    resonant_change = phase_change_by_opening(
        pulse_type = "Raman",
        k_vector = resonant_beams,
        open_time = open_time,
        include_FSL = include_FSL,
        include_internal_state_changes = True
    )
    equal_beams_change = phase_change_by_opening(
        pulse_type = "Raman",
        k_vector = equal_beams,
        open_time = open_time,
        include_FSL = include_FSL,
        include_internal_state_changes = True
    )
    bragg_change = phase_change_by_opening(
        pulse_type = "Bragg",
        k_vector = equal_beams,
        open_time = open_time,
        include_FSL = include_FSL,
        include_internal_state_changes = False
    )

    assert abs(resonant_change - bragg_change) / (clock_frequency * open_time) < 10 ** -13
    assert abs((equal_beams_change - bragg_change) / (clock_frequency * open_time) - 1) < 10 ** -7


''' Without include_internal_state_changes, the propagation phase leaves out the internal energy of the excited state (rotating frame), and so does the laser phase:
The carrier phase is not imprinted, and opening a clock MZI changes the phase as before the carrier phase was introduced, i.e. as for the Bragg MZI. '''
def test_laser_carrier_phase_needs_internal_state_changes():
    clock_change = phase_change_by_opening(
        pulse_type = "Single_Photon",
        k_vector = k_clock,
        open_time = Decimal(10) ** -3,
        include_FSL = False,
        include_internal_state_changes = False
    )
    bragg_change = phase_change_by_opening(
        pulse_type = "Bragg",
        k_vector = [k_clock / 2, k_clock / 2],
        open_time = Decimal(10) ** -3,
        include_FSL = False,
        include_internal_state_changes = False
    )

    assert abs(clock_change - bragg_change) < 10 ** -6


''' The carrier phase refers to t = 0, but the phase of an MZI does not depend on this choice: Each arm absorbs once and emits once, s.t. the carrier phases of a time offset
cancel on each arm, also in an open MZI. Its phase therefore does not depend on absolute_time_offset (here 1000 s, i.e. w_0 t = 4e13 rad per emission). '''
@pytest.mark.parametrize("include_FSL", [False, True])
def test_open_clock_mzi_does_not_depend_on_the_time_offset(include_FSL):
    interferometer = open_mzi(
        T_1 = Decimal(1),
        T_2 = Decimal(1) + Decimal(10) ** -3,
        pulse_type = "Single_Photon",
        k_vector = k_clock
    )

    phase_without_offset = total_phase(
        interferometer = interferometer,
        include_FSL_contribution = include_FSL,
        include_Doppler_effect = include_FSL,
        include_internal_state_changes = True
    )
    phase_with_offset = total_phase(
        interferometer = interferometer,
        include_FSL_contribution = include_FSL,
        include_Doppler_effect = include_FSL,
        include_internal_state_changes = True,
        absolute_time_offset = Decimal(1000)
    )

    assert abs(phase_with_offset - phase_without_offset) < 10 ** -20


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# ~~~ Timing of both arms ~~~
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

def time_in_states(height_list: list) -> tuple[Decimal, Decimal]:

    """ Total time spent in the ground and excited state along one arm. Entries of the height list are [height, time window, internal state]. """
    ground_state_time = sum((entry[1] for entry in height_list if entry[2] == "g"), Decimal(0))
    excited_state_time = sum((entry[1] for entry in height_list if entry[2] == "e"), Decimal(0))
    assert all(entry[2] in ("g", "e") for entry in height_list)

    return ground_state_time, excited_state_time


''' Both arms of the interferometer have to end at the same time, otherwise the separation phase is evaluated at different times.
After the last pulse, the arm that ends earlier is propagated by the difference. In the MZI this is the lower arm, in the swapped MZI the upper arm. '''
@pytest.mark.parametrize("interferometer", [
    mzi(T = 1, n = 1, interaction_type = "Single_Photon", clock = True),
    mzi(T = 1, n = 1, interaction_type = "Two_Photon", clock = True, k_vector = [k_clock / 2, k_clock / 2]),
    swapped_mzi(T = 1, clock = True),
])
def test_both_arms_last_equally_long(interferometer):
    phases = numerical_phases(interferometer = interferometer, initial_height = 0, initial_velocity = 10, include_internal_state_changes = True)

    ground_upper, excited_upper = time_in_states(height_list = phases[3])
    ground_lower, excited_lower = time_in_states(height_list = phases[4])

    assert abs((ground_upper + excited_upper) - (ground_lower + excited_lower)) < Decimal("1e-30")


''' In the clock MZI, each arm spends one pulse separation T in the excited state (up to photon travel time differences ~ baseline / c). '''
def test_clock_mzi_spends_T_in_excited_state():
    phases = numerical_phases(interferometer = mzi(T = 1, n = 1, clock = True), initial_height = 0, initial_velocity = 10, include_internal_state_changes = True)

    _, excited_upper = time_in_states(height_list = phases[3])
    _, excited_lower = time_in_states(height_list = phases[4])

    assert abs(excited_upper - 1) < Decimal("1e-7")
    assert abs(excited_lower - 1) < Decimal("1e-7")


''' If an atom leaves the baseline between the lasers, the phase has no meaning: With the finite speed of light, the light cannot reach the atom at the next pulse.
Without it, the trajectories are checked. Both cases raise an error, also in the wrappers. '''
@pytest.mark.parametrize("include_FSL", [True, False])
@pytest.mark.parametrize("initial_velocity, side", [(5, "below"), (16, "above")])
def test_raises_if_atom_leaves_the_baseline(include_FSL: bool, initial_velocity: int, side: str) -> None:
    # Launched with 5 m/s, the atom falls to -9.6 m (below the lower mirror at -1 m) before the last pulse. Launched with 16 m/s, it rises to 13.1 m (above the upper laser at 11 m).
    interferometer = mzi(T = 1, n = 1, interaction_type = "Two_Photon", k_vector = [k_clock / 2, k_clock / 2])
    settings: dict[str, Any] = dict(include_FSL_contribution = include_FSL, include_Doppler_effect = include_FSL)

    with pytest.raises(ni.AtomOutsideBaselineError):
        numerical_phases(interferometer = interferometer, initial_height = 0, initial_velocity = initial_velocity, **settings)
    with pytest.raises(ni.AtomOutsideBaselineError):
        num_phase_with_origin(interferometer = interferometer, init_height = 0, init_velocity = initial_velocity, **settings)
    with pytest.raises(ni.AtomOutsideBaselineError):
        numerical_same_interferometer_height_difference(
            interferometer = interferometer,
            height_delta = Decimal("-0.5") if side == "below" else Decimal("0.5"),
            init_height = Decimal(0),
            init_velocity = Decimal(initial_velocity),
            **settings
        )


''' After the last pulse, the atoms are propagated until the detection. They have to stay inside the baseline during this time as well. '''
def test_raises_if_atom_leaves_the_baseline_before_the_detection() -> None:
    # Launched with 10 m/s, the atoms are at 0.4 m after the last pulse at 2 s, and fall below the lower laser at -1 m about 0.14 s later.
    settings: dict[str, Any] = dict(interferometer = mzi(clock = True), initial_height = 0, initial_velocity = 10, include_internal_state_changes = True)
    numerical_phases(detection_time = Decimal("0.05"), **settings)

    with pytest.raises(ni.AtomOutsideBaselineError, match = "leaves the baseline"):
        numerical_phases(detection_time = Decimal("0.2"), **settings)


''' The lasers are part of the Interferometer: the lower laser (or retro-reflection mirror) at lower_laser_height and the upper laser one baseline above it.
Light from below cannot reach an atom below the mirror, light from above cannot reach an atom above the upper laser. '''
def test_laser_geometry_of_the_interferometer_is_used() -> None:
    # Launched with 5 m/s, the atom falls to -9.6 m before the last pulse: below the default mirror at -1 m, above a mirror at -20 m.
    beams = [k_Rb / 2, k_Rb / 2]
    with pytest.raises(ni.AtomOutsideBaselineError):
        numerical_phases(interferometer = mach_zehnder(T = 1, k_vector = beams), initial_height = 0, initial_velocity = 5)
    assert numerical_phases(interferometer = mach_zehnder(T = 1, k_vector = beams, lower_laser_height = -20, baseline = 32), initial_height = 0, initial_velocity = 5)[0] is not None

    # Launched with 10 m/s, the atom is at 5.1 m at the second pulse: below the default upper laser at -1 m + 12 m = 11 m, above an upper laser at -1 m + 5 m = 4 m.
    def clock_mzi_with_light_from_above(baseline: int) -> Interferometer:
        return mach_zehnder(T = 1, k_vector = k_clock, interaction_type = "Single_Photon", clock = True, direction = "Down", baseline = baseline)

    settings: dict[str, Any] = dict(initial_height = 0, initial_velocity = 10, include_internal_state_changes = True)
    assert numerical_phases(interferometer = clock_mzi_with_light_from_above(baseline = 12), **settings)[0] is not None
    with pytest.raises(ni.AtomOutsideBaselineError):
        numerical_phases(interferometer = clock_mzi_with_light_from_above(baseline = 5), **settings)


''' The laser phase refers to the laser that emits the light (the retro-reflection mirror for two-photon pulses), not to the origin z = 0. Shifting the lasers and the atoms together
in a homogeneous field therefore leaves the kick phase unchanged, also with the Doppler tuning, where k changes from pulse to pulse. With k z measured from the origin, the kick phase
of the Raman MZI changed by - k delta_z g^2 T^2 / c^2 (1.2e-7 rad for 7 m). '''
@pytest.mark.parametrize("geometry", [
    lambda lower: mach_zehnder(T = 1, k_vector = [k_Rb / 2, k_Rb / 2], lower_laser_height = lower),
    lambda lower: mach_zehnder(T = 1, k_vector = k_clock, interaction_type = "Single_Photon", clock = True, direction = "Up", lower_laser_height = lower),
    lambda lower: mach_zehnder(T = 1, k_vector = k_clock, interaction_type = "Single_Photon", clock = True, direction = "Down", lower_laser_height = lower),
    lambda lower: create_MZI(time = Decimal("0.5"), diamonds = 2, N_LMT = 5, k_eff = k_clock, lower_laser_height = lower),
    lambda lower: create_MZI(time = Decimal("0.5"), diamonds = 2, N_LMT = 4, k_eff = k_clock, lower_laser_height = lower),
], ids = ["two-photon", "single photon up", "single photon down", "multi-diamond LMT", "multi-diamond LMT, even N"])
def test_kick_phase_does_not_depend_on_the_origin(geometry: Callable[[Decimal], Interferometer]) -> None:
    shift = Decimal(7)
    settings: dict[str, Any] = dict(initial_velocity = 10, include_FSL_contribution = True, include_Doppler_effect = True, include_internal_state_changes = True)

    kick = numerical_phases(interferometer = geometry(Decimal(-1)), initial_height = 0, **settings)[2]
    shifted_kick = numerical_phases(interferometer = geometry(Decimal(-1) + shift), initial_height = shift, **settings)[2]

    assert abs(shifted_kick - kick) < Decimal("1e-25")


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# ~~~ Wrapper functions ~~~
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

def test_num_phase_with_origin_returns_requested_contribution() -> None:
    settings: dict[str, Any] = dict(interferometer = mzi(clock = True), init_height = 0, init_velocity = 10, include_internal_state_changes = True)
    propagation, separation, kick, upper, lower = numerical_phases(interferometer = mzi(clock = True), initial_height = 0, initial_velocity = 10, include_internal_state_changes = True)

    assert num_phase_with_origin(phase_output = "Propagation", **settings) == propagation
    assert num_phase_with_origin(phase_output = "Separation", **settings) == separation
    assert num_phase_with_origin(phase_output = "Kick", **settings) == kick
    assert num_phase_with_origin(phase_output = "All", **settings) == propagation + separation + kick
    assert num_phase_with_origin(phase_output = "Upper", **settings) == upper
    assert num_phase_with_origin(phase_output = "Lower", **settings) == lower


def test_differential_measurement_of_identical_interferometers_vanishes():
    assert numerical_differential_interferometer(
        interferometer_1 = mzi(clock = True),
        interferometer_2 = mzi(clock = True),
        init_height = Decimal(0),
        init_velocity = Decimal(10),
        include_internal_state_changes = True
    ) == 0


''' Each interferometer carries its own k-vector (e.g. two atomic species): The phases - k g T^2 and - 2 k g T^2 differ by k g T^2. '''
def test_differential_measurement_with_different_k_vectors() -> None:
    differential_phase = numerical_differential_interferometer(
        interferometer_1 = mzi(),
        interferometer_2 = mzi(k_vector = 2 * k_clock),
        init_height = Decimal(0),
        init_velocity = Decimal(10),
        include_FSL_contribution = False,
        include_Doppler_effect = False
    )

    assert relative_deviation(value = differential_phase, reference = k_clock * DEFAULT_G) < 1e-12


''' Both interferometers of a differential measurement are driven by the same lasers. '''
def test_differential_measurement_needs_the_same_laser_geometry() -> None:
    other_baseline = mzi()
    other_baseline.baseline = 20
    other_mirror = mzi()
    other_mirror.lower_laser_height = -2
    settings: dict[str, Any] = dict(init_height = Decimal(0), init_velocity = Decimal(10))

    for other in (other_baseline, other_mirror):
        with pytest.raises(ValueError, match = "same lower_laser_height and baseline"):
            numerical_differential_interferometer(interferometer_1 = mzi(), interferometer_2 = other, **settings)


''' Gradiometer: Two MZIs separated by delta_z measure phase(z0) - phase(z0 + delta_z) = -k Gamma T^2 delta_z. '''
def test_gradiometer_measures_gravity_gradient():
    delta_z, T = Decimal(1), Decimal(1)
    differential_phase = numerical_same_interferometer_height_difference(
        interferometer = mzi(T = T),
        height_delta = delta_z,
        init_height = Decimal(0),
        init_velocity = Decimal(10),
        gravity_model = "constant gradient",
        include_FSL_contribution = False,
        include_Doppler_effect = False
    )

    assert relative_deviation(value = differential_phase, reference = - k_clock * DEFAULT_GRAVITY_GRADIENT * T ** 2 * delta_z) < 1e-2


def test_gradiometer_in_homogeneous_field_vanishes():
    differential_phase = numerical_same_interferometer_height_difference(
        interferometer = mzi(),
        height_delta = Decimal(1),
        init_height = Decimal(0),
        init_velocity = Decimal(10),
        include_FSL_contribution = False,
        include_Doppler_effect = False
    )

    assert abs(differential_phase) < Decimal("1e-20")


''' Single photon gradiometer (upper minus lower ensemble, separated by L, launched with v0 = Q g T) in a homogeneous field with the FSL. The imprinted phase is the laser phase at the emission,
and in a homogeneous field both ensembles fall in the same way (equivalence principle), so the gradiometer phase vanishes: With and without the Doppler chirp and for both light directions.
Measured below 1e-16 rad for the Sr clock transition (698 nm) and the 6.8 GHz transition, Q = 1 and 5, L = 10 m and 69.3 m. The FSL requires the internal states, so they are included.
The kick phase vanishes for each ensemble. The propagation and the separation phase do not vanish separately, they carry U = Q k L g^2 T^2 / c^2 with opposite signs
(s = 1 for light up, -1 for light down): The separation phase is - s U without and + s U with the Doppler chirp (measured to 1.6e-7), and the propagation phase is the opposite.
Note (previous version): Before the laser was tuned to one frequency per pulse and the phase of the light was imprinted in single photon pulses, the gradiometer phase was - W
with W = U v_rec / (g T), with the Doppler chirp - 5 s U + W, both in the kick phase. Only the gradiometer without the FSL was tested. '''
@pytest.mark.parametrize("include_Doppler", [False, True])
@pytest.mark.parametrize("direction", ["Up", "Down"])
@pytest.mark.parametrize("k, Q, L", [(k_Sr, 1, Decimal(10)), (k_clock, 1, Decimal(10)), (k_Sr, 5, Decimal("69.336"))])
def test_single_photon_gradiometer_in_homogeneous_field_vanishes_with_fsl(k, Q, L, direction, include_Doppler):
    T = Decimal("0.5")
    initial_velocity = DEFAULT_G * Q * T
    U = Q * k * L * DEFAULT_G ** 2 * T ** 2 / c ** 2
    if direction == "Up":
        s = 1

    else:
        s = -1

    # The upper laser lies 20 m above the apex v0^2 / 2g = Q^2 g T^2 / 2 of the upper ensemble.
    interferometer = create_MZI(
        time = T,
        diamonds = Q,
        N_LMT = 1,
        k_eff = k,
        lower_laser_height = -1,
        baseline = L + Q ** 2 * DEFAULT_G * T ** 2 / 2 + 20,
        direction = direction
    )
    phases = list[list[Decimal]]()
    for height in (L, Decimal(0)):
        phases.append(numerical_phases(
            interferometer = interferometer,
            initial_height = height,
            initial_velocity = initial_velocity,
            gravity_model = "homogeneous",
            include_FSL_contribution = True,
            include_Doppler_effect = include_Doppler,
            include_internal_state_changes = True
        ))
    propagation = phases[0][0] - phases[1][0]
    separation = phases[0][1] - phases[1][1]
    kick = phases[0][2] - phases[1][2]

    if include_Doppler:
        expected_separation = s * U

    else:
        expected_separation = - s * U

    assert abs(propagation + separation + kick) < Decimal(10) ** -15
    assert abs(kick) < Decimal(10) ** -30
    assert relative_deviation(value = separation, reference = expected_separation) < 10 ** -6


''' Gravity gradient term of the single photon gradiometer (Sr clock transition, upper minus lower ensemble, separated by L, launched with v0 = Q g T), as in Eq. (18) of the revised version of
Werner, Alibabaei and Gaaloul, "Terrestrial gravitational wave detection with atom interferometers", doi:10.48550/arXiv.2609.01227:
    s Q k Gamma L T^2 - Q k Gamma T^2 (L / c) (7 Q g T - 4 v0)
with s = 1 for light up, -1 for light down. The gradient term is the gradiometer phase in the constant gradient minus the one in the homogeneous field, so the homogeneous offset drops out.
The first term, without the FSL, agrees to 5e-7 (Q = 1, L = 10 m) and 1.3e-5 (Q = 5, L = 69.3 m). The second term is the FSL part (gradient term with minus without the FSL).
As in the check of the paper, without the Doppler chirp.
Measured deviation of the FSL part from Eq. (18): -6.7e-4 (light up) and +6.7e-4 (light down) for Q = 1, -1.6e-4 and +1.1e-4 for Q = 5.
The part that changes its sign with the light direction is about the recoil, v_rec / (2 Q g T) (6.7e-4 for Q = 1, 1.3e-4 for Q = 5), which Eq. (18) leaves out.
The paper states an agreement to 1e-3. '''
@pytest.mark.parametrize("direction", ["Up", "Down"])
@pytest.mark.parametrize("Q, L", [(1, Decimal(10)), (5, Decimal("69.336"))])
def test_gradiometer_finite_speed_of_light_gradient_term_matches_eq_18(Q, L, direction):
    T = Decimal("0.5")
    initial_velocity = DEFAULT_G * Q * T
    if direction == "Up":
        s = 1

    else:
        s = -1

    interferometer = create_MZI(
        time = T,
        diamonds = Q,
        N_LMT = 1,
        k_eff = k_Sr,
        lower_laser_height = -1,
        baseline = L + 50,
        direction = direction
    )

    gradient_term = dict[bool, Decimal]()
    for include_FSL in (False, True):
        settings: dict[str, Any] = dict(
            interferometer = interferometer,
            initial_velocity = initial_velocity,
            include_FSL_contribution = include_FSL,
            include_internal_state_changes = True
        )
        gradiometer_phase = dict[str, Decimal]()
        for gravity_model in ("constant gradient", "homogeneous"):
            upper = total_phase(initial_height = L, gravity_model = gravity_model, **settings)
            lower = total_phase(initial_height = 0, gravity_model = gravity_model, **settings)
            gradiometer_phase[gravity_model] = upper - lower

        gradient_term[include_FSL] = gradiometer_phase["constant gradient"] - gradiometer_phase["homogeneous"]

    leading_term = s * Q * k_Sr * DEFAULT_GRAVITY_GRADIENT * L * T ** 2
    fsl_term = - Q * k_Sr * DEFAULT_GRAVITY_GRADIENT * T ** 2 * (L / c) * (7 * Q * DEFAULT_G * T - 4 * initial_velocity)

    assert relative_deviation(value = gradient_term[False], reference = leading_term) < 10 ** -4
    assert relative_deviation(value = gradient_term[True] - gradient_term[False], reference = fsl_term) < 10 ** -3


''' The wrappers pass time_discretization on, so that the convergence can be checked for differential measurements as well:
Each wrapper equals the difference of two numerical_phases calls with the same number of time steps. With a test mass, the phase depends (slightly) on it. '''
def test_differential_wrappers_pass_on_time_discretization() -> None:
    test_mass: dict[str, Any] = dict(test_mass = TungstenTestMass(experiment = StanfordMassSimplified(), radial_distance = 0.0), tungsten_positions = [4.0])
    no_fsl: dict[str, Any] = dict(include_FSL_contribution = False, include_Doppler_effect = False)
    wrapper_settings: dict[str, Any] = dict(init_height = Decimal(0), init_velocity = Decimal(10), time_discretization = 200, **no_fsl, **test_mass)
    other_k = mzi(k_vector = 2 * k_clock)

    differential_phase = numerical_differential_interferometer(interferometer_1 = mzi(), interferometer_2 = other_k, **wrapper_settings)
    expected_differential_phase = total_phase(interferometer = mzi(), time_discretization = 200, **test_mass) - total_phase(interferometer = other_k, time_discretization = 200, **test_mass)

    gradiometer_phase = numerical_same_interferometer_height_difference(interferometer = mzi(), height_delta = Decimal(1), **wrapper_settings)
    expected_gradiometer_phase = (
        total_phase(interferometer = mzi(), time_discretization = 200, **test_mass)
        - total_phase(interferometer = mzi(), initial_height = 1, time_discretization = 200, **test_mass)
    )

    assert differential_phase == expected_differential_phase
    assert gradiometer_phase == expected_gradiometer_phase
    # The number of time steps matters for this signal, i.e. the comparison above is not passed with the default of 1000 steps.
    assert expected_differential_phase != total_phase(interferometer = mzi(), **test_mass) - total_phase(interferometer = other_k, **test_mass)


''' The gradiometer wrapper passes z_offset on: The GGN model "underground" depends on the depth z_offset - z below the surface. '''
def test_gradiometer_passes_on_z_offset() -> None:
    noise = GGN_Noise_Model(type = "NHNM", frequencies = np.linspace(0.1, 1, 10), rng = 5, model = "underground")
    settings: dict[str, Any] = dict(GGN_noise = noise, z_offset = 20.0, time_discretization = 200)
    wrapper_settings: dict[str, Any] = dict(init_height = Decimal(0), init_velocity = Decimal(10), include_FSL_contribution = False, include_Doppler_effect = False)

    gradiometer_phase = numerical_same_interferometer_height_difference(interferometer = mzi(), height_delta = Decimal(1), **wrapper_settings, **settings)
    expected_phase = total_phase(interferometer = mzi(), **settings) - total_phase(interferometer = mzi(), initial_height = 1, **settings)
    default_z_offset = numerical_same_interferometer_height_difference(interferometer = mzi(), height_delta = Decimal(1), GGN_noise = noise, time_discretization = 200, **wrapper_settings)

    assert gradiometer_phase == expected_phase
    assert gradiometer_phase != default_z_offset


# ~~~~~~~~~~~~~~~~~~~~~~~~~
# ~~~ Decimal precision ~~~
# ~~~~~~~~~~~~~~~~~~~~~~~~~

''' numerical_phases evaluates its phases at 45 significant digits also in a worker thread with the default 28-digit Decimal context, and leaves the caller's context unchanged. '''
def test_phase_precision_in_worker_thread() -> None:
    interferometer = mzi()

    def calculate(digits: int) -> list:
        with localcontext(prec = digits):
            phases = numerical_phases(
                interferometer = interferometer, initial_height = 0, initial_velocity = 10,
                gravity_model = "constant gradient", time_discretization = 10,
                include_FSL_contribution = False, include_Doppler_effect = False,
            )
            assert getcontext().prec == digits
            return phases[:3]

    expected = calculate(45)
    assert len(expected[2].as_tuple().digits) == 45
    with ThreadPoolExecutor(max_workers = 1) as pool:
        assert pool.submit(calculate, 28).result() == expected


''' The phase-summing and differential wrappers evaluate their sums and differences at 45 significant digits regardless of the caller's Decimal precision, and leave the caller's context unchanged. '''
def test_phase_precision_of_sums_and_differences() -> None:
    settings: dict[str, Any] = dict(
        init_height = Decimal(0), init_velocity = Decimal(10), gravity_model = "constant gradient",
        include_FSL_contribution = False, include_Doppler_effect = False, time_discretization = 10,
    )

    def calculate() -> tuple[Decimal, Decimal, Decimal]:
        return (
            num_phase_with_origin(interferometer = mzi(), **settings),
            numerical_differential_interferometer(interferometer_1 = mzi(), interferometer_2 = mzi(n = 2), **settings),
            numerical_same_interferometer_height_difference(interferometer = mzi(), height_delta = Decimal(1), **settings),
        )

    with localcontext(prec = 45):
        expected = calculate()
    with localcontext(prec = 17):
        assert calculate() == expected
        assert getcontext().prec == 17


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# ~~~ Single photon pulses with the finite speed of light ~~~
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

def fsl_phases(interferometer: Interferometer, **kwargs: Any) -> list:
    settings: dict[str, Any] = dict(interferometer = interferometer, initial_height = 0, initial_velocity = 10, include_FSL_contribution = True, include_internal_state_changes = True)
    settings.update(kwargs)
    return numerical_phases(**settings)


def test_single_photon_pulses_need_light_direction_with_fsl() -> None:
    interferometer = mzi(clock = True)
    interferometer.pulses[1].direction = None

    with pytest.raises(ValueError, match = "pulse 1 has none"):
        fsl_phases(interferometer = interferometer)

    # Without the FSL, the light direction does not enter.
    assert fsl_phases(interferometer = interferometer, include_FSL_contribution = False)[0] is not None


''' Each photon of a single photon pulse changes the internal state, so the internal states are needed as soon as a single photon pulse transfers momentum.
This includes the clock MZI with an even n, whose arms are in g between the pulses (but in e within the split pulses). '''
@pytest.mark.parametrize("interferometer", [
    mzi(clock = True),
    mach_zehnder(T = 1, k_vector = k_clock, n = 2, interaction_type = "Single_Photon", clock = True),
])
def test_single_photon_transitions_need_internal_states_with_fsl(interferometer: Interferometer) -> None:
    with pytest.raises(ValueError, match = "include_internal_state_changes"):
        fsl_phases(interferometer = interferometer, include_internal_state_changes = False)


''' With the finite speed of light, each photon of a single photon pulse changes the internal state, also for one photon momentum per pulse: An arm that receives an odd number
of photon momenta has to change its internal state, an arm that receives an even number has to keep it. Photon momenta without a change of the internal state are Bragg pulses.
Without the finite speed of light, the photon momenta are imprinted in a single instant (k z), and the internal states are not checked.
Note (previous version): Single photon pulses without a change of the internal state were accepted with the finite speed of light (as LMT pairs in a single instant). '''
@pytest.mark.parametrize("interferometer, message", [
    (mzi(), "receives 1 photon momenta and stays in g"),
    (mzi(n = 3), "receives 3 photon momenta and stays in g"),
    (mzi(n = 2, clock = True), "receives 2 photon momenta and goes from g to e"),
])
def test_single_photon_momenta_follow_the_internal_states_with_fsl(interferometer: Interferometer, message: str) -> None:
    with pytest.raises(ValueError, match = message):
        fsl_phases(interferometer = interferometer)

    assert fsl_phases(interferometer = interferometer, include_FSL_contribution = False)[0] is not None


def test_single_photon_state_change_needs_momentum_transfer() -> None:
    interferometer = Interferometer(
        name = "Broken clock MZI",
        time_intervals = [1, 1],
        upper_momentum = [0, 1, 0, 0],
        lower_momentum = [0, 0, 1, 0],
        upper_internal_state = ["g", "e", "g", "g"],
        lower_internal_state = ["g", "e", "e", "g"],
        pulses = light_pulses(
            number = 3,
            type = "Single_Photon",
            k_vector = k_clock,
            direction = "Up"
        )
    )

    with pytest.raises(ValueError, match = "without momentum transfer"):
        fsl_phases(interferometer = interferometer)


def test_single_photon_frequency_has_to_match_clock_frequency() -> None:
    with pytest.raises(ValueError, match = "clock_frequency"):
        fsl_phases(interferometer = mzi(clock = True, k_vector = k_Rb))



# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# ~~~ g and gravity gradient as parameters ~~~
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

''' The MZI measures the g that is passed to numerical_phases, not the default value. '''
@pytest.mark.parametrize("g", [Decimal("9.81"), Decimal("1.62")])
def test_mzi_measures_the_given_g(g: Decimal) -> None:
    # On the Moon (1.62 m/s^2), the atoms launched with 10 m/s rise to 31 m.
    phase = total_phase(interferometer = mzi(baseline = 40), g = g)

    assert relative_deviation(value = g_estimate(phase = phase, n = 1, k = k_clock, T = 1), reference = g) < 1e-12


''' The gradiometer measures the gravity gradient that is passed to the wrappers: phase difference - k Gamma T^2 delta_z, see test_gradiometer_measures_gravity_gradient. '''
def test_gradiometer_measures_the_given_gradient() -> None:
    T, delta_z, gradient = Decimal(1), Decimal(5), Decimal("1e-5")
    differential_phase = numerical_same_interferometer_height_difference(
        interferometer = mzi(T = T),
        height_delta = delta_z,
        init_height = Decimal(0),
        init_velocity = Decimal(10),
        gravity_model = "constant gradient",
        include_FSL_contribution = False,
        include_Doppler_effect = False,
        gravity_gradient = gradient,
    )

    assert relative_deviation(value = differential_phase, reference = - k_clock * gradient * T ** 2 * delta_z) < 1e-2


''' A LightPulse checks its k-vector at the construction (see tests/test_classes.py). numerical_phases checks it again, since it can be changed afterwards. '''
def test_two_photon_pulses_need_two_k_vectors():
    interferometer = mzi(interaction_type = "Two_Photon", k_vector = [k_Rb / 2, k_Rb / 2])
    interferometer.pulses[1].k_vector = k_Rb  # Changed after the construction, which validates it.

    with pytest.raises(ValueError, match = "Pulse 1 is a Bragg pulse and needs the k-vectors of both beams"):
        total_phase(interferometer = interferometer)


''' The momentum lists count photon momenta hbar k_eff, and numerical_phases uses one k-vector for all pulses: All pulses need the same effective k-vector,
and all two-photon pulses the same beams [k_1, k_2], also if k_1 + k_2 agrees. '''
def test_all_pulses_need_the_same_effective_k_vector():
    interferometer = mzi(clock = True)
    interferometer.pulses[2] = LightPulse(
        type = "Single_Photon",
        k_vector = 2 * k_clock,
        direction = "Up"
    )

    with pytest.raises(ValueError, match = "All pulses need the same effective k-vector, but pulse 2"):
        total_phase(interferometer = interferometer)


def test_all_two_photon_pulses_need_the_same_beams():
    interferometer = mzi(interaction_type = "Two_Photon", k_vector = [k_Rb / 2, k_Rb / 2])
    interferometer.pulses[1] = LightPulse(
        type = "Bragg",
        k_vector = [k_Rb / 4, 3 * k_Rb / 4]
    )

    with pytest.raises(ValueError, match = "All two-photon pulses need the same beams \\[k_1, k_2\\], but pulse 1"):
        total_phase(interferometer = interferometer)


# END OF FILE

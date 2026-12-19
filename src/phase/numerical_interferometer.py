"""Numerical phase of atom interferometers in one dimension (vertical), with 45 significant digits (Decimal).

The interferometer (pulse times, momentum transfers, internal states, light pulses, lasers) comes from an Interferometer object (phase.classes).
numerical_phases follows both arms through the sequence:
- The atoms fall in the gravitational field of gravitational_model (background model, test masses, additional global acceleration such as the tides).
  Gravity gradient noise (GGN_noise) enters only the propagation phase, not the trajectories.
  A gravitational wave (gw) stretches the heights of the lasers and of the atoms as seen by the light.
- Each laser pulse is traced from its laser (or the retro-reflection mirror) to the atom with the finite speed of light (FSL), see photon_atom_interaction_time.
- With FSL, a pulse that gives an arm several photon momenta (LMT) is split into one pulse per photon momentum, see split_lmt_pulses. Without FSL, they are imprinted in a single instant.
- Between two pulses, each free propagation is split into time_discretization steps.
- Both arms have to stay between the lasers until the detection, otherwise numerical_phases raises an AtomOutsideBaselineError.

The phase difference between the upper and the lower arm consists of three parts:
- Propagation phase: integral of the Lagrangian along both arms, (1 / hbar) * integral (L_upper - L_lower) dt, with Simpson's rule along each time step.
- Separation phase: (z_lower - z_upper) * (mean final velocity) * m / hbar, as the arms do not close exactly.
- Kick phase: laser phase imprinted at each pulse, spatial part k z and temporal part - omega t (with FSL, at the emission time), plus laser phase noise and mirror jitter.
  For the photon of a single photon pulse that changes the internal state, the imprinted phase is the phase of the light at the emission: With FSL, its spatial and temporal part cancel.
  With include_internal_state_changes, the photon that changes the internal state also carries the carrier phase - omega t of its laser, which runs continuously from t = 0
  (see laser_carrier_phase). For a laser on resonance, it cancels the internal phase of the excited state.

PHASE is only designed for closed interferometers: Both arms end with the same momentum and, for the nominal pulse times t_i, at the same height (without gravity gradients),
i.e. the differences n_i of the momentum transfers of pulse i to the upper and the lower arm sum to zero, and so do n_i t_i. Examples are the Mach-Zehnder interferometer,
the butterfly and the multi-diamond interferometer. The separation phase covers the small separation that remains in a closed interferometer, e.g. from gravity gradients or the
finite speed of light. Open sequences (e.g. a Ramsey sequence or a Mach-Zehnder interferometer with unequal pulse separations) are not modeled completely: The detuning of a pulse
starts with zero phase at each emission, and the phase is the one of a single pair of trajectories, while the phase of an open interferometer depends on the initial velocity
(k v_0 (T_2 - T_1) for a Mach-Zehnder interferometer), which washes out the contrast for a thermal cloud.
Note (previous version): The laser phase at the emission of each pulse was set to zero. Open sequences missed the phase - w * sum_i n_i t_i of a laser with the frequency w,
which vanishes for closed interferometers only.

Entry points:
- numerical_phases: the three phase parts and both trajectories.
- num_phase_with_origin: one interferometer, one selected phase part or their sum.
- numerical_differential_interferometer: difference of two interferometers (e.g. two species) with the same lasers and initial conditions.
- numerical_same_interferometer_height_difference: gradiometer, the same interferometer at two initial heights.
All of them compute with 45 significant digits, also in worker threads, and leave the Decimal context of the caller unchanged.
"""

import functools
import math
import warnings
from collections.abc import Callable
from decimal import Decimal, localcontext
from typing import Any, cast

import scipy.constants as spc

import phase.gravitational_model.gravitational_model as gravitational_model
import phase.laser_phase_noise_model.laser_phase_noise_model as laser_phase_noise_model
from phase.classes import (
    GGN_Noise_Model,
    GravWave,
    GW_strain,
    Interferometer,
    LightPulse,
    TestMass,
    zeroGW,
)
from phase.decimal_additional_functions import precision
from phase.gravitational_model import (
    DEFAULT_G,
    DEFAULT_GRAVITY_GRADIENT,
    GravityModel,
    create_displacement_noise_at_time,
    model_g,
    model_phi,
)
from phase.laser_phase_noise_model import phase_noise


class AtomOutsideBaselineError(ValueError):
    """ An atom leaves the baseline between the lower laser (or the retro-reflection mirror) and the upper laser. The light cannot reach it there, so the phase has no meaning. """


def accept_deprecated_gravity_model_names[**P, R](function: Callable[P, R]) -> Callable[P, R]:

    """ Accepts the former names ideal_potential and ideal_trajectory with a DeprecationWarning, until version 1.0.
    Both former parameters had the default "homogeneous", independently of each other. A missing one is therefore set to "homogeneous", not to the other one,
    so that old calls give the same results. """

    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        former = {name: kwargs.pop(name) for name in ("ideal_potential", "ideal_trajectory") if name in kwargs}

        if former:
            if "gravity_model" in kwargs or "trajectory_gravity_model" in kwargs:
                raise TypeError("Pass either gravity_model and trajectory_gravity_model or the former names ideal_potential and ideal_trajectory, not both.")

            warnings.warn(
                "ideal_potential and ideal_trajectory are deprecated and will be removed in version 1.0. Use gravity_model for the field, "
                "and trajectory_gravity_model only if the trajectories need a different model.",
                DeprecationWarning,
                stacklevel = 2,
            )
            kwargs["gravity_model"] = former.get("ideal_potential", "homogeneous")
            kwargs["trajectory_gravity_model"] = former.get("ideal_trajectory", "homogeneous")

        return function(*args, **kwargs)

    return cast(Callable[P, R], wrapper)


def _with_phase_precision[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """ Use PHASE precision for photon travel times, propagation and phase arithmetic in every thread. """

    @functools.wraps(function)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        with localcontext(prec = precision):
            return function(*args, **kwargs)

    return wrapper


# ~~~~~~~~~~~~~~~~~~~~~~~~~~
# ~~~ Numerical Analysis ~~~
# ~~~~~~~~~~~~~~~~~~~~~~~~~~

# Speed of light in m/s (exact in SI units). An int, so that it combines with Decimal without float rounding.
c = 299792458


def photon_trajectory(
    start_height: Decimal,
    direction: str,
    time_step: Decimal
) -> Decimal:
    """Height of a photon that starts at start_height and flies up or down for the time time_step: z_0 + c t or z_0 - c t.

    Args:
        start_height (Decimal): Height of the photon at the start in m.
        direction (str): Direction of the flight. Either "up" or "down" (lowercase).
        time_step (Decimal): Flight time in s.

    Returns:
        Decimal: Photon height after time_step in m.
    """

    if direction == "up":
        direction_value = 1

    elif direction == "down":
        direction_value = -1

    else:
        raise ValueError("Typo in photon_trajectory function.")

    return start_height + Decimal(direction_value) * c * time_step


def atom_step(
    start_height: Decimal,
    start_velocity: Decimal,
    model: GravityModel,
    time_step: Decimal,
    absolute_time: Decimal,
    additional_acceleration: Decimal,
    g: Decimal = DEFAULT_G,
    gravity_gradient: Decimal = DEFAULT_GRAVITY_GRADIENT,
    test_mass: TestMass | None = None,
    tungsten_positions: list | float | None = None,
) -> list[Decimal]:

    """Height and velocity of the atom after one time step of the velocity Verlet method:
    z' = z + v dt - g(z, t) dt^2 / 2 and v' = v - (g(z, t) + g(z', t + dt)) dt / 2.
    The step starts at start_height z with start_velocity v at the time absolute_time t. The height moves with the acceleration g of model_g at the start of the step,
    held constant during the step. The velocity takes the mean of the accelerations at both ends of the step. The error of one step is of third order in dt,
    the error of the heights and velocities after a fixed time of second order, see time_discretization of numerical_phases.
    In a homogeneous field, both accelerations are the same and the step is exact. Each step evaluates model_g twice: at the start and at the end of the step.

    Note (previous version): The height came from atom_trajectory (with the acceleration at the start of the step) and the velocity from atom_velocity, v - g(z) dt
    with one acceleration. In the free propagation, numerical_phases took it at the height after the step, i.e. the position update used g(z_n), the velocity update g(z_n+1)
    (semi-implicit Euler). In a gravity gradient Gamma, this changed the velocity by Gamma v dt^2 / 2 per step, i.e. by Gamma v t dt / 2 after the time t:
    The trajectories and all three phases were first order in dt (e.g. 0.24 rad in the kick and the propagation phase and 0.49 rad in the separation phase
    of a Mach-Zehnder interferometer with T = 1 s and 1000 steps per segment in the Earth's gradient, cancelling to 5 * 10 ** -7 rad in their sum).

    Args:
        start_height (Decimal): Height of the atom at the start of the step in m.
        start_velocity (Decimal): Velocity of the atom at the start of the step in m/s (positive upwards).
        model (GravityModel): Model of the background field, see gravitational_model.
        time_step (Decimal): Length dt of the step in s.
        absolute_time (Decimal): Time at the start of the step in s, for time-dependent accelerations.
        additional_acceleration (Decimal): Additional homogeneous acceleration in m/s^2, see model_g (additional_global_acceleration).
        g (Decimal): Gravitational acceleration of the background field in m/s^2, see model_g.
        gravity_gradient (Decimal): Vertical gravity gradient in 1/s^2, see model_g (only for the model "constant gradient").
        test_mass (TestMass | None): Test mass configuration (e.g. tungsten), or None.
        tungsten_positions (list | float | None): Heights of the test masses in m, or None.

    Returns:
        list[Decimal]: [height in m, velocity in m/s (positive upwards)] of the atom after the step.
    """

    """ Acceleration at the start of the step. """
    start_acceleration = model_g(
        h = start_height,
        model = model,
        absolute_time = absolute_time,
        additional_global_acceleration = additional_acceleration,
        g = g,
        gravity_gradient = gravity_gradient,
        tungsten_positions = tungsten_positions,
        test_mass = test_mass
    )

    """ Height after the step, with the acceleration at the start of the step held constant. """
    end_height = start_height + start_velocity * time_step - Decimal(0.5) * start_acceleration * time_step ** 2

    """ Acceleration at the end of the step: at the height after the step and the time t + dt. """
    end_acceleration = model_g(
        h = end_height,
        model = model,
        absolute_time = absolute_time + time_step,
        additional_global_acceleration = additional_acceleration,
        g = g,
        gravity_gradient = gravity_gradient,
        tungsten_positions = tungsten_positions,
        test_mass = test_mass
    )

    """ Velocity after the step, with the mean of both accelerations. """
    end_velocity = start_velocity - (start_acceleration + end_acceleration) / 2 * time_step

    return [end_height, end_velocity]


def light_travel_mid_acceleration(
    start_height: Decimal,
    start_velocity: Decimal,
    start_acceleration: Decimal,
    model: GravityModel,
    time_step: Decimal,
    absolute_time: Decimal,
    additional_acceleration: Decimal,
    g: Decimal = DEFAULT_G,
    gravity_gradient: Decimal = DEFAULT_GRAVITY_GRADIENT,
    test_mass: TestMass | None = None,
    tungsten_positions: list | float | None = None,
) -> Decimal:

    """Acceleration in the middle of a light travel step of length time_step dt (see light_travel_step), at the time t + dt / 2 and at the height z + v dt / 2 - a dt^2 / 8,
    which the atom reaches after half the step with the acceleration a at the start held constant. In a gravity gradient Gamma, this height misses Gamma v dt^3 / 48,
    which changes the acceleration only by Gamma^2 v dt^3 / 48.

    Args:
        start_height (Decimal): Height of the atom at the start of the step in m.
        start_velocity (Decimal): Velocity of the atom at the start of the step in m/s (positive upwards).
        start_acceleration (Decimal): Acceleration of model_g at the start of the step in m/s^2 (positive downwards).
        model (GravityModel): Model of the background field, see gravitational_model.
        time_step (Decimal): Length dt of the step in s.
        absolute_time (Decimal): Time at the start of the step in s, for time-dependent accelerations.
        additional_acceleration (Decimal): Additional homogeneous acceleration in m/s^2, see model_g (additional_global_acceleration).
        g (Decimal): Gravitational acceleration of the background field in m/s^2, see model_g.
        gravity_gradient (Decimal): Vertical gravity gradient in 1/s^2, see model_g (only for the model "constant gradient").
        test_mass (TestMass | None): Test mass configuration (e.g. tungsten), or None.
        tungsten_positions (list | float | None): Heights of the test masses in m, or None.

    Returns:
        Decimal: Acceleration in the middle of the step in m/s^2 (positive downwards).
    """

    half_step = time_step / 2
    mid_height = start_height + start_velocity * half_step - start_acceleration * half_step ** 2 / 2

    return model_g(
        h = mid_height,
        model = model,
        absolute_time = absolute_time + half_step,
        additional_global_acceleration = additional_acceleration,
        g = g,
        gravity_gradient = gravity_gradient,
        tungsten_positions = tungsten_positions,
        test_mass = test_mass
    )


def light_travel_step(
    start_height: Decimal,
    start_velocity: Decimal,
    model: GravityModel,
    time_step: Decimal,
    absolute_time: Decimal,
    additional_acceleration: Decimal,
    g: Decimal = DEFAULT_G,
    gravity_gradient: Decimal = DEFAULT_GRAVITY_GRADIENT,
    test_mass: TestMass | None = None,
    tungsten_positions: list | float | None = None,
) -> list[Decimal]:

    """Height and velocity of the atom after the light travel time of a pulse, i.e. from the emission of the pulse (or the reflection at the mirror) to the interaction.
    numerical_phases takes the light travel time, up to about 10 ** -6 s, in a single step, and photon_atom_interaction_time lets the photon meet the atom where this step puts it.
    The step therefore has to be more accurate than one step of atom_step (velocity Verlet): In a gravity gradient Gamma, velocity Verlet misses Gamma v dt^3 / 6 of the height
    and Gamma g dt^3 / 12 of the velocity, e.g. 5 * 10 ** -27 m and 2.5 * 10 ** -27 m/s for the default gravity_gradient, v = 10 m/s and dt = 10 ** -7 s (a light path of 30 m).

    We take the acceleration a at the start, a_mid in the middle (see light_travel_mid_acceleration) and a_end at the end of the step:
    z' = z + v dt - (a + 2 a_mid) dt^2 / 6 and v' = v - (a + 4 a_mid + a_end) dt / 6.
    The velocity is Simpson's rule for the integral of the acceleration, the height the corresponding rule for its integral weighted with dt - t.
    Both are exact if the acceleration is a polynomial of degree 2 in the time along the step. In a gravity gradient, the remaining error is of order Gamma^2 v dt^5 for the height
    and Gamma^2 v dt^4 for the velocity (see test_light_travel_step_in_a_gravity_gradient).
    We write both as the velocity Verlet step of atom_step plus a correction with the differences of the accelerations. In a homogeneous field without test masses,
    all three accelerations are equal, the corrections vanish exactly and the step gives the same numbers as atom_step.
    The step evaluates model_g three times.

    Note (previous version): The light travel steps used atom_step, i.e. one velocity Verlet step. numerical_phases passed the end of the step as absolute_time
    (atom_step expects its start), which had no effect, since the accelerations of model_g do not depend on the time.

    Args:
        start_height (Decimal): Height of the atom at the start of the step in m.
        start_velocity (Decimal): Velocity of the atom at the start of the step in m/s (positive upwards).
        model (GravityModel): Model of the background field, see gravitational_model.
        time_step (Decimal): Length dt of the step (the light travel time) in s.
        absolute_time (Decimal): Time at the start of the step (the emission of the pulse) in s, for time-dependent accelerations.
        additional_acceleration (Decimal): Additional homogeneous acceleration in m/s^2, see model_g (additional_global_acceleration).
        g (Decimal): Gravitational acceleration of the background field in m/s^2, see model_g.
        gravity_gradient (Decimal): Vertical gravity gradient in 1/s^2, see model_g (only for the model "constant gradient").
        test_mass (TestMass | None): Test mass configuration (e.g. tungsten), or None.
        tungsten_positions (list | float | None): Heights of the test masses in m, or None.

    Returns:
        list[Decimal]: [height in m, velocity in m/s (positive upwards)] of the atom after the step.
    """

    """ Accelerations at the start and in the middle of the step. """
    start_acceleration = model_g(
        h = start_height,
        model = model,
        absolute_time = absolute_time,
        additional_global_acceleration = additional_acceleration,
        g = g,
        gravity_gradient = gravity_gradient,
        tungsten_positions = tungsten_positions,
        test_mass = test_mass
    )
    mid_acceleration = light_travel_mid_acceleration(
        start_height = start_height,
        start_velocity = start_velocity,
        start_acceleration = start_acceleration,
        model = model,
        time_step = time_step,
        absolute_time = absolute_time,
        additional_acceleration = additional_acceleration,
        g = g,
        gravity_gradient = gravity_gradient,
        tungsten_positions = tungsten_positions,
        test_mass = test_mass,
    )

    """ Height after the step: the step of atom_step, - a dt^2 / 2, plus the correction - (a_mid - a) dt^2 / 3, i.e. - (a + 2 a_mid) dt^2 / 6 in total. """
    end_height = start_height + start_velocity * time_step - Decimal(0.5) * start_acceleration * time_step ** 2 - (mid_acceleration - start_acceleration) * time_step ** 2 / 3

    """ Acceleration at the end of the step: at the height after the step and the time t + dt. """
    end_acceleration = model_g(
        h = end_height,
        model = model,
        absolute_time = absolute_time + time_step,
        additional_global_acceleration = additional_acceleration,
        g = g,
        gravity_gradient = gravity_gradient,
        tungsten_positions = tungsten_positions,
        test_mass = test_mass
    )

    """ Velocity after the step: the step of atom_step, - (a + a_end) dt / 2, plus the correction (a + a_end - 2 a_mid) dt / 3, i.e. - (a + 4 a_mid + a_end) dt / 6 in total. """
    end_velocity = start_velocity - (start_acceleration + end_acceleration) / 2 * time_step + (start_acceleration + end_acceleration - 2 * mid_acceleration) * time_step / 3

    return [end_height, end_velocity]


# Both photon functions compute with the phase precision also when they are called directly.
@_with_phase_precision
def photon_atom_interaction_time(
    photon_start_height: Decimal,
    light_direction: str,
    target_height: Decimal,
    target_velocity: Decimal,
    trajectory_gravity_model: GravityModel,
    absolute_time: Decimal = Decimal(0),
    add_acceleration: Decimal = Decimal(0),
    g: Decimal = DEFAULT_G,
    gravity_gradient: Decimal = DEFAULT_GRAVITY_GRADIENT,
    test_mass: TestMass | None = None,
    tungsten_positions: list | float | None = None,
) -> Decimal:

    """Time until a photon, which starts at photon_start_height now, meets the falling atom (finite speed of light).

    The photon moves as z_photon + s c t (s = 1 for "up", s = -1 for "down"). The atom moves as in light_travel_step over the whole light travel time,
    z + v t - a_eff t^2 / 2 with the effective acceleration a_eff = (a + 2 a_mid) / 3 of the accelerations at its height now and in the middle of the step.
    numerical_phases places the atom with light_travel_step over the same time and with the same accelerations (also test masses),
    so the photon meets the atom exactly there. For a given a_eff, both meet at the positive root of s a_eff t^2 / 2 + (c - s v) t - d = 0, with the distance d = s (z - z_photon) >= 0.
    We take the root as t = 2 d / (b + sqrt(b^2 + 2 s a_eff d)) with b = c - s v, which avoids the cancellation of the textbook form and also holds for a_eff = 0.
    a_mid depends on t, so we solve twice: first with a_eff = a, then with a_eff for this time. The second time changes a_eff only by about Gamma v / 3 times the change of the time,
    e.g. 10 ** -38 m/s^2 for 200 m of light path, which leaves the photon about 10 ** -50 m from the atom.
    In a homogeneous field without test masses, a_mid = a and both solutions are the same.
    In a gravity gradient Gamma, the time deviates from the exact meeting time by order Gamma^2 v t^5 / c (see test_photon_atom_interaction_time_in_a_gravity_gradient).

    Note (previous version): The photon and the atom moved in steps dt, as long as the photon had not reached the atom (moving linearly, z + v dt) after the next step.
    dt started at 10 ** -9 s and was refined by factors of 100 down to 10 ** -37 s (dt_list), and the atom moved with one atom_step per step, without test masses.
    The result was accurate to 10 ** -37 s on this trajectory, but numerical_phases placed the atom with a single atom_step (velocity Verlet) over the light travel time.
    In a gravity gradient Gamma, this step misses Gamma v t^3 / 6 of the height, so the photon missed the placed atom by up to 5 * 10 ** -27 m for 30 m of light path
    and 1.5 * 10 ** -24 m for 200 m (for the default gravity_gradient and v = 10 m/s). A test mass changed the placed atom, but not the search:
    With the simplified Stanford mass (StanfordMassSimplified) at 4 m, the photon missed the placed atom by up to 1.6 * 10 ** -24 m for 30 m of light path.
    Each search took about 700 steps, most of the run time of LMT sequences with two-photon pulses and the finite speed of light
    (e.g. a Bragg MZI with n = 20 and T = 1 s in the gravity gradient took 0.28 s, now 0.05 s).

    Args:
        photon_start_height (Decimal): Height of the laser (or mirror) the photon starts from, in m.
        light_direction (str): Flight direction of the photon, "up" or "down" (lowercase).
        target_height (Decimal): Height of the atom when the photon starts, in m.
        target_velocity (Decimal): Velocity of the atom when the photon starts, in m/s.
        trajectory_gravity_model (GravityModel): Model of the field for the atomic motion, see gravitational_model.
        absolute_time (Decimal): Time when the photon starts, in s, for time-dependent accelerations.
        add_acceleration (Decimal): Additional homogeneous acceleration in m/s^2.
        g (Decimal): Gravitational acceleration in m/s^2, see model_g.
        gravity_gradient (Decimal): Vertical gravity gradient in 1/s^2, see model_g.
        test_mass (TestMass | None): Test mass configuration (e.g. tungsten), or None.
        tungsten_positions (list | float | None): Heights of the test masses in m, or None.

    Returns:
        Decimal: Light travel time in s.

    Raises:
        AtomOutsideBaselineError: If the photon starts on the wrong side of the atom (it can never reach it), i.e. the atom has left the baseline.
        ValueError: If light_direction is neither "up" nor "down".
    """

    if light_direction == "up":
        """ Sanity check for boundary conditions."""
        if photon_start_height > target_height:
            raise AtomOutsideBaselineError(
                f"The light travelling up from z = {float(photon_start_height):.6g} m cannot reach the atom at z = {float(target_height):.6g} m below it: "
                "The atom has left the baseline. Change the launch, the pulse separations or the lasers (lower_laser_height, baseline)."
            )

        direction_value = 1

    elif light_direction == "down":
        """ Sanity check of boundary conditions."""
        if photon_start_height < target_height:
            raise AtomOutsideBaselineError(
                f"The light travelling down from z = {float(photon_start_height):.6g} m cannot reach the atom at z = {float(target_height):.6g} m above it: "
                "The atom has left the baseline. Change the launch, the pulse separations or the lasers (lower_laser_height, baseline)."
            )

        direction_value = -1

    else:
        raise ValueError("Typo in photon_atom_interaction_time function.")

    """ Acceleration of the atom now, as at the start of light_travel_step. """
    start_acceleration = model_g(
        h = target_height,
        model = trajectory_gravity_model,
        absolute_time = absolute_time,
        additional_global_acceleration = add_acceleration,
        g = g,
        gravity_gradient = gravity_gradient,
        tungsten_positions = tungsten_positions,
        test_mass = test_mass
    )

    """ Distance d = s (z - z_photon) between photon and atom and the coefficient b = c - s v of the linear term. """
    distance = Decimal(direction_value) * (target_height - photon_start_height)
    linear_coefficient = c - Decimal(direction_value) * target_velocity

    """ First solution: positive root of s a t^2 / 2 + b t - d = 0 with the acceleration at the start. """
    discriminant = linear_coefficient ** 2 + 2 * Decimal(direction_value) * start_acceleration * distance
    travel_time = 2 * distance / (linear_coefficient + discriminant.sqrt())

    """ Second solution: with the effective acceleration a_eff = a + 2 (a_mid - a) / 3 of light_travel_step for this time. """
    mid_acceleration = light_travel_mid_acceleration(
        start_height = target_height,
        start_velocity = target_velocity,
        start_acceleration = start_acceleration,
        model = trajectory_gravity_model,
        time_step = travel_time,
        absolute_time = absolute_time,
        additional_acceleration = add_acceleration,
        g = g,
        gravity_gradient = gravity_gradient,
        tungsten_positions = tungsten_positions,
        test_mass = test_mass,
    )
    effective_acceleration = start_acceleration + 2 * (mid_acceleration - start_acceleration) / 3
    discriminant = linear_coefficient ** 2 + 2 * Decimal(direction_value) * effective_acceleration * distance

    return 2 * distance / (linear_coefficient + discriminant.sqrt())


@_with_phase_precision
def propagation_time_photon_full_baseline(
    height_upper: Decimal,
    height_lower: Decimal,
) -> Decimal:

    """Flight time (height_upper - height_lower) / c of a photon from height_upper down to height_lower (e.g. from the upper laser to the retro-reflection mirror).
    With a gravitational wave, numerical_phases passes the stretched laser heights.

    Note (previous version): The time was searched in steps of 10 ** -9 s, refined by factors of 100 down to 10 ** -37 s, i.e. it was accurate to 10 ** -37 s.
    The search started at the argument time_counter, which numerical_phases always set to 0.

    Args:
        height_upper (Decimal): Start height of the photon in m.
        height_lower (Decimal): End height of the photon in m.

    Returns:
        Decimal: Flight time in s, counted from the emission at height_upper.
    """

    return (height_upper - height_lower) / c


def validate_single_photon_pulses_with_fsl(
    interferometer: Interferometer,
    k_effective: Decimal,
    include_internal_state_changes: bool
) -> None:

    """ With the finite speed of light, the laser phase of a single photon transition only depends on the emission time of the pulse: Along the light ray, the atom sees s k (z - z_laser) - w t = - w t_emission (w = k c).
    The kick phase k z and the photon travel time cancel, and the signal comes from the different times both arms spend in the excited state
    (Graham et al. 2013, doi:10.1103/PhysRevLett.110.171102; Hu et al. 2017, doi:10.1103/PhysRevLett.119.263601).

    Each photon of a single photon transition changes the internal state, by absorption (g -> e) or by stimulated emission (e -> g). An odd number of photon momenta therefore changes
    the internal state of an arm, an even number keeps it. This holds for one photon momentum as well. Photon momenta without a change of the internal state are Bragg pulses.
    LMT: numerical_phases splits a single photon pulse that gives an arm N > 1 photon momenta into one single photon pulse per photon (split_lmt_pulses), each of which changes the internal state.
    Without the finite speed of light, the pulses are not split and these conditions are not needed: The N photon momenta are imprinted in a single instant, the one photon of an odd N
    that changes the internal state and LMT pairs of counter-propagating photons (absorption from one laser, stimulated emission into the other one), whose laser phase k z remains.
    Note (previous version): With the finite speed of light, LMT was imprinted in a single instant as well, with one photon for the change of the internal state and N - 1 LMT pairs.
    Single photon pulses without a change of the internal state were allowed, all their photon momenta were LMT pairs.

    The following conditions are checked for every "Single_Photon" pulse:
    1. The light direction of the pulse is known (direction of its LightPulse).
    2. An arm that changes its internal state receives momentum.
    3. An arm that receives an odd number of photon momenta changes its internal state, an arm that receives an even number keeps it.
    4. If any single photon pulse transfers momentum, include_internal_state_changes = True and the photon energy matches the internal energy, k_effective c = clock_frequency. """

    single_photon_pulses = list[int]()
    for index in range(len(interferometer.pulses)):
        if interferometer.pulses[index].type == "Single_Photon":
            single_photon_pulses.append(index)

    if len(single_photon_pulses) == 0:
        return

    name = interferometer.name

    for index in range(len(single_photon_pulses)):
        if interferometer.pulses[single_photon_pulses[index]].direction is None:
            raise ValueError(
                "Interferometer " + name + ": Single photon pulses with the finite speed of light need the light direction of each pulse, but pulse "
                + str(single_photon_pulses[index]) + " has none. Set the direction of its LightPulse: \"Up\" if the light comes from the lower laser, \"Down\" if it comes from the upper laser."
            )

    """ Each photon momentum of a single photon pulse belongs to a single photon transition, which changes the internal state. Hence the internal states are needed as soon as
    any single photon pulse transfers momentum. """
    any_momentum_transfer = False
    for pulse in single_photon_pulses:
        for arm, momentum, states in (("upper", interferometer.upper_momentum, interferometer.upper_internal_state), ("lower", interferometer.lower_momentum, interferometer.lower_internal_state)):
            momentum_transfer = momentum[pulse + 1] - momentum[pulse]
            state_change = states[pulse] != states[pulse + 1]
            any_momentum_transfer = any_momentum_transfer or momentum_transfer != 0

            if state_change and momentum_transfer == 0:
                raise ValueError(
                    f"Interferometer {name}: In single photon pulse {pulse}, the {arm} arm goes from {states[pulse]} to {states[pulse + 1]} without momentum transfer. "
                    "A single photon transition always transfers the photon momentum."
                )

            if abs(momentum_transfer) % 2 == 1 and not state_change:
                raise ValueError(
                    "Interferometer " + name + ": In single photon pulse " + str(pulse) + ", the " + arm + " arm receives " + str(abs(momentum_transfer)) + " photon momenta and stays in "
                    + states[pulse] + ". Each photon of a single photon transition changes the internal state, so an odd number changes it. "
                    + "Photon momenta without a change of the internal state are Bragg pulses."
                )

            if momentum_transfer != 0 and abs(momentum_transfer) % 2 == 0 and state_change:
                raise ValueError(
                    "Interferometer " + name + ": In single photon pulse " + str(pulse) + ", the " + arm + " arm receives " + str(abs(momentum_transfer)) + " photon momenta and goes from "
                    + states[pulse] + " to " + states[pulse + 1] + ". Each photon of a single photon transition changes the internal state, so an even number keeps it."
                )

    if not any_momentum_transfer:
        return

    if not include_internal_state_changes:
        raise ValueError(
            f"Interferometer {name}: Single photon transitions with the finite speed of light need include_internal_state_changes = True. "
            "The laser phase of a single photon transition does not depend on the atomic trajectory, the gravity signal comes from the time in the excited state."
        )

    photon_frequency = k_effective * Decimal(c)
    clock_frequency = Decimal(interferometer.clock_frequency)
    if abs(photon_frequency / clock_frequency - 1) > Decimal("1e-9"):
        raise ValueError(
            f"Interferometer {name}: The single photon frequency k_effective c = {photon_frequency:.6e} rad/s does not match clock_frequency = {clock_frequency:.6e} rad/s."
        )


def split_lmt_pulses(
    interferometer: Interferometer
) -> tuple[Interferometer, list[Decimal]]:

    """LMT as a sequence of light pulses: Splits every pulse that gives an arm more than one photon momentum into one pulse per photon momentum.
    numerical_phases calls it with the finite speed of light, s.t. each photon is traced from its laser to the atoms. Without the finite speed of light, the photon momenta of a pulse
    are imprinted in a single instant (see validate_single_photon_pulses_with_fsl).

    The split pulses below are one choice of the order and the timing of the photons. Any other sequence (other light directions, delays or order of the arms) can be written out
    instead, pulse by pulse with at most one photon momentum per arm and LightPulse. Such pulses are not split, and numerical_phases computes the sequence as given.

    An arm that receives photon momenta in a pulse gets one per split pulse, in consecutive split pulses. If both arms receive different numbers of photon momenta, the arm with fewer
    photon momenta takes part in the first of its split pulses only.

    Single photon pulses: Each photon changes the internal state of the arm it kicks, g -> e by absorption (kick along the light) or e -> g by stimulated emission (kick against the light).
    The light direction therefore alternates, starting with the direction of the pulse itself, and all photons kick the arm in the same direction. An odd number of photon momenta
    changes the internal state of the arm, an even number keeps it. The first photon of an arm needs the light direction that fits its first transition. An arm whose first photon needs
    the opposite direction of the pulse starts with the second split pulse. At least one arm has to start with the first one, i.e. the direction of the pulse is the light direction of its first photon.
    Example: In the mirror pulse of a clock MZI with an even number n of photon momenta per pulse, both arms are in g and need opposite kicks. With light up, the lower arm takes
    the split pulses 0 to n - 1 and the upper arm the split pulses 1 to n. The closing pulse kicks an arm in g against the kick of the first beam splitter, so its light starts in the
    opposite direction (see mach_zehnder in geometries.py). The mirror pulse takes one split pulse more than the beam splitters, i.e. its photons are on average half an interval
    (duration + baseline / c) later than in the middle between the beam splitters. To first order, this timing asymmetry changes the measured g by (v_0 + s v_rec / 2 - g T) (duration + baseline / c) / T^2,
    with the launch velocity v_0, the light direction s of the first pulse and the recoil velocity v_rec of the n photon momenta (2e-8 of g for v_0 - g T = 0.2 m/s and T = 1 s).
    A written out sequence whose mirror pulse starts half an interval earlier removes it (tests/test_numerical_interferometer.py).
    Bragg pulses: n first-order Bragg pulses with the same beams (not one n-th order pulse). The internal state stays.
    Raman pulses: Not supported yet. As the light direction of single photon pulses, the effective k-vector would have to alternate, i.e. the retro-reflected laser would change from pulse to pulse.

    Timing: The first split pulse keeps the nominal time of the pulse. Each further one is emitted one duration of the LightPulse later, plus baseline / c if the light direction flips,
    s.t. it reaches every atom after the previous one (light from one laser needs at most baseline / c to an atom between the lasers). Two-photon light travels from the upper laser to the mirror
    and back up to the atom, at most 2 baseline / c, so the duration of a Bragg pulse has to be longer. The following time interval shrinks by the duration of the split sequence.
    The light travel times change by h baseline / c with a gravitational wave, which we neglect for the timing.
    Each split pulse has the type, k-vector, detuning and duration of the pulse. A relaunch acts on the last split pulse. Pulses with at most one photon momentum per arm stay as they are.

    Args:
        interferometer (Interferometer): Interferometer whose pulses may transfer several photon momenta to an arm (LMT).

    Returns:
        tuple[Interferometer, list[Decimal]]: The interferometer with the split pulses (the same object if no pulse is split) and, for each of its time intervals, the length of the
            original interval it belongs to. numerical_phases scales the number of time steps of an interval with its share of the original interval.
            The intervals within the split sequence of the last pulse belong to the last original interval.

    Raises:
        ValueError: If the photon momenta of a single photon pulse do not fit the internal states, no arm can start with the light direction of the pulse, the pulse is a Raman pulse,
            the duration of a Bragg pulse is shorter than the light travel time or the split sequence does not fit into the following interval.
    """

    name = interferometer.name
    number_of_pulses = len(interferometer.pulses)
    arm_names = ["upper", "lower"]
    momenta = [interferometer.upper_momentum, interferometer.lower_momentum]
    internal_states = [interferometer.upper_internal_state, interferometer.lower_internal_state]
    relaunches = [interferometer.upper_relaunches, interferometer.lower_relaunches]

    """ First we count the photon momenta of each pulse: the largest number one arm receives (at least one). If no pulse gives an arm more than one photon momentum, nothing changes. """
    number_of_photons = list[int]()
    for pulse in range(number_of_pulses):
        upper_photons = abs(momenta[0][pulse + 1] - momenta[0][pulse])
        lower_photons = abs(momenta[1][pulse + 1] - momenta[1][pulse])
        number_of_photons.append(max(upper_photons, lower_photons, 1))

    if max(number_of_photons) == 1:
        original_interval_lengths = list[Decimal]()
        for index in range(len(interferometer.time_intervals)):
            original_interval_lengths.append(Decimal(interferometer.time_intervals[index]))

        return interferometer, original_interval_lengths

    light_travel_time_baseline = Decimal(interferometer.baseline) / Decimal(c)

    split_pulses = list[LightPulse]()
    time_intervals = list[Decimal]()
    original_interval_lengths = list[Decimal]()
    split_momenta = [[momenta[0][0]], [momenta[1][0]]]
    split_internal_states = [[internal_states[0][0]], [internal_states[1][0]]]
    split_relaunches = [list[int | float | Decimal](), list[int | float | Decimal]()]

    for pulse in range(number_of_pulses):
        light_pulse = interferometer.pulses[pulse]
        photons = [momenta[0][pulse + 1] - momenta[0][pulse], momenta[1][pulse + 1] - momenta[1][pulse]]

        if number_of_photons[pulse] > 1:
            if light_pulse.type == "Raman":
                raise ValueError(
                    "Interferometer " + name + ": Pulse " + str(pulse) + " is a Raman pulse with " + str(number_of_photons[pulse]) + " photon momenta. With the finite speed of light, "
                    + "LMT pulses are split into one pulse per photon momentum, which is not supported yet for Raman pulses."
                )

            if light_pulse.type == "Single_Photon" and light_pulse.direction is None:
                raise ValueError(
                    "Interferometer " + name + ": Pulse " + str(pulse) + " is split into one single photon pulse per photon momentum (LMT) and needs a light direction. "
                    + "Set the direction of its LightPulse."
                )

            if light_pulse.type == "Bragg" and Decimal(light_pulse.duration) <= 2 * light_travel_time_baseline:
                raise ValueError(
                    "Interferometer " + name + ": Pulse " + str(pulse) + " is split into " + str(number_of_photons[pulse]) + " Bragg pulses, emitted one duration ("
                    + str(light_pulse.duration) + " s) apart. The light of a Bragg pulse needs up to 2 baseline / c = " + str(2 * light_travel_time_baseline)
                    + " s to the atoms, so the duration has to be longer. Increase the duration of the LightPulse."
                )

        """ Each photon of a split single photon pulse changes the internal state of the arm it kicks. We check that the photon momenta end in the internal state of the interferometer
        and find the first split pulse of each arm: The first photon needs the light direction of its first transition, absorption (g -> e) kicks along the light and stimulated emission
        (e -> g) against it. An arm whose first photon needs the opposite direction of the pulse starts with the second split pulse (index 1). """
        first_split_pulse = [0, 0]
        state_change_per_photon = light_pulse.type == "Single_Photon" and number_of_photons[pulse] > 1

        if state_change_per_photon:
            if str(light_pulse.direction).lower() == "up":
                pulse_direction = 1

            else:
                pulse_direction = -1

            starting_arms = 0
            for arm in range(len(arm_names)):
                if photons[arm] == 0:
                    continue

                state_before = internal_states[arm][pulse]
                state_after = internal_states[arm][pulse + 1]

                if abs(photons[arm]) % 2 == 1 and state_before == state_after:
                    raise ValueError(
                        "Interferometer " + name + ": Pulse " + str(pulse) + " gives the " + arm_names[arm] + " arm " + str(abs(photons[arm])) + " photon momenta in single photon transitions. "
                        + "With the finite speed of light, each photon changes the internal state, so an odd number changes it, but the " + arm_names[arm] + " arm stays in " + state_before + "."
                    )

                if abs(photons[arm]) % 2 == 0 and state_before != state_after:
                    raise ValueError(
                        "Interferometer " + name + ": Pulse " + str(pulse) + " gives the " + arm_names[arm] + " arm " + str(abs(photons[arm])) + " photon momenta in single photon transitions. "
                        + "With the finite speed of light, each photon changes the internal state, so an even number keeps it, but the " + arm_names[arm] + " arm goes from "
                        + state_before + " to " + state_after + "."
                    )

                if photons[arm] > 0:
                    kick = 1

                else:
                    kick = -1

                if state_before == "g":
                    required_direction = kick

                else:
                    required_direction = - kick

                if required_direction == pulse_direction:
                    starting_arms += 1

                else:
                    first_split_pulse[arm] = 1

            if starting_arms == 0:
                if pulse_direction == 1:
                    required_direction_name = "Down"

                else:
                    required_direction_name = "Up"

                raise ValueError(
                    "Interferometer " + name + ": Pulse " + str(pulse) + " is split into single photon pulses with alternating light directions, starting with "
                    + str(light_pulse.direction) + ", but the first photon of each arm needs light travelling " + required_direction_name.lower()
                    + ". The direction of the pulse is the light direction of its first photon, set the direction of its LightPulse to \"" + required_direction_name + "\"."
                )

        """ Number of split pulses: An arm that receives momentum takes one split pulse per photon momentum, from its first split pulse on. A pulse with at most one photon momentum per arm
        stays one pulse. """
        number_of_split_pulses = 1
        if number_of_photons[pulse] > 1:
            for arm in range(len(arm_names)):
                if photons[arm] != 0:
                    number_of_split_pulses = max(number_of_split_pulses, first_split_pulse[arm] + abs(photons[arm]))

        """ Light direction of each split pulse: +1 = up, -1 = down, 0 for two-photon pulses. The light of single photon pulses alternates, starting with the direction of the pulse. """
        split_directions = list[int]()
        for split_pulse in range(number_of_split_pulses):
            if light_pulse.type == "Single_Photon" and light_pulse.direction is not None:
                if light_pulse.direction.lower() == "up":
                    split_directions.append((-1) ** split_pulse)

                else:
                    split_directions.append(- (-1) ** split_pulse)

            else:
                split_directions.append(0)

        """ Now we append the split pulses. An arm that receives momentum in this pulse gets one photon momentum per split pulse, from its first split pulse on. """
        for split_pulse in range(number_of_split_pulses):
            if number_of_split_pulses == 1:
                split_momenta[0].append(momenta[0][pulse + 1])
                split_momenta[1].append(momenta[1][pulse + 1])
                split_internal_states[0].append(internal_states[0][pulse + 1])
                split_internal_states[1].append(internal_states[1][pulse + 1])
                split_pulses.append(light_pulse)

            else:
                for arm in range(len(arm_names)):
                    addressed = False
                    if photons[arm] != 0 and split_pulse >= first_split_pulse[arm] and split_pulse < first_split_pulse[arm] + abs(photons[arm]):
                        addressed = True

                    if addressed and photons[arm] > 0:
                        split_momenta[arm].append(split_momenta[arm][-1] + 1)

                    elif addressed:
                        split_momenta[arm].append(split_momenta[arm][-1] - 1)

                    else:
                        split_momenta[arm].append(split_momenta[arm][-1])

                    if state_change_per_photon and addressed:
                        if split_internal_states[arm][-1] == "g":
                            split_internal_states[arm].append("e")

                        else:
                            split_internal_states[arm].append("g")

                    else:
                        split_internal_states[arm].append(split_internal_states[arm][-1])

                if split_directions[split_pulse] == 1:
                    split_direction: str | None = "Up"

                elif split_directions[split_pulse] == -1:
                    split_direction = "Down"

                else:
                    split_direction = None

                split_pulses.append(
                    LightPulse(
                        type = light_pulse.type,
                        k_vector = light_pulse.k_vector,
                        direction = split_direction,
                        detuning = light_pulse.detuning,
                        duration = light_pulse.duration
                    )
                )

            """ The relaunch of the pulse acts on its last split pulse. The relaunch lists may end before the last pulse. """
            for arm in range(len(arm_names)):
                arm_relaunches = relaunches[arm]
                if split_pulse == number_of_split_pulses - 1 and arm_relaunches is not None and pulse < len(arm_relaunches):
                    split_relaunches[arm].append(arm_relaunches[pulse])

                else:
                    split_relaunches[arm].append(0)

        """ Time intervals: within the split sequence one duration (plus baseline / c if the light direction flips), then the rest of the original interval until the next pulse. """
        if pulse < number_of_pulses - 1:
            original_interval_length = Decimal(interferometer.time_intervals[pulse])

        elif number_of_pulses > 1:
            original_interval_length = Decimal(interferometer.time_intervals[-1])

        else:
            original_interval_length = Decimal(light_pulse.duration) + light_travel_time_baseline

        sequence_duration = Decimal(0)
        for split_pulse in range(number_of_split_pulses - 1):
            interval = Decimal(light_pulse.duration)
            if split_directions[split_pulse] != split_directions[split_pulse + 1]:
                interval += light_travel_time_baseline

            time_intervals.append(interval)
            original_interval_lengths.append(original_interval_length)
            sequence_duration += interval

        if pulse < number_of_pulses - 1:
            remaining_interval = original_interval_length - sequence_duration
            if remaining_interval <= 0:
                raise ValueError(
                    "Interferometer " + name + ": The " + str(number_of_split_pulses) + " split pulses of pulse " + str(pulse) + " (LMT) take " + str(sequence_duration)
                    + " s, but the interval to the next pulse is only " + str(original_interval_length) + " s."
                )

            time_intervals.append(remaining_interval)
            original_interval_lengths.append(original_interval_length)

    """ Relaunch lists only if the interferometer has them. """
    if relaunches[0] is None:
        upper_relaunches = None

    else:
        upper_relaunches = split_relaunches[0]

    if relaunches[1] is None:
        lower_relaunches = None

    else:
        lower_relaunches = split_relaunches[1]

    split_interferometer = Interferometer(
        name = name,
        time_intervals = time_intervals,
        upper_momentum = split_momenta[0],
        lower_momentum = split_momenta[1],
        upper_internal_state = split_internal_states[0],
        lower_internal_state = split_internal_states[1],
        pulses = split_pulses,
        nucleon_number = interferometer.nucleon_number,
        noise = interferometer.noise,
        clock_frequency = interferometer.clock_frequency,
        lower_laser_height = interferometer.lower_laser_height,
        baseline = interferometer.baseline,
        upper_relaunches = upper_relaunches,
        lower_relaunches = lower_relaunches
    )

    return split_interferometer, original_interval_lengths


# Numerical phase of an interferometer for the given initial conditions. Returns [propagation phase, separation phase, kick phase, upper trajectory, lower trajectory].
@accept_deprecated_gravity_model_names
@_with_phase_precision
def numerical_phases(
    # Interferometer geometry: pulse times, momentum transfers, internal states, light pulses (LightPulse: interaction type, k-vector, light direction, detuning), lasers and noise sources.
    interferometer: Interferometer,
    # Height of the atoms in m when the sequence starts (t = absolute_time_offset), before the first pulse reaches them.
    initial_height: Decimal | float | int,
    # Velocity of the atoms in m/s (positive upwards) when the sequence starts.
    initial_velocity: Decimal | float | int,
    # Model of the gravitational field: "homogeneous" or "constant gradient" (not case-sensitive), see gravitational_model. It enters the potential (propagation phase) and the trajectories.
    gravity_model: GravityModel = "homogeneous",
    # Model of the field for the trajectories only, if it differs from gravity_model. None means the same as gravity_model.
    # Example: gravity_model = "constant gradient" with trajectory_gravity_model = "homogeneous" evaluates the gradient along the unperturbed trajectories.
    trajectory_gravity_model: GravityModel | None = None,
    # Time after the last laser pulse until the detection, counted from the interaction of the later arm with the last pulse. Both arms end at this time, the earlier arm catches up.
    # If zero, the detection happens directly after the last pulse interacted with both arms.
    detection_time: Decimal | float | int = Decimal(0),
    # Start time of the sequence in s. All time-dependent effects (laser phase noise, mirror jitter, gravitational wave, GGN) and the carrier phase of the lasers
    # (zero at t = 0, see laser_carrier_phase) are evaluated at the absolute time.
    absolute_time_offset: Decimal | float | int = Decimal(0),
    # Random phases of the laser phase noise, one per line of the laser phase noise model (see laser_phase_noise_model). Only used if "Laser Phase" is in the noise list of the interferometer.
    # If None, the laser has no phase noise. For two-photon pulses, these are the random phases of laser 1 (the retro-reflected beam).
    random_phases_laser_noise: list | None = None,
    # Two-photon pulses: random phases of laser 2 (the direct beam), one per line of the same laser phase noise model. Both lasers are independent and follow the same PSD.
    # Needed for two-photon pulses with laser phase noise, if random_phases_laser_noise is given. Not used for single photon pulses.
    random_phases_laser_noise_2: list | None = None,
    # Random phases of the mirror jitter (vibrations of the retro-reflection mirror), one per line of the vibration spectrum (see create_displacement_noise_at_time).
    # Only used if "Mirror Jitter" is in the noise list, and only for two-photon pulses (single photon pulses do not use the mirror). If None, the mirror does not move.
    random_phases_mirror_jitter: list | None = None,
    # Additional global acceleration in m/s^2, e.g. the tides of the Sun and the Moon (see earth_moon_gravity_model). Positive values increase g. It enters the trajectories and the potential.
    add_gravity: Decimal | float | int | None = None,
    # Gravitational wave (GravWave object). It stretches the heights of the lasers and of the atoms as seen by the light, i.e. the light travel times. Only with the finite speed of light.
    # Single photon pulses carry its signal in the propagation phase (time in the excited state), two-photon pulses in the kick phase (delay of laser 2, see two_photon_height_above_mirror).
    gw: GravWave = zeroGW,
    # Gravitational acceleration in m/s^2 and vertical gravity gradient in 1/s^2 (the latter only for the model "constant gradient"). Default: standard gravity and the free-air gradient.
    g: Decimal | float | int = DEFAULT_G,
    gravity_gradient: Decimal | float | int = DEFAULT_GRAVITY_GRADIENT,
    # Finite speed of light (light travel times from the lasers to the atoms, LMT as one pulse per photon momentum) and Doppler tuning of the laser frequency of each pulse
    # (see doppler_shift_pulse), which also enters the kicks. Switching them off is mostly used for debugging and analytical comparisons.
    include_FSL_contribution: bool = True,
    include_Doppler_effect: bool = True,
    # Internal states (clock interferometry): the extra rest energy hbar clock_frequency of the excited state in the propagation phase and the carrier phase of the lasers
    # (see laser_carrier_phase). Required for single photon transitions with the finite speed of light.
    # NOTE: The larger mass m (1 + clock_mass_gain) of the excited state enters the kicks and the kinetic and potential energy of the propagation phase also without it.
    include_internal_state_changes: bool = False,
    # Test mass configuration (e.g. the tungsten masses of Stanford), see phase/gravitational_model/tungsten_masses.py. Needs tungsten_positions.
    test_mass: TestMass | None = None,
    # Heights of the test masses in m (a list or a single height). Needs test_mass.
    tungsten_positions: list | float | None = None,
    # True: The propagation phase contains only the potential of the test masses (and GGN), without the kinetic energy and the background field
    # (with internal states, the extra rest energy of the excited state remains). The trajectories still use the full field. Isolates the test mass contribution to the propagation phase.
    only_tungsten: bool = False,
    # Plot both trajectories after the calculation (matplotlib, blocks until the window is closed).
    print_trajectory: bool = False,
    # Gravity gradient noise (GGN_Noise_Model), added to the potential of the propagation phase, not to the trajectories. None means no GGN.
    GGN_noise: GGN_Noise_Model | None = None,
    # Height of the surface in m in the coordinates of the interferometer, for the GGN model "underground" (depth z_offset - z), see gravity_gradient_noise_potential.
    z_offset: float = 10.0,
    # Number of time steps of each free propagation between two pulses, see below.
    time_discretization: int = 1000
) -> list:

    """Numerical phase of an interferometer, given its geometry and the initial conditions of the atoms.

    Conventions: z points upwards, heights in m, times in s, velocities in m/s, phases in rad. The phase difference is always upper arm minus lower arm.
    Only designed for closed interferometers (see the module docstring). The lasers run continuously, and their carrier phase is zero at t = 0 (see laser_carrier_phase).

    The calculation goes pulse by pulse:
    0. With the finite speed of light, LMT pulses are split into one pulse per photon momentum (split_lmt_pulses).
    1. First pulse: light travel time to the atoms (FSL), kick velocities, imprinted laser phase and noise.
    2. Free propagation of both arms in time_discretization steps.
    3. Middle pulses (each arm separately, since the arms are at different heights) and the following free propagations.
    4. Last pulse, then the propagation of both arms until the detection (detection_time).
    5. Kick, separation and propagation phase from the stored trajectories and kick phases.

    Returns:
        list: [propagation phase, separation phase, kick phase, upper trajectory, lower trajectory].
            The phases are Decimal in rad. Each trajectory is a list of [height at the end of a step, length of the step, internal state during the step], starting at initial_height.
            The first entry is the state at the first pulse, after the light travel time (a step of zero length without the finite speed of light).

    Raises:
        AtomOutsideBaselineError (a ValueError): If an arm leaves the baseline between the lower laser (or the retro-reflection mirror) and the upper laser before the detection.
            With the finite speed of light, the light then cannot reach the atom at the next pulse (photon_atom_interaction_time). With and without it, the trajectories are checked.
        ValueError: If the input is inconsistent, e.g. different k-vectors per pulse, an unknown noise source, a negative detection time or single photon pulses
            with the finite speed of light that do not fit the internal states (see validate_single_photon_pulses_with_fsl).
    """

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # ~~~ Inputs as Decimal, validation ~~~
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    initial_height = Decimal(initial_height)
    initial_velocity = Decimal(initial_velocity)

    # Laser geometry of the interferometer: the lower laser (or retro-reflection mirror) and the upper laser one baseline above it.
    lower_laser_height = Decimal(interferometer.lower_laser_height)
    upper_laser_height = interferometer.upper_laser_height
    detection_time = Decimal(detection_time)
    if detection_time < 0:
        raise ValueError(f"The detection time is the propagation after the last pulse and cannot be negative (given: {detection_time}).")
    absolute_time_offset = Decimal(absolute_time_offset)
    g = Decimal(g)
    gravity_gradient = Decimal(gravity_gradient)

    # The trajectories use the field of the potential, unless they have their own model.
    if trajectory_gravity_model is None:
        trajectory_gravity_model = gravity_model

    """ Effective k-vector of the pulses: k for single photon pulses, k_eff = k_1 + k_2 for two-photon pulses (counter-propagating beams, k_1 retro-reflected, k_2 direct).
    The momentum lists count photon momenta hbar k_eff, and the code below uses one k-vector for all pulses. Hence all pulses need the same effective k-vector,
    and all two-photon pulses the same beams [k_1, k_2]. Different k-vectors per pulse (e.g. a Bloch lattice at another wavelength) are not supported yet.
    Note (previous version): The Interferometer had one k_vector for all pulses. """
    k_effective = interferometer.pulses[0].effective_k_vector()
    two_photon_beams_found = False
    for index in range(len(interferometer.pulses)):
        light_pulse = interferometer.pulses[index]
        if light_pulse.effective_k_vector() != k_effective:
            raise ValueError(
                "All pulses need the same effective k-vector, but pulse " + str(index) + " has " + str(light_pulse.effective_k_vector()) + " 1/m and pulse 0 has "
                + str(k_effective) + " 1/m. Different k-vectors per pulse are not supported yet."
            )

        if isinstance(light_pulse.k_vector, list):
            if not two_photon_beams_found:
                k_vector_1 = Decimal(light_pulse.k_vector[0])
                k_vector_2 = Decimal(light_pulse.k_vector[1])
                two_photon_beams_found = True

            elif Decimal(light_pulse.k_vector[0]) != k_vector_1 or Decimal(light_pulse.k_vector[1]) != k_vector_2:
                raise ValueError(
                    "All two-photon pulses need the same beams [k_1, k_2], but pulse " + str(index) + " has [" + str(light_pulse.k_vector[0]) + ", " + str(light_pulse.k_vector[1])
                    + "] 1/m and the first two-photon pulse [" + str(k_vector_1) + ", " + str(k_vector_2) + "] 1/m. Different k-vectors per pulse are not supported yet."
                )

        elif light_pulse.number_of_photons() == 2:
            """ LightPulse checks this at the construction. Here we catch a k_vector that was changed afterwards. """
            raise ValueError(
                "Pulse " + str(index) + " is a " + light_pulse.type + " pulse and needs the k-vectors of both beams, k_vector = [k_1, k_2] with k_eff = k_1 + k_2 (given: "
                + str(light_pulse.k_vector) + ")."
            )

    """ LMT as a sequence of light pulses: With the finite speed of light, every pulse that gives an arm more than one photon momentum is split into one pulse per photon momentum
    (see split_lmt_pulses), s.t. each photon is traced from its laser to the atoms. Without the finite speed of light, the photon momenta of a pulse are imprinted in a single instant.
    We validate the single photon pulses before, s.t. the error messages refer to the pulses of the given interferometer. From here on, interferometer has the split pulses.
    Note (previous version): With the finite speed of light, LMT was imprinted in a single instant as well. Of the N photon momenta of a single photon pulse, only the one that changes
    the internal state carried the light travel time, the other N - 1 were LMT pairs. The gravitational wave response of the single photon gradiometer was therefore only 1 / N of the analytical one. """
    if include_FSL_contribution:
        validate_single_photon_pulses_with_fsl(
            interferometer = interferometer,
            k_effective = k_effective,
            include_internal_state_changes = include_internal_state_changes
        )

        interferometer, original_interval_lengths = split_lmt_pulses(interferometer = interferometer)

    else:
        original_interval_lengths = list[Decimal]()
        for index in range(len(interferometer.time_intervals)):
            original_interval_lengths.append(Decimal(interferometer.time_intervals[index]))

    # Lengths of the free propagation intervals between the pulses (P - 1 intervals for P pulses).
    interval_length_num = [Decimal(item) for item in interferometer.time_intervals]

    """ Number of time segments for each path of free propagation (argument time_discretization).
    Example: T = 1s, then each time step in the free propagation is 1ms, if time_discretization = 1000.
    The trajectories are exact in a homogeneous field and second order in the time step otherwise (with a gradient or test masses; velocity Verlet, see atom_step).
    The propagation phase integrates the Lagrangian along each step (see action_per_mass), but along these trajectories, so it inherits their second order error.
    The error is small: 1000 steps resolve the gravity gradient term to ~2e-12 or better (relative; 5e-10 rad of 283 rad for a Mach-Zehnder interferometer with T = 1 s
    and v0 = 0 in the Earth's gradient). In this example, the kick and the propagation phase are each off by 4e-5 rad (the errors cancel in their sum), the separation phase
    by 5e-10 rad. The signal of a test mass is resolved to ~1e-9 (relative), with an error that does not decrease regularly with the time step.
    Note (previous version): With the first order trajectories (semi-implicit Euler), 1000 steps resolved the gravity gradient term to ~2e-9; in the example above,
    the separation phase was off by 0.49 rad and the kick and propagation phase each by 0.24 rad.
    Each interval of the given interferometer has time_discretization steps. An interval of a split LMT sequence gets its share of the steps of the original interval it belongs to,
    at least one: The 1 us between two split pulses get one step, the rest of a 1 s interval keeps its 1000 steps. Each step is then about as long as without the split pulses. """
    steps_per_interval = list[int]()
    for index in range(len(interval_length_num)):
        if interval_length_num[index] == original_interval_lengths[index]:
            steps_per_interval.append(time_discretization)

        else:
            steps_per_interval.append(max(1, math.ceil(time_discretization * interval_length_num[index] / original_interval_lengths[index])))

    """ Local copies of the interferometer properties (with the finite speed of light, those of the split sequence). The lists of momenta (in units of hbar k_eff)
    and internal states ("g" or "e") have one entry per free propagation and one before the first pulse, i.e. P + 1 entries for P pulses. Index i is the state before pulse i. """
    momentum_quanta_upper_path = interferometer.upper_momentum
    momentum_quanta_lower_path = interferometer.lower_momentum
    internal_state_upper_path = interferometer.upper_internal_state
    internal_state_lower_path = interferometer.lower_internal_state
    nucleon_number = interferometer.nucleon_number
    noise_list = interferometer.noise
    clock_freq = interferometer.clock_frequency
    upper_relaunches = interferometer.upper_relaunches
    lower_relaunches = interferometer.lower_relaunches

    """ Local copies of the properties of the light pulses, one entry per pulse:
    the detuning, the light geometry of the pulse ("Single_Photon", or "Two_Photon" for Bragg and Raman pulses: laser 1 retro-reflected by the mirror, laser 2 the direct beam)
    and the propagation direction of the light ("up" or "down") of single photon pulses (None for two-photon pulses and for single photon pulses without direction).
    Note (previous version): The Interferometer held these lists itself (detunings, interaction_type, single_photon_laser_direction). """
    pulse_detunings = list[int | float | Decimal]()
    interaction_type = list[str]()
    laser_direction = list[str | None]()
    for index in range(len(interferometer.pulses)):
        light_pulse = interferometer.pulses[index]
        pulse_detunings.append(light_pulse.detuning)

        if light_pulse.number_of_photons() == 2:
            interaction_type.append("Two_Photon")

        else:
            interaction_type.append("Single_Photon")

        if light_pulse.direction is None:
            laser_direction.append(None)

        else:
            laser_direction.append(light_pulse.direction.lower())

    hbar = spc.hbar  # Planck's constant over 2 pi in SI units.
    hbar_over_m = Decimal(hbar / (nucleon_number * spc.proton_mass))  # hbar/m in SI units. The atomic mass is approximated by nucleon_number proton masses.
    recoil_frequency = Decimal(hbar_over_m * k_effective ** 2 / 2)  # Recoil frequency hbar k_eff^2 / (2 m) in rad/s, enters the Doppler correction of the kicks of two-photon pulses.

    """ Including noise sources:
    Noise list convention includes "Mirror Jitter" and "Laser Phase"; fluctuations of the gravitational field are included via GGN_noise.
    So an example noise list would be ["Mirror Jitter"] if we want to include the mirror jitter, but not laser phase noise.
    If the noise list is empty, no noise is included. """
    mirror_jitter_bool = False
    laser_phase_noise_bool = False

    if noise_list is not None:
        unknown_noise_sources = set(noise_list) - {"Mirror Jitter", "Laser Phase"}
        if unknown_noise_sources:
            raise ValueError(
                f"Unknown noise source(s) {sorted(unknown_noise_sources)}. The noise list knows 'Mirror Jitter' and 'Laser Phase'; fluctuations of the gravitational field are included via GGN_noise."
            )

        if "Mirror Jitter" in noise_list:
            mirror_jitter_bool = True

        if "Laser Phase" in noise_list:
            laser_phase_noise_bool = True

    """ Two-photon pulses absorb from laser 1 and emit into laser 2, two independent lasers (see laser_phase_noise_kick). With laser phase noise, both lasers need their random phases.
    Note (previous version): Two-photon pulses took the noise of a single laser (random_phases_laser_noise) at the emission time of laser 1. """
    if laser_phase_noise_bool and "Two_Photon" in interaction_type and random_phases_laser_noise is not None and random_phases_laser_noise_2 is None:
        raise ValueError(
            "Interferometer " + interferometer.name + ": Two-photon pulses with laser phase noise need the random phases of both lasers "
            + "(random_phases_laser_noise and random_phases_laser_noise_2)."
        )

    """ The random phases belong to the lines of the noise models: one phase per line, see set_white_phase_noise and set_white_mirror_jitter.
    The number of lines is read from the modules at every call, since the setters replace the lists. Random phases of a noise source that is not in the noise list are ignored. """
    random_noise_phases = (
        ("Laser Phase", "random_phases_laser_noise", random_phases_laser_noise, laser_phase_noise_bool, len(laser_phase_noise_model.frequencies_and_noise), "set_white_phase_noise"),
        ("Laser Phase", "random_phases_laser_noise_2", random_phases_laser_noise_2, laser_phase_noise_bool, len(laser_phase_noise_model.frequencies_and_noise), "set_white_phase_noise"),
        ("Mirror Jitter", "random_phases_mirror_jitter", random_phases_mirror_jitter, mirror_jitter_bool, len(gravitational_model.frequencies_and_amplitudes), "set_white_mirror_jitter"),
    )
    for noise_source, argument, random_phases, noise_included, number_of_lines, setter in random_noise_phases:
        if random_phases is None:
            continue

        if not noise_included:
            warnings.warn(f"{argument} is ignored: {noise_source!r} is not in the noise list of the interferometer {interferometer.name}.", stacklevel = 2)

        elif len(random_phases) != number_of_lines:
            raise ValueError(
                f"{argument} needs one random phase per line of the noise model, i.e. {number_of_lines} (see {setter}), but has {len(random_phases)}."
            )

    """ Adding a global acceleration, i.e. from the Earth-Sun-Moon system, if needed.
    This acceleration is assumed to be constant on the time scale of the interferometer and spatially universal on the length scale of the interferometer.

    If no values are given, the additional acceleration is set to zero. """
    if add_gravity is None:
        add_acceleration = Decimal(0)
    else:
        add_acceleration = Decimal(add_gravity)

    """ The clock_mass_gain is the relative increase of the atomic rest mass in the excited state, hbar clock_frequency / (m c^2) (dimensionless). """
    clock_mass_gain = Decimal(clock_freq) * hbar_over_m * Decimal(c) ** -2

    """ Momentum transfer of each pulse to each arm, in units of hbar k_eff: difference of the momenta after and before the pulse,
    multiplied by (1 + detuning) of the pulse (the relative detuning changes the photon momentum). One entry per pulse.
    First for the upper path. """
    trans_momentum_upper_path = list[Decimal]()
    for index in range(len(momentum_quanta_upper_path) - 1):
        if (
            momentum_quanta_upper_path[index + 1] - momentum_quanta_upper_path[index]
            == 0
        ):
            """ If no momentum is transferred, we append a zero."""
            trans_momentum_upper_path.append(Decimal(0))

        else:
            """If momentum is transferred, we need to multiply it by the (dimensionless) detuning factor. """
            trans_momentum_upper_path.append(
                Decimal(
                    (momentum_quanta_upper_path[index + 1] - momentum_quanta_upper_path[index]) * (1 + pulse_detunings[index])
                )
            )

    """ And then for the lower path. """
    trans_momentum_lower_path = list[Decimal]()
    for index in range(len(momentum_quanta_lower_path) - 1):
        if (
            momentum_quanta_lower_path[index + 1] - momentum_quanta_lower_path[index]
            == 0
        ):
            """ If no momentum is transferred, we append a zero."""
            trans_momentum_lower_path.append(Decimal(0))

        else:
            """If momentum is transferred, we need to multiply it by the (dimensionless) detuning factor. """
            trans_momentum_lower_path.append(
                Decimal(
                    (momentum_quanta_lower_path[index + 1] - momentum_quanta_lower_path[index]) * (1 + pulse_detunings[index])
                )
            )

    """ Laser detuning:
    Note that we have included the pulse detunings into the trans_momentum lists above. The detunings are therefore included via the momentum transfer via these lists.  """

    """ One laser frequency per pulse.
    A pulse is emitted by one laser with one frequency, which all arms and both ensembles of a gradiometer share. With the Doppler effect, the laser frequency of pulse i is tuned to the
    reference velocity v_i = v_0 - g t_i of the launched atoms at the nominal pulse time t_i (time_intervals from the start of the sequence), in the homogeneous field g (plus add_gravity),
    without the recoils and plus the relaunches of the earlier pulses (mean of both arms). Between consecutive pulses, v_i changes by g T, i.e. the frequency by k g T (chirp).
    v_i only depends on the launch velocity and the pulse times, not on the launch height, s.t. both ensembles of a gradiometer get the same frequency. The Doppler parameter of pulse i is v_i / c,
    see doppler_and_mass_corrected_kick_velocity, single_photon_temporal_kick_phase and the temporal kick phase of two-photon pulses. Without the Doppler effect, v_i = 0.
    Note (previous version): The laser was tuned to the velocity of each arm at its own interaction, i.e. each arm and each ensemble had its own laser frequency for the same pulse.
    In a single photon gradiometer with the finite speed of light, this gave a spurious phase of 2 Q k L g^2 T^2 / c^2. """
    reference_g = model_g(
        h = Decimal(0),
        model = "homogeneous",
        absolute_time = Decimal(0),
        additional_global_acceleration = add_acceleration,
        g = g
    )

    reference_velocity_pulse = list[Decimal]()
    relaunch_velocity = Decimal(0)
    nominal_pulse_time = Decimal(0)
    for index in range(len(interaction_type)):
        if index > 0:
            """ Relaunch at the previous pulse, mean of both arms. The relaunch at the last pulse is never needed (the relaunch lists may end before it). """
            relaunch_sum = Decimal(0)
            if upper_relaunches is not None:
                relaunch_sum += Decimal(upper_relaunches[index - 1])

            if lower_relaunches is not None:
                relaunch_sum += Decimal(lower_relaunches[index - 1])

            relaunch_velocity += relaunch_sum / 2

            """ Nominal time of this pulse: the sum of the time intervals before it. """
            nominal_pulse_time += interval_length_num[index - 1]

        reference_velocity = initial_velocity - reference_g * nominal_pulse_time + relaunch_velocity

        if include_Doppler_effect:
            reference_velocity_pulse.append(reference_velocity)

        else:
            reference_velocity_pulse.append(Decimal(0))

    doppler_shift_pulse = list[Decimal]()
    for index in range(len(reference_velocity_pulse)):
        doppler_shift_pulse.append(reference_velocity_pulse[index] / c)

    """ Velocity kick per unit momentum transfer (hbar k_eff): hbar / m (k_eff (1 - v^2 / (2 c^2)) + recoil_frequency v / c^2), divided by (1 + clock_mass_gain) for an atom in the excited state.
    Included effects: First and second order Doppler shift and the clock mass gain. Higher order relativistic corrections are not included.
    Without the Doppler effect (include_Doppler_effect = False), v = 0, i.e. the kick is hbar k_eff / m (in the ground state).
    Used for the spatial kick phase of two-photon pulses, single photon pulses use single_photon_spatial_kick_phase and single_photon_kick_velocity. """

    def doppler_and_mass_corrected_kick_velocity(
        vel: Decimal,  # Velocity the laser frequency of the pulse is tuned to (reference_velocity_pulse), the same for both arms and both ensembles.
        internal_state: str,  # Internal state of the atom before the interaction to know its mass for the kick velocity.
    ) -> Decimal:

        if not include_Doppler_effect:
            vel = Decimal(0)

        if internal_state == "g":
            return (k_effective * (1 - Decimal(vel ** 2 / (2 * c ** 2))) + recoil_frequency * Decimal(vel / (c ** 2))) * hbar_over_m

        elif internal_state == "e":
            return (k_effective * (1 - Decimal(vel ** 2 / (2 * c ** 2))) + recoil_frequency * Decimal(vel / (c ** 2))) * hbar_over_m / (1 + clock_mass_gain)

        else:
            raise ValueError("Typo internal state.")

    def direction_sign(pulse: int) -> int:

        """ +1 for light travelling up, -1 for light travelling down. Two-photon pulses and single photon pulses without direction (only allowed without the finite speed of light) count as +1. """
        return -1 if interaction_type[pulse] == "Single_Photon" and laser_direction[pulse] == "down" else 1

    def mirror_reflection_time(emission_time: Decimal) -> Decimal:

        """ Time at which laser 1 of a two-photon pulse, emitted by the upper laser at emission_time, is reflected at the retro-reflection mirror. The mirror displacement enters at this time.
        It is the same for both arms and for all ensembles driven by the pulse, s.t. a common mirror displacement cancels in a gradiometer (up to the different k-vectors of the arms).
        With the interaction time instead, it would differ by the travel time of the light between the atoms (Delta z / c). The GW strain of the baseline is neglected here.
        Note (previous version): The mirror displacement was taken at the interaction time of each arm. """
        if include_FSL_contribution:
            return emission_time + (upper_laser_height - lower_laser_height) / c

        else:
            return emission_time

    def emission_time_of_laser_2(
        emission_time: Decimal,  # Emission time of the pulse (laser 1).
        travel_time_laser_1: Decimal,  # Photon travel time of laser 1 from the emission via the mirror to the interaction. Zero without the finite speed of light.
        interaction_height: Decimal,  # Height of the atom at the interaction.
    ) -> Decimal:

        """ Emission time of laser 2 (direct beam from the upper laser) of a two-photon pulse: later than laser 1, s.t. both meet at the atom (as in the temporal kick phase),
        t_2 = t_1 + 2 (z_atom - z_mirror) / c. It depends on the height of the atom. The GW strain of the laser height is neglected here. """
        if include_FSL_contribution:
            return emission_time + travel_time_laser_1 - (upper_laser_height - interaction_height) / c

        else:
            return emission_time

    def laser_phase_noise_kick(
        pulse: int,  # Index of the laser pulse (negative indices count from the last pulse).
        momentum_transfer: Decimal,  # Momentum transfer of the pulse to the arm in units of hbar k_eff.
        emission_time: Decimal,  # Emission time of the pulse (laser 1 for two-photon pulses).
        travel_time_laser_1: Decimal,  # Photon travel time from the emission to the interaction (two-photon pulses: laser 1 via the mirror). Zero without the finite speed of light.
        interaction_height: Decimal,  # Height of the atom at the interaction.
    ) -> Decimal:

        """ Laser phase noise imprinted on one arm by a pulse. The light carries the laser phase of its emission time.
        Single photon pulses: s p phi_1(t_emission) with the light direction s, see direction_sign.
        Two-photon pulses: Absorption from laser 1 (retro-reflected beam) and stimulated emission into laser 2 (direct beam), i.e. p (phi_1(t_1) - phi_2(t_2)) with independent noise of both lasers.
        Laser 1 is emitted at the emission time of the pulse, laser 2 at emission_time_of_laser_2. This time depends on the height of the atom, hence the noise of laser 2 does not cancel
        in a two-photon gradiometer.
        Note (previous version): Two-photon pulses imprinted p phi(t_1) of a single laser at the emission time of laser 1, the later emission of laser 2 was neglected.
        NOTE: Without the finite speed of light, the LMT pairs of a single photon pulse imprint s p_pair phi(t_emission) as well, as if all photon momenta came from the laser of the pulse.
        With one phase noise for both lasers, a pair (absorption from one laser, stimulated emission into the other one) would imprint none, as the split pulses with the finite speed of light
        do up to their time differences. The closing pulse of an MZI with an even number of photon momenta comes from the other laser (see mach_zehnder), s.t. its noise enters with the
        opposite sign without the finite speed of light. """
        noise_laser_1 = phase_noise(
            phase_noise_model_phases = random_phases_laser_noise,
            time = emission_time
        )

        if interaction_type[pulse] == "Two_Photon":
            emission_time_laser_2 = emission_time_of_laser_2(
                emission_time = emission_time,
                travel_time_laser_1 = travel_time_laser_1,
                interaction_height = interaction_height
            )
            noise_laser_2 = phase_noise(
                phase_noise_model_phases = random_phases_laser_noise_2,
                time = emission_time_laser_2
            )

            return momentum_transfer * (noise_laser_1 - noise_laser_2)

        else:
            return direction_sign(pulse = pulse) * momentum_transfer * noise_laser_1

    def laser_carrier_phase(
        arm: str,  # "upper" or "lower"
        pulse: int,  # Index of the laser pulse (negative indices count from the last pulse).
        emission_time: Decimal,  # Emission time of the pulse (laser 1 for two-photon pulses).
    ) -> Decimal:

        """ Laser phase of the carrier that the light of a pulse carries from its emission to the arm (without noise, see laser_phase_noise_kick).
        The lasers run continuously: The carrier with the frequency w has the phase - w t at the time t, zero at t = 0. The frequency is the one of the light of the pulse, w = k c for
        single photon pulses and the difference w_1 - w_2 = (k_1 - k_2) c of both beams for two-photon pulses. Both lasers of a single photon interferometer share the carrier phase
        (e.g. phase locked lasers). The Doppler tuning of the pulse (doppler_shift_pulse) and the detuning are offsets of the frequency, which start with zero phase at each emission, as for
        a frequency that is set anew for every pulse. A phase continuous chirp of the Doppler tuning would instead cancel the gravity signal - k g T^2, as in a chirped gravimeter.
        Only the photon that changes the internal state carries the carrier phase: s p_1 (- w t_emission) for a single photon pulse (see single_photon_spatial_kick_phase),
        p (- (w_1 - w_2) t_emission) for a Raman pulse (absorption from laser 1, stimulated emission into laser 2 for p > 0, see laser_phase_noise_kick).
        The momentum transfer only enters with its sign, since each photon carries the phase of its laser once, also with a detuning. An LMT pair absorbs from one laser and emits into
        the other one, so its carrier phases cancel. With the finite speed of light, every photon changes the internal state (see split_lmt_pulses).
        The carrier phase is the counterpart of the internal energy hbar w_0 of the excited state (w_0 = clock_frequency) in the propagation phase (see action_per_mass): For w = w_0,
        both cancel for any timing of the pulses, also in an open interferometer (T_1 != T_2). Without include_internal_state_changes, the propagation phase leaves out the internal energy
        (rotating frame), and so does the laser phase here.
        A Raman pulse with the beams [k / 2, k / 2] has w_1 = w_2 and is therefore off resonance by w_0: An open Raman interferometer keeps w_0 (T_2 - T_1). A resonant pair needs
        k_1 - k_2 = w_0 / c. PHASE as a whole is only designed for closed interferometers, though (see the module docstring).
        Note (previous version): The laser phase at the emission was set to zero for every pulse. An interferometer whose emission times, counted + for absorption and - for
        stimulated emission, did not add up to the same on both arms kept the internal phase of the excited state: A clock MZI with the pulse separations T_1 and T_2 got w_0 (T_2 - T_1)
        (4e4 rad for 1 us), with and without the finite speed of light. """

        if not include_internal_state_changes:
            return Decimal(0)

        pulse_number = pulse % len(interaction_type)

        if arm == "upper":
            momentum_transfer = trans_momentum_upper_path[pulse_number]
            internal_states = internal_state_upper_path

        else:
            momentum_transfer = trans_momentum_lower_path[pulse_number]
            internal_states = internal_state_lower_path

        """ Only a change of the internal state carries the carrier phase. """
        if momentum_transfer == 0 or internal_states[pulse_number] == internal_states[pulse_number + 1]:
            return Decimal(0)

        if momentum_transfer > 0:
            kick_sign = 1

        else:
            kick_sign = -1

        if interaction_type[pulse_number] == "Two_Photon":
            """ Raman pulse: p (phi_1 - phi_2) with the carrier phases phi_i = - w_i t of both beams at the emission of laser 1. The later emission of laser 2 (with the finite speed of light)
            is in the temporal kick phase, which lets laser 2 evolve with w_2 from the emission of laser 1 to its own emission. """
            return - kick_sign * (k_vector_1 - k_vector_2) * c * emission_time

        else:
            """ Single photon pulse: Absorption (s p_1 > 0) imprints + phi, stimulated emission (s p_1 < 0) imprints - phi, with phi = - w t_emission. """
            return - direction_sign(pulse = pulse_number) * kick_sign * k_effective * c * emission_time

    def laser_reference_height(pulse: int) -> Decimal:

        """ Height the laser phase of the pulse refers to: The light carries the phase of the laser that emits it, i.e. the spatial kick phase is k (z - z_reference).
        Light travelling down refers to the upper laser. Light travelling up refers to the lower laser, for two-photon pulses to the retro-reflection mirror.
        With k measured from the origin z = 0 instead, the phase would depend on the choice of the origin as soon as k changes from pulse to pulse (Doppler tuning). """
        return upper_laser_height if direction_sign(pulse = pulse) == -1 else lower_laser_height

    def two_photon_height_above_mirror(
        travel_time_laser_1: Decimal,  # Photon travel time of laser 1 from the emission via the mirror to the interaction. Not used without the finite speed of light.
        interaction_height: Decimal,  # Height of the atom at the interaction.
        emission_time: Decimal,  # Emission time of the pulse (laser 1).
    ) -> Decimal:

        """ Height of the atom above the retro-reflection mirror as the light of a two-photon pulse measures it, i.e. the height z - z_mirror of its spatial kick phase p k (z - z_mirror).
        Both beams have to meet at the atom: Laser 1 takes the long way via the mirror (travel time t_1), laser 2 the direct way from the upper laser (travel time t_2).
        With the baseline B between the upper laser and the mirror, laser 1 measures the height as c t_1 - B and laser 2 as B - c t_2. The spatial kick phase is
        p (k_1 (c t_1 - B) + k_2 (B - c t_2)), so the height is the mean of both, weighted with the wave numbers.
        Together with the temporal kick phase - p (k_1 - k_2) c t_1, this is p k_2 c (t_1 - t_2) (up to the constant p (k_1 - k_2) B, which cancels in a closed interferometer):
        Laser 2 is emitted later than laser 1 by the delay t_1 - t_2 = 2 (z - z_mirror) / c, during which its phase evolves with w_2 (see emission_time_of_laser_2).
        The imprinted phase is the phase of each laser at its own emission, as for single photon pulses.
        A gravitational wave stretches all heights as seen by the light, so both travel times grow by (1 + h / 2): t_1 is the travel time of the photon search
        (with the stretched heights), and t_2 = (z_upper - z) (1 + h(t_emission) / 2) / c with the strain at the emission of the pulse, as for the stretched heights of the photon search.
        B is the baseline without the wave.
        This is the gravitational wave signal of two-photon pulses: The atom gives the photon energy back at once and keeps only hbar (w_1 - w_2), so the propagation phase carries
        only the part of the signal with k_1 - k_2 (the kinetic energy for Bragg pulses, about 1e-5 for a 6.8 GHz Raman transition). The rest is the phase of laser 2
        at its later emission. For single photon pulses it is the other way around: The atom keeps the photon energy until the next pulse, and the signal is in the propagation phase.
        For k_1 != k_2 (Raman), the atom is excited when laser 1 arrives, after the way via the mirror: A single interferometer also responds with p (k_1 - k_2) B h / 2 per pulse
        (propagation phase), which cancels in a gradiometer.
        Without a gravitational wave, c t_1 - B and B - c t_2 equal z - z_mirror up to the precision of the photon search. Without the finite speed of light, the light reaches the atom
        at the emission, and the height is z - z_mirror.
        Note (previous version): The spatial kick phase used the height z - z_mirror without the gravitational wave. Only the temporal kick phase - p (k_1 - k_2) c t_1 saw the wave,
        s.t. Bragg and Raman interferometers responded with 1e-11 of the signal 2 k_eff h L sin^2(w T / 2) of a gradiometer with the baseline L.
        Note (previous version): The height was c (t_1 - t_2) / 2 for both beams. The temporal kick phase then cancelled the response p (k_1 - k_2) B h / 2 of the propagation phase
        of a single Raman interferometer. """
        if include_FSL_contribution:
            baseline = upper_laser_height - lower_laser_height
            stretch = Decimal(1) + GW_strain(gw = gw, time = emission_time) / 2
            travel_time_laser_2 = (upper_laser_height - interaction_height) * stretch / c
            height_seen_by_laser_1 = c * travel_time_laser_1 - baseline
            height_seen_by_laser_2 = baseline - c * travel_time_laser_2

            return (k_vector_1 * height_seen_by_laser_1 + k_vector_2 * height_seen_by_laser_2) / (k_vector_1 + k_vector_2)

        else:
            return interaction_height - lower_laser_height

    def photon_wave_number(pulse: int) -> Decimal:

        """ Wave number k_i = w_i / c of the light of single photon pulse i. Its frequency w_i = k c (1 + s v_i / c) is tuned to the reference velocity v_i of the pulse (doppler_shift_pulse),
        s is the light direction (+1 = up, -1 = down). Without the Doppler effect, k_i = k. """
        return k_effective * (1 + direction_sign(pulse = pulse) * doppler_shift_pulse[pulse])

    def single_photon_momentum_transfer(
        arm: str,  # "upper" or "lower"
        pulse: int,  # Index of the laser pulse (negative indices count from the last pulse).
    ) -> tuple[Decimal, Decimal]:

        """ Splits the momentum transfer of a single photon pulse to the arm (units of hbar k, with the detuning factor) into (state changing photon, LMT pairs).
        Only the one photon that changes the internal state is a single photon transition. Further photon momenta of the pulse (LMT in a single instant) are LMT pairs of counter-propagating
        photons, see validate_single_photon_pulses_with_fsl. Without internal state change, all photon momenta are LMT pairs.
        With the finite speed of light, each photon is a pulse of its own (split_lmt_pulses) and changes the internal state, so there are no LMT pairs. """

        pulse = pulse % len(interaction_type)

        if arm == "upper":
            trans_momentum = trans_momentum_upper_path[pulse]
            momentum_quanta = momentum_quanta_upper_path
            internal_states = internal_state_upper_path

        else:
            trans_momentum = trans_momentum_lower_path[pulse]
            momentum_quanta = momentum_quanta_lower_path
            internal_states = internal_state_lower_path

        photon_number = abs(momentum_quanta[pulse + 1] - momentum_quanta[pulse])

        if photon_number == 0 or internal_states[pulse] == internal_states[pulse + 1]:
            return Decimal(0), trans_momentum

        state_changing_photon = trans_momentum / photon_number

        return state_changing_photon, trans_momentum - state_changing_photon

    def single_photon_spatial_kick_phase(
        arm: str,  # "upper" or "lower"
        pulse: int,  # Index of the laser pulse (negative indices count from the last pulse).
        interaction_height: Decimal,  # Height of the atom at the interaction.
    ) -> Decimal:

        """ Spatial part of the laser phase imprinted by a single photon pulse. The light travelling in the direction s (+1 = up, -1 = down) has the phase s k_i (z - z_laser) - w_i (t - t_emission),
        with the wave number k_i = w_i / c of the light (photon_wave_number). The atom picks up +phase for absorption (g -> e) and -phase for stimulated emission (e -> g), and absorption kicks the atom
        along the light. The photon that changes the internal state, with the momentum p_1 (units of hbar k, + for a kick up), therefore imprints p_1 k_i (z - z_laser) - s p_1 w_i (t - t_emission).
        The temporal part is single_photon_temporal_kick_phase. The LMT pairs (p_pair, see single_photon_momentum_transfer) imprint p_pair k (z - z_middle): A pair absorbs from one laser and emits
        into the other one, i.e. s k (z - z_1) + s k (z - z_2) for a kick of 2 s photon momenta. Per photon momentum, this refers to the middle z_middle between both lasers, for both light directions.
        In a pair of counter-propagating photons, the first order Doppler shifts of both photons cancel. The phase is the one of the light: It does not depend on the mass of the atom
        (see single_photon_kick_velocity).
        Note (previous version): The LMT pairs referred to the laser of the pulse, p_pair k (z - z_laser). A closing pulse from the other laser (an MZI with an even number of photon momenta
        per pulse, see mach_zehnder) then added n k baseline to the phase without the finite speed of light.
        Note (previous version): The spatial part used the kick velocity per unit momentum transfer, i.e. k (1 - v^2 / (2 c^2)) + recoil_frequency v / c^2, divided by (1 + clock_mass_gain)
        in the excited state, for all photon momenta. With the finite speed of light, it did not cancel the temporal part, which used k_i:
        A single photon gradiometer kept a spurious kick phase, - W without the Doppler effect and -/+ 3 U - W with it (light up / down; W = U v_rec / (g T), U = Q k L g^2 T^2 / c^2),
        and a single clock MZI measured g (1 + 2 x) instead of g (1 - x) with the Doppler effect (x = s (g T - v_0) / c). """

        state_changing_photon, lmt_pairs = single_photon_momentum_transfer(
            arm = arm,
            pulse = pulse
        )

        """ The state changing photon has the wave number k_i and refers to the laser of the pulse, the LMT pairs have the wave number k and refer to the middle between both lasers. """
        state_changing_photon_phase = state_changing_photon * photon_wave_number(pulse = pulse) * (interaction_height - laser_reference_height(pulse = pulse))
        lmt_pairs_phase = lmt_pairs * k_effective * (interaction_height - (lower_laser_height + upper_laser_height) / 2)

        return state_changing_photon_phase + lmt_pairs_phase

    def single_photon_temporal_kick_phase(
        arm: str,  # "upper" or "lower"
        pulse: int,  # Index of the laser pulse (negative indices count from the last pulse).
        interaction_height: Decimal,  # Height of the atom at the interaction, as in the spatial kick phase.
    ) -> Decimal:

        """ Temporal part - s p_1 w_i (t - t_emission) of the laser phase imprinted by the photon that changes the internal state (see single_photon_spatial_kick_phase), with w_i = k_i c.
        The time since the emission of the pulse is the photon travel time s (z - z_laser) / c from the laser to the interaction height z, taken from the same height as the spatial part.
        Both parts therefore cancel: The imprinted phase is the phase of the laser at the emission, - w t_emission of the carrier (see laser_carrier_phase), which does not depend on
        the trajectory of the arm. The signal comes from the different times both arms spend in the excited state (propagation phase), whose internal phase the carrier phases of the
        emissions cancel for w = w_0. A gravitational wave changes the arrival times of the light (and hence the time in the excited state), but not the laser phase that the light carries
        from its emission to the atom. The LMT pairs keep their laser phase k z per photon momentum.
        Note (previous version): The laser phase at the emission was set to zero for every pulse, i.e. it did not evolve as - w t_emission between the pulses. A clock MZI with the pulse
        separations T_1 and T_2 then got w_0 (T_2 - T_1) (4e4 rad for 1 us).
        Note (previous version): The spatial part used k without the first order Doppler shift and with the mass of the excited state, s.t. both parts only cancelled up to these terms. """

        pulse_number = pulse % len(interaction_type)

        if laser_direction[pulse_number] not in ("up", "down"):
            raise ValueError(
                "Single photon pulse " + str(pulse_number) + " without light direction (given: " + repr(laser_direction[pulse_number]) + ")."
            )

        """ Only the photon that changes the internal state imprints a temporal phase (index 0 of single_photon_momentum_transfer). """
        state_changing_photon = single_photon_momentum_transfer(
            arm = arm,
            pulse = pulse
        )[0]

        if state_changing_photon == 0:
            return Decimal(0)

        light_direction_sign = direction_sign(pulse = pulse)
        travel_time = light_direction_sign * (interaction_height - laser_reference_height(pulse = pulse)) / c

        return - light_direction_sign * state_changing_photon * travel_time * photon_wave_number(pulse = pulse) * c

    def single_photon_kick_velocity(
        arm: str,  # "upper" or "lower"
        pulse: int,  # Index of the laser pulse (negative indices count from the last pulse).
        velocity: Decimal,  # Velocity of the arm right before the interaction (without the relaunch of the pulse).
    ) -> Decimal:

        """ Velocity change of the arm by a single photon pulse. The pulse transfers the photon momentum hbar (p_1 k_i + p_pair k) (see single_photon_spatial_kick_phase), and the momentum m v of the arm
        is conserved with the mass m before and m' after the pulse (m (1 + clock_mass_gain) in the excited state): v' = (m v + hbar (p_1 k_i + p_pair k)) / m'.
        The change of the mass gives the term - v (m' - m) / m', which cancels the first order Doppler shift of k_i for an atom that moves with the reference velocity of the pulse:
        In the rest frame of the atom, the photon has the wave number k, and the kick is hbar k / m' (up to second order in v / c).
        Note (previous version): The kick was p hbar k / m', without the Doppler shift and without the change of the mass (and the output velocity after the last pulse took m' from the state before the pulse). """

        pulse = pulse % len(interaction_type)

        state_changing_photon, lmt_pairs = single_photon_momentum_transfer(
            arm = arm,
            pulse = pulse
        )

        if arm == "upper":
            internal_states = internal_state_upper_path

        else:
            internal_states = internal_state_lower_path

        """ Mass of the arm before and after the pulse, in units of the ground state mass m. """
        if internal_states[pulse] == "e":
            mass_before = 1 + clock_mass_gain

        else:
            mass_before = Decimal(1)

        if internal_states[pulse + 1] == "e":
            mass_after = 1 + clock_mass_gain

        else:
            mass_after = Decimal(1)

        """ Transferred photon momentum divided by m, i.e. in m/s. """
        photon_momentum = (state_changing_photon * photon_wave_number(pulse = pulse) + lmt_pairs * k_effective) * hbar_over_m

        return (photon_momentum - velocity * (mass_after - mass_before)) / mass_after

    # Absolute times of both arms. They differ after the first pulse, since the light reaches the arms at different times.
    abs_time_upper = absolute_time_offset
    abs_time_lower = absolute_time_offset

    # Spatial (k z) and temporal (- omega t) laser phase imprinted on each arm, one entry per pulse. Their sums give the kick phase, together with the carrier phase below.
    upper_spatial_kick_phase_list = list()
    upper_temporal_kick_phase_list = list()
    lower_spatial_kick_phase_list = list()
    lower_temporal_kick_phase_list = list()

    """ Carrier phase of the lasers at the emissions, upper minus lower arm (see laser_carrier_phase). It is part of the kick phase, with and without the finite speed of light. """
    laser_carrier_kick_phase = Decimal(0)

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # ~~~ First laser propagation ~~~
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    """ First pulse: Before it, both arms are still one wave packet at initial_height. The light travel time from the emission to the atoms (FSL) gives the interaction time,
    height and velocity, which are the same for both arms. Then the pulse imprints its laser phase, carrier phase and noise on each arm.
    The kicks of both arms follow at the start of the first atom propagation. """

    """ This time counter starts at zero for the photon travel time calculation. It keeps track of the time the photon(s) need to reach the atom. """
    relative_time_counter = Decimal(0)

    """ Emission time of the pulse. The laser phase travels with the light, s.t. the atom picks up the laser phase noise of the emission time and not the one of the interaction time. """
    first_emission_time = abs_time_upper

    if include_FSL_contribution:
        """ Gravitational Wave Analysis:
        The laser heights are altered due to the presence of a gravitational wave: All heights are stretched by (1 + h(t) / 2), i.e. the baseline is stretched.
        The atom is stretched as well (virtual_atomic_height). This height is only used to find the light travel time; the interaction height below is computed from initial_height. """
        current_lower_laser_height = lower_laser_height * (Decimal(1) + GW_strain(gw = gw, time = abs_time_upper) / 2)
        current_upper_laser_height = upper_laser_height * (Decimal(1) + GW_strain(gw = gw, time = abs_time_upper) / 2)

        virtual_atomic_height = initial_height * (Decimal(1) + GW_strain(gw = gw, time = abs_time_upper) / 2)

        if interaction_type[0] == "Two_Photon":
            """ To calculate the interaction times, one need to know the interaction process.
            If this is a two-photon process, the photon first travels the full baseline from the upper laser to the mirror and then back up to the atom.
            We therefore start by adding the flight time over the full (stretched) baseline, from the upper laser down to the retro-reflection mirror, to the time counters. """
            delta_time = propagation_time_photon_full_baseline(
                height_upper = current_upper_laser_height,
                height_lower = current_lower_laser_height,
            )
            relative_time_counter += delta_time
            abs_time_upper += delta_time
            abs_time_lower += delta_time

            """ Then we can calculate the atom's position and velocity at the time when the photon reaches the lower mirror (one light_travel_step over the flight time from the emission,
            no time discretization). """
            height_and_velocity = light_travel_step(
                start_height = virtual_atomic_height,
                start_velocity = initial_velocity,
                model = trajectory_gravity_model,
                time_step = relative_time_counter,
                absolute_time = abs_time_upper - relative_time_counter,
                additional_acceleration = add_acceleration,
                g = g,
                gravity_gradient = gravity_gradient,
                tungsten_positions = tungsten_positions,
                test_mass = test_mass,
            )
            atom_height = height_and_velocity[0]
            atom_vel = height_and_velocity[1]

            """ We now calculate the new current laser heights, since the gravitational wave might have altered them during the photon travel time.
            This effect is miniscule, but for the sake of completeness we include it here. Note that we only need to recalculate the lower laser height. """
            current_lower_laser_height = lower_laser_height * (Decimal(1) + GW_strain(gw = gw, time = abs_time_upper) / 2)

            """ Now the photon travels from the lower mirror up to the atom, which takes some additional time depending on the atom's position and velocity at this time. """
            delta_time = photon_atom_interaction_time(
                photon_start_height = current_lower_laser_height,
                light_direction = "up",
                target_height = atom_height,
                target_velocity = atom_vel,
                trajectory_gravity_model = trajectory_gravity_model,
                absolute_time = abs_time_upper,
                add_acceleration = add_acceleration,
                g = g,
                gravity_gradient = gravity_gradient,
                tungsten_positions = tungsten_positions,
                test_mass = test_mass,
            )

            relative_time_counter += delta_time
            abs_time_upper += delta_time
            abs_time_lower += delta_time

        elif interaction_type[0] == "Single_Photon":
            """ In a single photon process, the photon travels directly from the upper laser down to the atom or from the lower laser up to the atom, depending on the light direction of this pulse.
            Note that the light direction is not the direction of the atomic kick: Stimulated emission kicks the atom against the light. """

            # No reflection at the mirror: The photon travels directly from its laser to the atom.
            atom_height = virtual_atomic_height
            atom_vel = initial_velocity

            if laser_direction[0] == "down":
                """ The photon travels from the upper laser down to the atom, which takes some time depending on the atom's position and velocity at this time. """
                delta_time = photon_atom_interaction_time(
                    photon_start_height = current_upper_laser_height,
                    light_direction = "down",
                    target_height = atom_height,
                    target_velocity = atom_vel,
                    trajectory_gravity_model = trajectory_gravity_model,
                    absolute_time = abs_time_upper,
                    add_acceleration = add_acceleration,
                    g = g,
                    gravity_gradient = gravity_gradient,
                    tungsten_positions = tungsten_positions,
                    test_mass = test_mass,
                )

                relative_time_counter += delta_time
                abs_time_upper += delta_time
                abs_time_lower += delta_time

            elif laser_direction[0] == "up":
                """ The photon travels from the lower laser up to the atom, which takes some time depending on the atom's position and velocity at this time. """
                delta_time = photon_atom_interaction_time(
                    photon_start_height = current_lower_laser_height,
                    light_direction = "up",
                    target_height = atom_height,
                    target_velocity = atom_vel,
                    trajectory_gravity_model = trajectory_gravity_model,
                    absolute_time = abs_time_upper,
                    add_acceleration = add_acceleration,
                    g = g,
                    gravity_gradient = gravity_gradient,
                    tungsten_positions = tungsten_positions,
                    test_mass = test_mass,
                )

                relative_time_counter += delta_time
                abs_time_upper += delta_time
                abs_time_lower += delta_time

            else:
                raise ValueError("Single photon pulse without light direction. Set the direction of its LightPulse.")

        else:
            """ Unknown interaction type of the first pulse (neither "Two_Photon" nor "Single_Photon"). """
            raise ValueError("No interaction process defined for first pulse.")

        """ Now we know that the travel time of the photon(s) in the first beam splitter took relative_time_counter seconds.
        From this we can calculate the atom's position and velocity at the time of the first interaction: one light_travel_step from the emission, where the photon meets the atom
        (see photon_atom_interaction_time). The step starts at the emission, abs_time_upper - relative_time_counter. """

        height_and_velocity = light_travel_step(
            start_height = initial_height,
            start_velocity = initial_velocity,
            model = trajectory_gravity_model,
            time_step = relative_time_counter,
            absolute_time = abs_time_upper - relative_time_counter,
            additional_acceleration = add_acceleration,
            g = g,
            gravity_gradient = gravity_gradient,
            tungsten_positions = tungsten_positions,
            test_mass = test_mass,
        )
        first_interaction_height = height_and_velocity[0]
        first_interaction_velocity = height_and_velocity[1]

    else:
        # Without the finite speed of light, the first pulse interacts at the start of the sequence.
        first_interaction_height = initial_height
        first_interaction_velocity = initial_velocity

    """ Doppler parameter v / c of the laser frequency of the first pulse, the same for both arms and both ensembles (see doppler_shift_pulse). """
    doppler_shift = doppler_shift_pulse[0]

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # ~~~~~ Mirror Jitter First Beam Splitter ~~~~~
    # ~~~ Laser Phase Noise First Beam Splitter ~~~
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    # Noise contributions to the kick phase (upper minus lower arm) of all pulses: mirror jitter and laser phase noise.
    kick_phase_jitter = Decimal(0)
    if mirror_jitter_bool and interaction_type[0] == "Two_Photon":
        jitter = Decimal(
            create_displacement_noise_at_time(
                random_phases = random_phases_mirror_jitter,
                time = mirror_reflection_time(emission_time = first_emission_time)
            )
        )

        # Single photon pulses do not use the retro-reflection mirror: The mirror jitter only enters two-photon pulses.
        # The mirror displacement x changes the path of the retro-reflected beam (laser 1) by 2 x, the direct beam (laser 2) is not affected.
        # The phase changes by 2 k_1 x, i.e. by k_eff x for k_1 = k_2. Laser 1 is Doppler tuned with (1 + v / c), as in the temporal kick phase.
        k_vector_reflected_beam = k_vector_1 * (1 + doppler_shift)
        kick_phase_jitter += (2 * trans_momentum_upper_path[0] * k_vector_reflected_beam * jitter)
        kick_phase_jitter += (-2 * trans_momentum_lower_path[0] * k_vector_reflected_beam * jitter)

    if laser_phase_noise_bool:
        """ Laser phase noise of the emission time, see laser_phase_noise_kick (for two-photon pulses with the emission time of laser 2 of this pulse).
        Both arms share the first interaction, so they also share the emission time of laser 2. """
        kick_phase_jitter += laser_phase_noise_kick(
            pulse = 0,
            momentum_transfer = trans_momentum_upper_path[0],
            emission_time = first_emission_time,
            travel_time_laser_1 = relative_time_counter,
            interaction_height = first_interaction_height
        )
        kick_phase_jitter += - laser_phase_noise_kick(
            pulse = 0,
            momentum_transfer = trans_momentum_lower_path[0],
            emission_time = first_emission_time,
            travel_time_laser_1 = relative_time_counter,
            interaction_height = first_interaction_height
        )

    """ Carrier phase of the laser at the emission, see laser_carrier_phase. Both arms share the first pulse and its emission time. """
    laser_carrier_kick_phase += laser_carrier_phase(
        arm = "upper",
        pulse = 0,
        emission_time = first_emission_time
    )
    laser_carrier_kick_phase += - laser_carrier_phase(
        arm = "lower",
        pulse = 0,
        emission_time = first_emission_time
    )

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # ~~~ Imprinted Laser Phase ~~~~
    # ~~~ ("Spatial Kick Phase") ~~~
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    if interaction_type[0] == "Single_Photon":
        """ Single photon pulse: the laser phase of the light, see single_photon_spatial_kick_phase. """
        upper_spatial_kick_phase_list.append(
            single_photon_spatial_kick_phase(
                arm = "upper",
                pulse = 0,
                interaction_height = first_interaction_height
            )
        )
        lower_spatial_kick_phase_list.append(
            single_photon_spatial_kick_phase(
                arm = "lower",
                pulse = 0,
                interaction_height = first_interaction_height
            )
        )

    else:
        """ Two-photon pulse: momentum transfer times the Doppler and mass corrected kick velocity per hbar k_eff (doppler_and_mass_corrected_kick_velocity),
        with the mass of the internal state after the pulse. Divided by hbar / m, it is the corrected wave number p k of the spatial kick phase below.
        NOTE: The kick of the trajectories (see the first atom propagation) is p hbar k_eff / m instead (divided by 1 + clock_mass_gain in the excited state), without the
        Doppler corrections - v^2 / (2 c^2) and recoil_frequency v / (k_eff c^2) of the phase (about 6e-16 relative for 10 m/s). Single photon pulses use the same momentum for both,
        see single_photon_kick_velocity. """
        first_spatial_kick_phase_laser_contribution_Doppler_corrected_upper = (
            trans_momentum_upper_path[0]
            * doppler_and_mass_corrected_kick_velocity(
                vel = reference_velocity_pulse[0],
                internal_state = internal_state_upper_path[1]
            ).normalize()
        )

        first_spatial_kick_phase_laser_contribution_Doppler_corrected_lower = (
            trans_momentum_lower_path[0]
            * doppler_and_mass_corrected_kick_velocity(
                vel = reference_velocity_pulse[0],
                internal_state = internal_state_lower_path[1]
            ).normalize()
        )

        """ The first laser pulse will imprint the spatial phase p k (z - z_mirror) on the atoms, with the height above the mirror as the light measures it
        (see two_photon_height_above_mirror). Both arms start at the same height, so they share it.
        Note (previous version): The height was first_interaction_height - laser_reference_height(pulse = 0), which a gravitational wave did not change. """
        first_height_above_mirror = two_photon_height_above_mirror(
            travel_time_laser_1 = relative_time_counter,
            interaction_height = first_interaction_height,
            emission_time = first_emission_time
        )

        upper_spatial_kick_phase_list.append(
            first_height_above_mirror.normalize()
            * first_spatial_kick_phase_laser_contribution_Doppler_corrected_upper.normalize()
            / hbar_over_m
        )
        lower_spatial_kick_phase_list.append(
            first_height_above_mirror.normalize()
            * first_spatial_kick_phase_laser_contribution_Doppler_corrected_lower.normalize()
            / hbar_over_m
        )

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # ~~~ Photon Flight Times ~~~
    # ~~~ Temporal Kick Phase ~~~
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~

    if include_FSL_contribution:
        """ Light travel times, counted from the emission of the pulse. Only the two-photon pulses use them below.
        travel_time_laser_1: flight of laser 1 from the upper laser down to the mirror and back up to the atom.
        travel_time_laser_2_Doppler: flight of laser 2 from the upper laser down to the atom.
        travel_time_laser_2: delay of the emission of laser 2 after laser 1, s.t. both beams meet at the atom. """
        travel_time_laser_1 = relative_time_counter
        travel_time_laser_2_Doppler = (current_upper_laser_height - first_interaction_height) / c
        travel_time_laser_2 = travel_time_laser_1 - travel_time_laser_2_Doppler

        """ We store the temporal kick phase (i.e. the wt part of the phase imprint) for both paths in the following variables. """
        upper_imprinted_temporal_phase = Decimal(0)
        lower_imprinted_temporal_phase = Decimal(0)

        """ Denote the overall minus sign in the "temporal kick phase" here, since the phase of an EM field is given by +- k z - w t with w = |k| c. """
        if interaction_type[0] == "Two_Photon":
            """ In this two-photon case, both light fields need to be considered. """

            """ Comment on Doppler shift convention: Laser one travels up (after reflection) and laser two travels down.
            The signs for the Doppler effect are therefore positive for laser one and negative for laser two.
            Because laser one has a positive k vector (traveling upwards), atoms with positive velocity are "moving away" from the light field -- hence the atoms see a lower frequency of the light field one.
            The light field is therefore detuned in the opposite direction, i.e. it is tuned with a positive Doppler shift: Laser 1 has the frequency k_1 c (1 + v / c), laser 2 the frequency k_2 c (1 - v / c), with the reference velocity v of the pulse (see doppler_shift_pulse).
            For the second laser it is the other way around. And with an additional global minus sign, because the photon is emitted into the light field, the phase is therefore subtracted from the atom.
            If the atom is kicked downwards, this is taken into account by the trans_momentum variables -- emission and absorption then switch roles. """

            # ~~~~~~~~~~~~~~~~~~
            # ~~~ Upper Path ~~~
            # ~~~~~~~~~~~~~~~~~~

            # Laser 1: Travels down and then up to the atom. For its whole travel time it is Doppler detuned.
            upper_imprinted_temporal_phase += (
                - trans_momentum_upper_path[0] * travel_time_laser_1 * k_vector_1 * (1 + doppler_shift) * c
            )

            # Laser 2: Two contributions, the delay of its emission (no Doppler detuning) and its flight down to the atom (with Doppler detuning).
            upper_imprinted_temporal_phase += (trans_momentum_upper_path[0] * travel_time_laser_2 * k_vector_2 * c)
            upper_imprinted_temporal_phase += (trans_momentum_upper_path[0] * travel_time_laser_2_Doppler * k_vector_2 * (1 - doppler_shift) * c)

            # ~~~~~~~~~~~~~~~~~~
            # ~~~ Lower Path ~~~
            # ~~~~~~~~~~~~~~~~~~

            # Laser 1: Travels down and then up to the atom. For its whole travel time it is Doppler detuned.
            lower_imprinted_temporal_phase += (- trans_momentum_lower_path[0] * travel_time_laser_1 * k_vector_1 * (1 + doppler_shift) * c)

            # Laser 2: Two contributions, the delay of its emission (no Doppler detuning) and its flight down to the atom (with Doppler detuning).
            lower_imprinted_temporal_phase += (trans_momentum_lower_path[0] * travel_time_laser_2 * k_vector_2 * c)

            lower_imprinted_temporal_phase += (trans_momentum_lower_path[0] * travel_time_laser_2_Doppler * k_vector_2 * (1 - doppler_shift) * c)

        elif interaction_type[0] == "Single_Photon":
            """ Single photon pulse: Each arm picks up the temporal part of the laser phase of the light travelling in the direction laser_direction[0], see single_photon_temporal_kick_phase.
            Absorption (g -> e) and stimulated emission (e -> g) differ in the sign of the momentum transfer relative to the light direction. """
            upper_imprinted_temporal_phase += single_photon_temporal_kick_phase(
                arm = "upper",
                pulse = 0,
                interaction_height = first_interaction_height
            )
            lower_imprinted_temporal_phase += single_photon_temporal_kick_phase(
                arm = "lower",
                pulse = 0,
                interaction_height = first_interaction_height
            )

        upper_temporal_kick_phase_list.append(upper_imprinted_temporal_phase)
        lower_temporal_kick_phase_list.append(lower_imprinted_temporal_phase)

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # ~~~ First atom propagation ~~~
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    """ We now propagate the atoms through the first interferometer path numerically.
    We do so by filling two lists for each path: One for the heights and one for the velocities.
    A. The entries in the height lists are [height, time_window, internal state]: the height at the end of a step, the length of the step and the internal state during the step.
       The propagation phase integrates the Lagrangian along each step (Simpson's rule on the parabola of the step), see action_per_mass under "Propagation phase" below.
    B. The entries in the velocity lists are the velocities at the end of each step, i.e. velocities[i] belongs to heights[i]. The propagation phase does not use them.
    The atoms start at initial_height with initial_velocity.

    Each step is a velocity Verlet step (atom_step): z_n+1 = z_n + v_n dt - g(z_n) dt^2 / 2, then v_n+1 = v_n - (g(z_n) + g(z_n+1)) dt / 2.
    This is exact in a homogeneous field and of second order in dt otherwise. The phase inherits this error, see time_discretization.
    Note (previous version): Each step was a semi-implicit Euler step with v_n+1 = v_n - g(z_n+1) dt, of first order in dt.

    The segment ends at t = T (interval_length_num[0]) after the start of the sequence, i.e. after the emission of the first pulse. The free propagation itself is shorter by the light travel time.

    This is done in four steps:
    1. Write down the atomic position/velocity before the first atom-light interaction.
    2. The first initial conditions arise from the light interaction calculated above.
    3. Then, we propagate the atoms through the interferometer path in a while-loop, until we reach a point where only one more "full" time window would fit into the description before the next photons start propagating at a time t = T (i.e. interval_length_num).
    4. Finally, we do one last propagation step to reach the exact end of the interferometer path, to close the propagation integral on this segment exactly at t = T. """

    """ Define the form of the atomic trajectory and velocity lists (see A. and B. above). """
    upper_heights_numerics: list[list] = []
    lower_heights_numerics: list[list] = []
    upper_velocities_numerics = list[Decimal]()
    lower_velocities_numerics = list[Decimal]()

    """ Step 1: Attach the state at the first interaction to these lists.
    The relative time counter comprises the time needed for the photon(s) to reach the atom. In this time step -- prior to the first beam splitter -- the atoms are in no spatial superposition and only divert in the next step.
    Like all later entries, this one holds the state at the end of its step: the height and the velocity at the first interaction. Without the finite speed of light, the step has zero length and the
    first interaction happens at initial_height. Both arms share it.

    Relaunches (interferometer.upper_relaunches / lower_relaunches): velocity in m/s added to the arm at pulse i, without a laser phase, e.g. a relaunch by Bloch oscillations.
    The relaunch of the first pulse is added to the velocity of this entry, i.e. it acts from the first pulse on. The propagation phase does not use the stored velocities (see action_per_mass),
    so it does not enter the light travel step before the pulse. """
    upper_heights_numerics.append([first_interaction_height, relative_time_counter, internal_state_upper_path[0]])

    if upper_relaunches is None:
        upper_velocities_numerics.append(first_interaction_velocity)
    else:
        upper_velocities_numerics.append(first_interaction_velocity + Decimal(upper_relaunches[0]))

    lower_heights_numerics.append([first_interaction_height, relative_time_counter, internal_state_lower_path[0]])

    if lower_relaunches is None:
        lower_velocities_numerics.append(first_interaction_velocity)
    else:
        lower_velocities_numerics.append(first_interaction_velocity + Decimal(lower_relaunches[0]))

    """ The free atomic evolution starts after the first beam splitter pulse.
    We define the time_window for this propagation to be the length of the path segment (interval_length_num) and divide it by its number of time steps (steps_per_interval, time_discretization without split LMT pulses). """
    time_window = interval_length_num[0] / steps_per_interval[0]

    """ Step 2:
    Next one appends the first time step after the beam splitter.
    For this we need to add the recoil velocity (trans_momentum_upper/lower_path[0] * hbar_over_m * k_effective) and include a factor of 1 / (1 + clock_mass_gain) for the higher mass of the atom in the excited state after the pulse.
    NOTE: For two-photon pulses, this kick velocity has no Doppler and recoil correction, unlike the kick velocity of the spatial kick phase (doppler_and_mass_corrected_kick_velocity).
    The difference is of relative order v^2 / c^2. Single photon pulses use single_photon_kick_velocity (momentum of the light and conservation of the momentum m v).
    With this velocity the atom is propagated through the first time window (exactly as in the while-loop below), so that the atom and the absolute time counter stay in sync. Otherwise each segment is one time window short and the next pulse hits the atom at z(T - dt).
    We also increase the absolute time counter after this step for each path.
    """
    first_interval_length = interval_length_num[0]

    """ The first step ends at the emission of the next pulse at the latest. The absolute time counters already contain the light travel time to the atom, so one full time window would
    overshoot the next pulse if the interval is shorter than one time window plus the light travel time, e.g. the 1 us between two split LMT pulses with a single time step (see steps_per_interval).
    For the usual intervals with many time steps, the first step is one time window. """
    first_step_upper = min(time_window, first_interval_length + absolute_time_offset - abs_time_upper)
    first_step_lower = min(time_window, first_interval_length + absolute_time_offset - abs_time_lower)

    if interaction_type[0] == "Single_Photon":
        kick_velocity_upper = upper_velocities_numerics[0] + single_photon_kick_velocity(
            arm = "upper",
            pulse = 0,
            velocity = first_interaction_velocity
        )

    elif internal_state_upper_path[1] == "e":
        kick_velocity_upper = upper_velocities_numerics[0] + trans_momentum_upper_path[0] * hbar_over_m * k_effective / (1 + clock_mass_gain)

    else:
        kick_velocity_upper = upper_velocities_numerics[0] + trans_momentum_upper_path[0] * hbar_over_m * k_effective

    height_and_velocity = atom_step(
        start_height = first_interaction_height,
        start_velocity = kick_velocity_upper,
        time_step = first_step_upper,
        model = trajectory_gravity_model,
        absolute_time = abs_time_upper,
        additional_acceleration = add_acceleration,
        g = g,
        gravity_gradient = gravity_gradient,
        tungsten_positions = tungsten_positions,
        test_mass = test_mass
    )
    upper_heights_numerics.append([height_and_velocity[0], first_step_upper, internal_state_upper_path[1]])
    upper_velocities_numerics.append(height_and_velocity[1])

    abs_time_upper += first_step_upper

    if interaction_type[0] == "Single_Photon":
        kick_velocity_lower = lower_velocities_numerics[0] + single_photon_kick_velocity(
            arm = "lower",
            pulse = 0,
            velocity = first_interaction_velocity
        )

    elif internal_state_lower_path[1] == "e":
        kick_velocity_lower = lower_velocities_numerics[0] + trans_momentum_lower_path[0] * hbar_over_m * k_effective / (1 + clock_mass_gain)

    else:
        kick_velocity_lower = lower_velocities_numerics[0] + trans_momentum_lower_path[0] * hbar_over_m * k_effective

    height_and_velocity = atom_step(
        start_height = first_interaction_height,
        start_velocity = kick_velocity_lower,
        time_step = first_step_lower,
        model = trajectory_gravity_model,
        absolute_time = abs_time_lower,
        additional_acceleration = add_acceleration,
        g = g,
        gravity_gradient = gravity_gradient,
        tungsten_positions = tungsten_positions,
        test_mass = test_mass
    )
    lower_heights_numerics.append([height_and_velocity[0], first_step_lower, internal_state_lower_path[1]])
    lower_velocities_numerics.append(height_and_velocity[1])

    abs_time_lower += first_step_lower

    """Step 3:
    While-loop propagation through full time windows, until only one more full time window would fit before the next laser pulse starts. """
    while abs_time_upper + time_window <= first_interval_length + absolute_time_offset:

        height_and_velocity = atom_step(
            start_height = upper_heights_numerics[-1][0],
            start_velocity = upper_velocities_numerics[-1],
            time_step = time_window,
            model = trajectory_gravity_model,
            absolute_time = abs_time_upper,
            additional_acceleration = add_acceleration,
            g = g,
            gravity_gradient = gravity_gradient,
            tungsten_positions = tungsten_positions,
            test_mass = test_mass
        )
        upper_heights_numerics.append([height_and_velocity[0], time_window, internal_state_upper_path[1]])
        upper_velocities_numerics.append(height_and_velocity[1])
        abs_time_upper += time_window

    while abs_time_lower + time_window <= first_interval_length + absolute_time_offset:
        height_and_velocity = atom_step(
            start_height = lower_heights_numerics[-1][0],
            start_velocity = lower_velocities_numerics[-1],
            time_step = time_window,
            model = trajectory_gravity_model,
            absolute_time = abs_time_lower,
            additional_acceleration = add_acceleration,
            g = g,
            gravity_gradient = gravity_gradient,
            tungsten_positions = tungsten_positions,
            test_mass = test_mass
        )
        lower_heights_numerics.append([height_and_velocity[0], time_window, internal_state_lower_path[1]])
        lower_velocities_numerics.append(height_and_velocity[1])
        abs_time_lower += time_window

    """ Step 4:
    Final propagation step to reach the exact end of the interferometer path at t = T. Its length is between 0 and time_window. """
    time_till_next_laser_pulse_upper = (first_interval_length + absolute_time_offset - abs_time_upper)
    time_till_next_laser_pulse_lower = (first_interval_length + absolute_time_offset - abs_time_lower)

    height_and_velocity = atom_step(
        start_height = upper_heights_numerics[-1][0],
        start_velocity = upper_velocities_numerics[-1],
        model = trajectory_gravity_model,
        time_step = time_till_next_laser_pulse_upper,
        absolute_time = abs_time_upper,
        additional_acceleration = add_acceleration,
        g = g,
        gravity_gradient = gravity_gradient,
        tungsten_positions = tungsten_positions,
        test_mass = test_mass
    )
    upper_heights_numerics.append([height_and_velocity[0], time_till_next_laser_pulse_upper, internal_state_upper_path[1]])
    upper_velocities_numerics.append(height_and_velocity[1])
    height_and_velocity = atom_step(
        start_height = lower_heights_numerics[-1][0],
        start_velocity = lower_velocities_numerics[-1],
        model = trajectory_gravity_model,
        time_step = time_till_next_laser_pulse_lower,
        absolute_time = abs_time_lower,
        additional_acceleration = add_acceleration,
        g = g,
        gravity_gradient = gravity_gradient,
        tungsten_positions = tungsten_positions,
        test_mass = test_mass
    )
    lower_heights_numerics.append([height_and_velocity[0], time_till_next_laser_pulse_lower, internal_state_lower_path[1]])
    lower_velocities_numerics.append(height_and_velocity[1])

    """ The absolute time counter is now increased to the end of the first interferometer segment. """
    abs_time_upper += time_till_next_laser_pulse_upper
    abs_time_lower += time_till_next_laser_pulse_lower

    """ Now we loop over all the middle pulses, i.e. all pulses except the first and the last one: pulse index + 1 for index = 0, ..., (number of pulses) - 3,
    e.g. the mirror pulse of a Mach-Zehnder interferometer. Each iteration handles one pulse and the segment after it:
    1. Photon flight: The pulse is emitted at its nominal time, i.e. at the end of the previous segment, where the absolute time counters of both arms stand.
       We calculate the light travel time from the emission to each arm, which gives the interaction height and velocity of each arm.
    2. Noise and carrier phase: The pulse imprints the mirror jitter, the laser phase noise and the carrier phase of the laser (see laser_carrier_phase) on each arm.
    3. Kick phase: The pulse imprints the spatial and the temporal part of its laser phase on each arm.
    4. Light travel step: With the finite speed of light, each arm moves freely from the emission to its interaction. This is one step of the trajectory lists.
    5. Atomic propagation: We propagate both arms with their new velocities through the segment after the pulse, until the emission of the next pulse.

    Just like in the case of the first beam splitter, however, the two arms are now at different heights (spatial superposition of the atom).
    Hence the light reaches them at different times, and we calculate the photon flight for each arm separately, with its own relative and absolute time counter.
    Steps 1 and 2 are done for the upper path first and then for the lower path.

    Indices: trans_momentum_upper_path[index + 1] is the momentum transfer of this pulse, internal_state_upper_path[index + 1] the internal state before it
    and internal_state_upper_path[index + 2] the one after it (the same for the lower path). interval_length_num[index + 1] is the length of the segment after the pulse. """
    for index in range(len(trans_momentum_upper_path) - 2):

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # ~~~ Next laser propagation: Upper/lower atomic path ~~~
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

        """ For this pulse we now need two relative time counters -- one for each atomic path. Each one counts the light travel time from the emission of the pulse to the interaction
        with its arm (for two-photon pulses: the flight of laser 1 via the mirror). Without the finite speed of light, both stay zero. """
        relative_time_counter_upper_path = Decimal(0)
        relative_time_counter_lower_path = Decimal(0)

        """ UPPER PATH CALCULATION """

        """ State of the upper arm at the emission of the pulse: the last entry of its trajectory lists, i.e. the end of the previous segment.
        The absolute time counter of the arm stands at the emission time, which is the nominal pulse time and the same for both arms.
        The laser phase travels with the light, s.t. the atom picks up the laser phase noise and the carrier phase of the emission time (see the first beam splitter). """
        atom_height_upper_path_before = upper_heights_numerics[-1][0]
        atom_vel_upper_path_before = upper_velocities_numerics[-1]
        emission_time_upper = abs_time_upper

        if include_FSL_contribution:
            """ Gravitational Wave Analysis:
            The laser heights are altered due to the presence of a gravitational wave: All heights are stretched by (1 + h(t) / 2) at the emission time, i.e. the baseline is stretched.
            The atom is stretched as well (virtual_upper_atomic_height). This height is only used to find the light travel time; the interaction height below is computed from
            the unstretched height atom_height_upper_path_before. """
            current_lower_laser_height = lower_laser_height * (Decimal(1) + GW_strain(gw = gw, time = abs_time_upper) / 2)
            current_upper_laser_height = upper_laser_height * (Decimal(1) + GW_strain(gw = gw, time = abs_time_upper) / 2)

            virtual_upper_atomic_height = atom_height_upper_path_before * (Decimal(1) + GW_strain(gw = gw, time = abs_time_upper) / 2)

            """ For two-photon pulses, laser 1 first travels the full (stretched) baseline from the upper laser down to the retro-reflection mirror and then back up to the atom.
            We calculate the flight time over the baseline here. It is altered by the gravitational wave. Only two-photon pulses use it below;
            single photon pulses travel directly from their laser to the atom. """
            time_duration_photon_baseline = propagation_time_photon_full_baseline(
                height_upper = current_upper_laser_height,
                height_lower = current_lower_laser_height,
            )

            if interaction_type[index + 1] == "Two_Photon":
                """ To calculate the interaction times, one needs to know the interaction process.
                If this is a two-photon process, laser 1 first travels the full baseline from the upper laser down to the mirror and then back up to the atom.
                We therefore start by adding the flight time over the baseline to both time counters of the upper arm (relative and absolute). """
                relative_time_counter_upper_path += time_duration_photon_baseline
                abs_time_upper += time_duration_photon_baseline

                """ Then we can calculate the atom's position and velocity at the time when the photon reaches the lower mirror (one light_travel_step over the flight time from the stretched height
                and the emission, no time discretization).
                Note (previous version): The velocity used the acceleration at the unstretched height before the step; for the search of the light travel time, this difference
                was negligible. """
                height_and_velocity = light_travel_step(
                    start_height = virtual_upper_atomic_height,
                    start_velocity = atom_vel_upper_path_before,
                    model = trajectory_gravity_model,
                    time_step = relative_time_counter_upper_path,
                    absolute_time = abs_time_upper - relative_time_counter_upper_path,
                    additional_acceleration = add_acceleration,
                    g = g,
                    gravity_gradient = gravity_gradient,
                    tungsten_positions = tungsten_positions,
                    test_mass = test_mass,
                )
                atom_height_upper_path = height_and_velocity[0]
                atom_vel_upper_path = height_and_velocity[1]

                """ We now calculate the new current laser heights, since the gravitational wave might have altered them during the photon travel time.
                This effect is minuscule, but for the sake of completeness we include it here. Note that we only need to recalculate the lower laser height:
                Laser 1 starts its flight up to the atom at the mirror (the lower laser height) at this later time. """
                current_lower_laser_height = lower_laser_height * (Decimal(1) + GW_strain(gw = gw, time = abs_time_upper) / 2)

                """ Now the photon travels from the lower mirror up to the atom, which takes some additional time depending on the atom's position and velocity at this time.
                We add it to both time counters of the upper arm.
                Note (previous version): photon_atom_interaction_time was called twice with the same arguments, once for each counter. Both calls gave the same time,
                the second one only cost run time: almost half of it for LMT sequences with the finite speed of light, where the photon search dominated before it was solved directly. """
                time_delta = photon_atom_interaction_time(
                    photon_start_height = current_lower_laser_height,
                    light_direction = "up",
                    target_height = atom_height_upper_path,
                    target_velocity = atom_vel_upper_path,
                    trajectory_gravity_model = trajectory_gravity_model,
                    absolute_time = abs_time_upper,
                    add_acceleration = add_acceleration,
                    g = g,
                    gravity_gradient = gravity_gradient,
                    tungsten_positions = tungsten_positions,
                    test_mass = test_mass,
                )

                relative_time_counter_upper_path += time_delta
                abs_time_upper += time_delta

            elif interaction_type[index + 1] == "Single_Photon":
                """ In a single photon process, the photon travels directly from the upper laser down to the atom or from the lower laser up to the atom, depending on the light direction of this pulse.
                Note that the light direction is not the direction of the atomic kick: Stimulated emission kicks the atom against the light. """

                """ No reflection at the mirror: The photon starts at the emission of the pulse, when the atom is at its (stretched) height at the end of the previous segment. """
                atom_height = virtual_upper_atomic_height
                atom_vel = atom_vel_upper_path_before

                if laser_direction[index + 1] == "down":
                    """ The photon travels from the upper laser down to the atom, which takes some time depending on the atom's position and velocity at this time. """
                    time_delta = photon_atom_interaction_time(
                        photon_start_height = current_upper_laser_height,
                        light_direction = "down",
                        target_height = atom_height,
                        target_velocity = atom_vel,
                        trajectory_gravity_model = trajectory_gravity_model,
                        absolute_time = abs_time_upper,
                        add_acceleration = add_acceleration,
                        g = g,
                        gravity_gradient = gravity_gradient,
                        tungsten_positions = tungsten_positions,
                        test_mass = test_mass,
                    )


                    relative_time_counter_upper_path += time_delta
                    abs_time_upper += time_delta

                elif laser_direction[index + 1] == "up":
                    """ The photon travels from the lower laser up to the atom, which takes some time depending on the atom's position and velocity at this time. """
                    time_delta = photon_atom_interaction_time(
                        photon_start_height = current_lower_laser_height,
                        light_direction = "up",
                        target_height = atom_height,
                        target_velocity = atom_vel,
                        trajectory_gravity_model = trajectory_gravity_model,
                        absolute_time = abs_time_upper,
                        add_acceleration = add_acceleration,
                        g = g,
                        gravity_gradient = gravity_gradient,
                        tungsten_positions = tungsten_positions,
                        test_mass = test_mass,
                    )


                    relative_time_counter_upper_path += time_delta
                    abs_time_upper += time_delta

                else:
                    raise ValueError("Single photon pulse without light direction. Set the direction of its LightPulse.")

            """ Now we know that the travel time of the photon(s) of this pulse to the upper arm took relative_time_counter_upper_path seconds.
            From this we can calculate the atom's position and velocity at the time of the interaction with this pulse: one light_travel_step from the unstretched height at the emission,
            where the photon meets the atom (see photon_atom_interaction_time). The step starts at the emission, abs_time_upper - relative_time_counter_upper_path.
            Note (previous version): The step was one atom_step (velocity Verlet), and absolute_time was the interaction time, i.e. the end of the step (atom_step expects its start).
            This had no effect, since the accelerations of model_g do not depend on the time. The first beam splitter did the same.
            Note (previous version): The velocity used only the acceleration at the height before the step (g(z_n), while the free propagation used g(z_n+1)). """

            height_and_velocity = light_travel_step(
                start_height = atom_height_upper_path_before,
                start_velocity = atom_vel_upper_path_before,
                model = trajectory_gravity_model,
                time_step = relative_time_counter_upper_path,
                absolute_time = abs_time_upper - relative_time_counter_upper_path,
                additional_acceleration = add_acceleration,
                g = g,
                gravity_gradient = gravity_gradient,
                tungsten_positions = tungsten_positions,
                test_mass = test_mass,
            )
            next_interaction_height_upper = height_and_velocity[0]
            next_interaction_velocity_upper = height_and_velocity[1]

        else:
            """ Without the finite speed of light, the pulse interacts with the arm at the nominal pulse time, i.e. at the end of the previous segment. """
            next_interaction_height_upper = Decimal(atom_height_upper_path_before)
            next_interaction_velocity_upper = Decimal(atom_vel_upper_path_before)

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # ~~~~~ Mirror Jitter Next Interaction Upper Path ~~~~~
        # ~~~ Laser Phase Noise Next Interaction Upper Path ~~~
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

        """ All noise contributions of this pulse to the upper arm, as in the first beam splitter, and its carrier phase. They are added to kick_phase_jitter and laser_carrier_kick_phase,
        which hold the phase upper minus lower arm, i.e. the upper arm enters with a plus sign. """

        """ Doppler parameter v / c of the laser frequency of the pulse, the same for both arms and both ensembles (see doppler_shift_pulse). """
        doppler_shift_upper = doppler_shift_pulse[index + 1]

        if mirror_jitter_bool and interaction_type[index + 1] == "Two_Photon":
            """ Mirror jitter, only for two-photon pulses: The mirror displacement x at the reflection time of laser 1 (mirror_reflection_time, the same for both arms)
            changes the path of the retro-reflected beam by 2 x, i.e. the phase by 2 p k_1 x with k_1 Doppler tuned by (1 + v / c). """
            jitter = Decimal(
                create_displacement_noise_at_time(
                    random_phases = random_phases_mirror_jitter,
                    time = mirror_reflection_time(emission_time = emission_time_upper)
                )
            )

            k_vector_reflected_beam = k_vector_1 * (1 + doppler_shift_upper)

            kick_phase_jitter += (2 * trans_momentum_upper_path[index + 1] * k_vector_reflected_beam * jitter)

        if laser_phase_noise_bool:
            """ Laser phase noise of the emission time, see laser_phase_noise_kick. For two-photon pulses, the flight time of laser 1 to the upper arm
            (relative_time_counter_upper_path) and the interaction height give the emission time of laser 2, which differs between the arms. """
            kick_phase_jitter += laser_phase_noise_kick(
                pulse = index + 1,
                momentum_transfer = trans_momentum_upper_path[index + 1],
                emission_time = emission_time_upper,
                travel_time_laser_1 = relative_time_counter_upper_path,
                interaction_height = next_interaction_height_upper
            )

        """ Carrier phase of the laser at the emission, see laser_carrier_phase. """
        laser_carrier_kick_phase += laser_carrier_phase(
            arm = "upper",
            pulse = index + 1,
            emission_time = emission_time_upper
        )

        """
        ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        ~~~ Setback everything to calculate the lower path independently now. ~~~
        ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        """

        """ LOWER PATH CALCULATION """

        """ The same as for the upper path above, now for the lower arm with its own time counters. The lower arm starts at the same emission time,
        since both arms end the previous segment at the nominal pulse time. """
        atom_height_lower_path_before = lower_heights_numerics[-1][0]
        atom_vel_lower_path_before = lower_velocities_numerics[-1]
        emission_time_lower = abs_time_lower

        if include_FSL_contribution:
            """ Gravitational Wave Analysis:
            All heights are stretched by (1 + h(t) / 2) at the emission time, as for the upper path. Since the emission time is the same, the laser heights are the same as there.
            The stretched height virtual_lower_atomic_height of the atom is only used to find the light travel time. """
            current_lower_laser_height = lower_laser_height * (Decimal(1) + GW_strain(gw = gw, time = abs_time_lower) / 2)
            current_upper_laser_height = upper_laser_height * (Decimal(1) + GW_strain(gw = gw, time = abs_time_lower) / 2)

            virtual_lower_atomic_height = atom_height_lower_path_before * (Decimal(1) + GW_strain(gw = gw, time = abs_time_lower) / 2)

            """ Flight time of laser 1 over the full (stretched) baseline, from the upper laser down to the retro-reflection mirror. Only two-photon pulses use it below. """
            time_duration_photon_baseline = propagation_time_photon_full_baseline(
                height_upper = current_upper_laser_height,
                height_lower = current_lower_laser_height,
            )

            if interaction_type[index + 1] == "Two_Photon":
                """ Two-photon process: Laser 1 first travels the full baseline from the upper laser down to the mirror and then back up to the atom.
                We therefore start by adding the flight time over the baseline to both time counters of the lower arm (relative and absolute). """
                relative_time_counter_lower_path += time_duration_photon_baseline
                abs_time_lower += time_duration_photon_baseline

                """ Then we can calculate the atom's position and velocity at the time when the photon reaches the lower mirror (one step from the stretched height, as for the upper path). """
                height_and_velocity = light_travel_step(
                    start_height = virtual_lower_atomic_height,
                    start_velocity = atom_vel_lower_path_before,
                    model = trajectory_gravity_model,
                    time_step = relative_time_counter_lower_path,
                    absolute_time = abs_time_lower - relative_time_counter_lower_path,
                    additional_acceleration = add_acceleration,
                    g = g,
                    gravity_gradient = gravity_gradient,
                    tungsten_positions = tungsten_positions,
                    test_mass = test_mass,
                )
                atom_height_lower_path = height_and_velocity[0]
                atom_vel_lower_path = height_and_velocity[1]

                """ Lower laser height (the mirror) at the time of the reflection, as for the upper path. """
                current_lower_laser_height = lower_laser_height * (Decimal(1) + GW_strain(gw = gw, time = abs_time_lower) / 2)

                """ Now the photon travels from the lower mirror up to the atom. We add this time to both time counters of the lower arm, as for the upper path. """
                time_delta = photon_atom_interaction_time(
                    photon_start_height = current_lower_laser_height,
                    light_direction = "up",
                    target_height = atom_height_lower_path,
                    target_velocity = atom_vel_lower_path,
                    trajectory_gravity_model = trajectory_gravity_model,
                    absolute_time = abs_time_lower,
                    add_acceleration = add_acceleration,
                    g = g,
                    gravity_gradient = gravity_gradient,
                    tungsten_positions = tungsten_positions,
                    test_mass = test_mass,
                )

                relative_time_counter_lower_path += time_delta
                abs_time_lower += time_delta


            elif interaction_type[index + 1] == "Single_Photon":
                """ In a single photon process, the photon travels directly from its laser to the atom, depending on the light direction of this pulse (see the upper path).
                It starts at the emission of the pulse, when the atom is at its (stretched) height at the end of the previous segment. """
                atom_height = virtual_lower_atomic_height
                atom_vel = atom_vel_lower_path_before

                if laser_direction[index + 1] == "down":
                    """ The photon travels from the upper laser down to the atom, which takes some time depending on the atom's position and velocity at this time. """
                    time_delta = photon_atom_interaction_time(
                        photon_start_height = current_upper_laser_height,
                        light_direction = "down",
                        target_height = atom_height,
                        target_velocity = atom_vel,
                        trajectory_gravity_model = trajectory_gravity_model,
                        absolute_time = abs_time_lower,
                        add_acceleration = add_acceleration,
                        g = g,
                        gravity_gradient = gravity_gradient,
                        tungsten_positions = tungsten_positions,
                        test_mass = test_mass,
                    )


                    relative_time_counter_lower_path += time_delta
                    abs_time_lower += time_delta

                elif laser_direction[index + 1] == "up":
                    """ The photon travels from the lower laser up to the atom, which takes some time depending on the atom's position and velocity at this time. """
                    time_delta = photon_atom_interaction_time(
                        photon_start_height = current_lower_laser_height,
                        light_direction = "up",
                        target_height = atom_height,
                        target_velocity = atom_vel,
                        trajectory_gravity_model = trajectory_gravity_model,
                        absolute_time = abs_time_lower,
                        add_acceleration = add_acceleration,
                        g = g,
                        gravity_gradient = gravity_gradient,
                        tungsten_positions = tungsten_positions,
                        test_mass = test_mass,
                    )


                    relative_time_counter_lower_path += time_delta
                    abs_time_lower += time_delta

                else:
                    raise ValueError("Single photon pulse without light direction. Set the direction of its LightPulse.")

            """ Now we know that the travel time of the photon(s) of this pulse to the lower arm took relative_time_counter_lower_path seconds.
            From this we can calculate the atom's position and velocity at the time of the interaction with this pulse (see the NOTE for the upper path). """

            height_and_velocity = light_travel_step(
                start_height = atom_height_lower_path_before,
                start_velocity = atom_vel_lower_path_before,
                model = trajectory_gravity_model,
                time_step = relative_time_counter_lower_path,
                absolute_time = abs_time_lower - relative_time_counter_lower_path,
                additional_acceleration = add_acceleration,
                g = g,
                gravity_gradient = gravity_gradient,
                tungsten_positions = tungsten_positions,
                test_mass = test_mass,
            )
            next_interaction_height_lower = height_and_velocity[0]
            next_interaction_velocity_lower = height_and_velocity[1]

        else:
            """ Without the finite speed of light, the pulse interacts with the arm at the nominal pulse time, i.e. at the end of the previous segment. """
            next_interaction_height_lower = Decimal(atom_height_lower_path_before)
            next_interaction_velocity_lower = Decimal(atom_vel_lower_path_before)

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # ~~~~~ Mirror Jitter Next Interaction Lower Path ~~~~~
        # ~~~ Laser Phase Noise Next Interaction Lower Path ~~~
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

        """ All noise contributions of this pulse to the lower arm, as for the upper arm, and its carrier phase.
        The lower arm enters kick_phase_jitter and laser_carrier_kick_phase (upper minus lower arm) with a minus sign. """

        """ Doppler parameter v / c of the laser frequency of the pulse, the same as for the upper arm (see doppler_shift_pulse). """
        doppler_shift_lower = doppler_shift_pulse[index + 1]

        if mirror_jitter_bool and interaction_type[index + 1] == "Two_Photon":
            """ Mirror jitter at the reflection time of laser 1, the same time as for the upper arm and for all ensembles driven by the pulse (see mirror_reflection_time),
            s.t. a common mirror displacement cancels in a gradiometer. Within one interferometer, the arms do not cancel: For the mirror pulse of a Mach-Zehnder interferometer
            (p = -1 for the upper and p = +1 for the lower arm), the phase is - 2 k_1 x - 2 k_1 x = - 4 k_1 x = - 2 k_eff x for k_1 = k_2. """
            jitter = Decimal(
                create_displacement_noise_at_time(
                    random_phases = random_phases_mirror_jitter,
                    time = mirror_reflection_time(emission_time = emission_time_lower)
                )
            )

            k_vector_reflected_beam = k_vector_1 * (1 + doppler_shift_lower)

            kick_phase_jitter += (- 2 * trans_momentum_lower_path[index + 1] * k_vector_reflected_beam * jitter)

        if laser_phase_noise_bool:
            """ Laser phase noise of the emission time, with a minus sign for the lower arm, see laser_phase_noise_kick. Laser 1 has the same emission time for both arms,
            so its noise only enters with the difference of the momentum transfers. For two-photon pulses, laser 2 is emitted at t_1 + 2 (z - z_mirror) / c (see emission_time_of_laser_2),
            i.e. at a different time for each arm, s.t. its noise does not reduce to the difference of the momentum transfers. """
            kick_phase_jitter += - laser_phase_noise_kick(
                pulse = index + 1,
                momentum_transfer = trans_momentum_lower_path[index + 1],
                emission_time = emission_time_lower,
                travel_time_laser_1 = relative_time_counter_lower_path,
                interaction_height = next_interaction_height_lower
            )

        """ Carrier phase of the laser at the emission, with a minus sign for the lower arm, see laser_carrier_phase. """
        laser_carrier_kick_phase += - laser_carrier_phase(
            arm = "lower",
            pulse = index + 1,
            emission_time = emission_time_lower
        )

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # ~~~ Imprinted Laser Phase ~~~~
        # ~~~ ("Spatial Kick Phase") ~~~
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

        """ Now both arms have their interaction height and velocity, and the pulse imprints the spatial part of its laser phase on each arm, as in the first beam splitter.
        The spatial kick phase lists get one entry per pulse and arm. """

        if interaction_type[index + 1] == "Single_Photon":
            """ Single photon pulse: the laser phase of the light, see single_photon_spatial_kick_phase. """
            upper_spatial_kick_phase_list.append(
                single_photon_spatial_kick_phase(
                    arm = "upper",
                    pulse = index + 1,
                    interaction_height = next_interaction_height_upper
                )
            )
            lower_spatial_kick_phase_list.append(
                single_photon_spatial_kick_phase(
                    arm = "lower",
                    pulse = index + 1,
                    interaction_height = next_interaction_height_lower
                )
            )

        else:
            """ Two-photon pulse: The spatial kick phase is p k (z - z_reference) with the Doppler and mass corrected wave number, as in the first beam splitter. """

            """ Velocity change of each arm by this pulse: momentum transfer times the Doppler and mass corrected kick velocity per hbar k_eff (doppler_and_mass_corrected_kick_velocity)
            at the reference velocity of the pulse, with the mass of the internal state after the pulse (internal_state_upper_path[index + 2]).
            Divided by hbar / m, it is the corrected wave number p k of the spatial kick phase below. """
            next_spatial_kick_phase_laser_contribution_Doppler_corrected_upper = (
                trans_momentum_upper_path[index + 1]
                * doppler_and_mass_corrected_kick_velocity(
                    vel = reference_velocity_pulse[index + 1],
                    internal_state = internal_state_upper_path[index + 2]
                ).normalize()
            )

            next_spatial_kick_phase_laser_contribution_Doppler_corrected_lower = (
                trans_momentum_lower_path[index + 1]
                * doppler_and_mass_corrected_kick_velocity(
                    vel = reference_velocity_pulse[index + 1],
                    internal_state = internal_state_lower_path[index + 2]
                ).normalize()
            )

            """ This laser pulse imprints the spatial phase p k (z - z_mirror) on the atoms, with the height of each arm above the mirror as the light measures it
            (see two_photon_height_above_mirror, as in the first beam splitter). Each arm has its own travel time of laser 1 (its relative time counter).
            Note (previous version): The heights were next_interaction_height_upper / lower - laser_reference_height(pulse = index + 1), which a gravitational wave did not change. """
            next_height_above_mirror_upper = two_photon_height_above_mirror(
                travel_time_laser_1 = relative_time_counter_upper_path,
                interaction_height = next_interaction_height_upper,
                emission_time = emission_time_upper
            )
            next_height_above_mirror_lower = two_photon_height_above_mirror(
                travel_time_laser_1 = relative_time_counter_lower_path,
                interaction_height = next_interaction_height_lower,
                emission_time = emission_time_lower
            )

            upper_spatial_kick_phase_list.append(
                next_height_above_mirror_upper.normalize()
                * next_spatial_kick_phase_laser_contribution_Doppler_corrected_upper.normalize()
                / hbar_over_m
            )
            lower_spatial_kick_phase_list.append(
                next_height_above_mirror_lower.normalize()
                * next_spatial_kick_phase_laser_contribution_Doppler_corrected_lower.normalize()
                / hbar_over_m
            )

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # ~~~~~ Photon Flight Times ~~~~~
        # ~~~ ("Temporal Kick Phase") ~~~
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


        if include_FSL_contribution:
            """ Light travel times of both arms, counted from the emission of the pulse (as in the first beam splitter):
            travel_time_laser_1: flight of the light to the arm, i.e. its relative time counter (two-photon pulses: laser 1 from the upper laser down to the mirror and back up to the atom).
            Both types of pulses use it for the light travel step below.
            travel_time_laser_2_Doppler: flight of laser 2 from the upper laser down to the atom.
            travel_time_laser_2: delay of the emission of laser 2 after laser 1, s.t. both beams meet at the atom.
            The times of laser 2 are only used by two-photon pulses. current_upper_laser_height is the one of the lower path calculation above;
            both paths take it at the same emission time, so it is the same for both arms.
            Without the finite speed of light, the light reaches the atoms at the emission, and neither the temporal kick phase nor the light travel step is added (as in the first beam splitter). """
            travel_time_laser_1_upper = relative_time_counter_upper_path
            travel_time_laser_2_Doppler_upper = (
                current_upper_laser_height - next_interaction_height_upper
            ) / c
            travel_time_laser_2_upper = (
                travel_time_laser_1_upper - travel_time_laser_2_Doppler_upper
            )

            travel_time_laser_1_lower = relative_time_counter_lower_path
            travel_time_laser_2_Doppler_lower = (
                (current_upper_laser_height - next_interaction_height_lower) / c
            )  # Note that the upper laser height is used here, since the photon from laser 2 always starts from the upper laser.
            travel_time_laser_2_lower = (
                travel_time_laser_1_lower - travel_time_laser_2_Doppler_lower
            )

            """ We store the temporal kick phase (i.e. the wt part of the phase imprint) for both paths in the following variables. """
            upper_imprinted_temporal_phase = Decimal(0)
            lower_imprinted_temporal_phase = Decimal(0)

            """ Denote the overall minus sign in the "temporal kick phase" here, since the phase of an EM field is given by +- k z - w t with w = |k| c. """
            if interaction_type[index + 1] == "Two_Photon":
                """ In this two-photon case, both light fields need to be considered. """

                """ Comment on Doppler shift convention: Laser one travels up (after reflection) and laser two travels down.
                The signs for the Doppler effect are therefore positive for laser one and negative for laser two.
                Because laser one has a positive k vector (traveling upwards), atoms with positive velocity are "moving away" from the light field -- hence the atoms see a lower frequency of the light field one.
                The light field is therefore detuned in the opposite direction, i.e. it is tuned with a positive Doppler shift: Laser 1 has the frequency k_1 c (1 + v / c), laser 2 the frequency k_2 c (1 - v / c), with the reference velocity v of the pulse (see doppler_shift_pulse).
                For the second laser it is the other way around. And with an additional global minus sign, because the photon is emitted into the light field, the phase is therefore subtracted from the atom.
                If the atom is kicked downwards, this is taken into account by the trans_momentum variables -- emission and absorption then switch roles.
                The Doppler parameter v / c of the pulse is the same for both arms (doppler_shift_upper = doppler_shift_lower). """

                # ~~~~~~~~~~~~~~~~~~
                # ~~~ Upper Path ~~~
                # ~~~~~~~~~~~~~~~~~~

                # Laser 1: Travels down and then up to the atom. For its whole travel time it is Doppler detuned.
                upper_imprinted_temporal_phase += (
                    - trans_momentum_upper_path[index + 1] * travel_time_laser_1_upper * k_vector_1 * (1 + doppler_shift_upper) * c
                )

                # Laser 2: Two contributions, the delay of its emission (no Doppler detuning) and its flight down to the atom (with Doppler detuning).
                upper_imprinted_temporal_phase += (
                    trans_momentum_upper_path[index + 1] * travel_time_laser_2_upper * k_vector_2 * c
                )
                upper_imprinted_temporal_phase += (
                    trans_momentum_upper_path[index + 1] * travel_time_laser_2_Doppler_upper * k_vector_2 * (1 - doppler_shift_upper) * c
                )

                # ~~~~~~~~~~~~~~~~~~
                # ~~~ Lower Path ~~~
                # ~~~~~~~~~~~~~~~~~~

                # Laser 1: Travels down and then up to the atom. For its whole travel time it is Doppler detuned.
                lower_imprinted_temporal_phase += (
                    - trans_momentum_lower_path[index + 1] * travel_time_laser_1_lower * k_vector_1 * (1 + doppler_shift_lower) * c
                )

                # Laser 2: Two contributions, the delay of its emission (no Doppler detuning) and its flight down to the atom (with Doppler detuning).
                lower_imprinted_temporal_phase += (
                    trans_momentum_lower_path[index + 1] * travel_time_laser_2_lower * k_vector_2 * c
                )
                lower_imprinted_temporal_phase += (
                    trans_momentum_lower_path[index + 1] * travel_time_laser_2_Doppler_lower * k_vector_2 * (1 - doppler_shift_lower) * c
                )

            elif interaction_type[index + 1] == "Single_Photon":
                """ Single photon pulse: Each arm picks up the temporal part of the laser phase of the light travelling in the direction laser_direction[index + 1], see single_photon_temporal_kick_phase.
                Absorption (g -> e) and stimulated emission (e -> g) differ in the sign of the momentum transfer relative to the light direction. """
                upper_imprinted_temporal_phase += single_photon_temporal_kick_phase(
                    arm = "upper",
                    pulse = index + 1,
                    interaction_height = next_interaction_height_upper
                )
                lower_imprinted_temporal_phase += single_photon_temporal_kick_phase(
                    arm = "lower",
                    pulse = index + 1,
                    interaction_height = next_interaction_height_lower
                )

            """ Append the temporal kick phases to their respective lists. """
            upper_temporal_kick_phase_list.append(upper_imprinted_temporal_phase)
            lower_temporal_kick_phase_list.append(lower_imprinted_temporal_phase)

            """ Light travel step: Each arm moves freely from the emission of the pulse to its interaction (time step travel_time_laser_1 of the arm),
            still in the internal state before the pulse (internal_state_upper_path[index + 1]). The propagation phase integrates the Lagrangian along this step as well.
            The new height and velocity are next_interaction_height_upper / lower and next_interaction_velocity_upper / lower (light_travel_step with the same start, velocity,
            step and time). The stored velocity is not used further: The propagation after the pulse starts from next_interaction_velocity_upper / lower plus the kick.
            Note (previous version): The stored velocity used the acceleration at the height after the step (semi-implicit Euler) and differed slightly from
            next_interaction_velocity_upper / lower, which used the acceleration at the height before the step. """

            height_and_velocity = light_travel_step(
                start_height = upper_heights_numerics[-1][0],
                start_velocity = upper_velocities_numerics[-1],
                model = trajectory_gravity_model,
                time_step = travel_time_laser_1_upper,
                absolute_time = abs_time_upper - travel_time_laser_1_upper,
                additional_acceleration = add_acceleration,
                g = g,
                gravity_gradient = gravity_gradient,
                tungsten_positions = tungsten_positions,
                test_mass = test_mass,
            )
            upper_heights_numerics.append([height_and_velocity[0], travel_time_laser_1_upper, internal_state_upper_path[index + 1]])
            upper_velocities_numerics.append(height_and_velocity[1])

            height_and_velocity = light_travel_step(
                start_height = lower_heights_numerics[-1][0],
                start_velocity = lower_velocities_numerics[-1],
                model = trajectory_gravity_model,
                time_step = travel_time_laser_1_lower,
                absolute_time = abs_time_lower - travel_time_laser_1_lower,
                additional_acceleration = add_acceleration,
                g = g,
                gravity_gradient = gravity_gradient,
                tungsten_positions = tungsten_positions,
                test_mass = test_mass,
            )
            lower_heights_numerics.append([height_and_velocity[0], travel_time_laser_1_lower, internal_state_lower_path[index + 1]])
            lower_velocities_numerics.append(height_and_velocity[1])

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # ~~~ Next atom propagation ~~~
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

        """ We now propagate both arms through the segment after the pulse, as in the first atom propagation (see there for the trajectory lists and the velocity Verlet steps), in three steps:
        1. The first step with the kicked velocity.
        2. While-loop propagation through full time windows.
        3. One last step to the exact end of the segment, i.e. the emission of the next pulse.
        The segment ends at next_end_of_interval after the start of the sequence (plus absolute_time_offset): the sum of all intervals up to the one after this pulse.
        Its time window is the length of this interval divided by its number of time steps (steps_per_interval, time_discretization without split LMT pulses).
        The light travel time of each arm is already contained in its absolute time counter, i.e. the free propagation of each arm is shorter by it. """
        time_window = interval_length_num[index + 1] / steps_per_interval[index + 1]
        next_end_of_interval = Decimal(sum(interval_length_num[: (index + 2)]))

        """ The first step ends at the emission of the next pulse at the latest, see the first step after the first pulse (e.g. the 1 us between two split LMT pulses). """
        first_step_upper = min(time_window, next_end_of_interval + absolute_time_offset - abs_time_upper)
        first_step_lower = min(time_window, next_end_of_interval + absolute_time_offset - abs_time_lower)

        """ Step 1: Initial conditions for the segment after the pulse. The velocity after the pulse is the velocity at the interaction, plus the relaunch of this pulse
        (interferometer.upper_relaunches / lower_relaunches, e.g. by Bloch oscillations, without a laser phase), plus the kick of the pulse:
        Single photon pulses use single_photon_kick_velocity (momentum of the light and conservation of the momentum m v), two-photon pulses p hbar k_eff / m,
        divided by (1 + clock_mass_gain) for the higher mass of the atom in the excited state after the pulse (internal_state_upper_path[index + 2]).
        NOTE: As after the first pulse, this two-photon kick velocity has no Doppler and recoil correction, unlike the wave number of the spatial kick phase
        (doppler_and_mass_corrected_kick_velocity). The difference is of relative order v^2 / c^2.
        The kicked atom is propagated through the first time window (as in the while-loop below), so that atom and absolute time counter stay in sync. """
        if upper_relaunches is not None:
            relaunch_vel = Decimal(upper_relaunches[index + 1])
        else:
            relaunch_vel = Decimal(0)

        if interaction_type[index + 1] == "Single_Photon":
            kick_velocity_upper = (
                next_interaction_velocity_upper
                + relaunch_vel
                + single_photon_kick_velocity(
                    arm = "upper",
                    pulse = index + 1,
                    velocity = next_interaction_velocity_upper
                )
            )

        elif internal_state_upper_path[index + 2] == "e":
            kick_velocity_upper = (
                next_interaction_velocity_upper
                + relaunch_vel
                + trans_momentum_upper_path[index + 1] * Decimal(hbar_over_m * k_effective / (1 + clock_mass_gain))
            )

        else:
            kick_velocity_upper = (
                next_interaction_velocity_upper
                + relaunch_vel
                + trans_momentum_upper_path[index + 1] * Decimal(hbar_over_m * k_effective)
            )

        height_and_velocity = atom_step(
            start_height = next_interaction_height_upper,
            start_velocity = kick_velocity_upper,
            time_step = first_step_upper,
            model = trajectory_gravity_model,
            absolute_time = abs_time_upper,
            additional_acceleration = add_acceleration,
            g = g,
            gravity_gradient = gravity_gradient,
            tungsten_positions = tungsten_positions,
            test_mass = test_mass
        )
        upper_heights_numerics.append([height_and_velocity[0], first_step_upper, internal_state_upper_path[index + 2]])
        upper_velocities_numerics.append(height_and_velocity[1])

        abs_time_upper += first_step_upper

        if lower_relaunches is not None:
            relaunch_vel = Decimal(lower_relaunches[index + 1])
        else:
            relaunch_vel = Decimal(0)

        if interaction_type[index + 1] == "Single_Photon":
            kick_velocity_lower = (
                next_interaction_velocity_lower
                + relaunch_vel
                + single_photon_kick_velocity(
                    arm = "lower",
                    pulse = index + 1,
                    velocity = next_interaction_velocity_lower
                )
            )

        elif internal_state_lower_path[index + 2] == "e":
            kick_velocity_lower = (
                next_interaction_velocity_lower
                + relaunch_vel
                + trans_momentum_lower_path[index + 1] * Decimal(hbar_over_m * k_effective / (1 + clock_mass_gain))
            )

        else:
            kick_velocity_lower = (
                next_interaction_velocity_lower
                + relaunch_vel
                + trans_momentum_lower_path[index + 1] * Decimal(hbar_over_m * k_effective)
            )

        height_and_velocity = atom_step(
            start_height = next_interaction_height_lower,
            start_velocity = kick_velocity_lower,
            time_step = first_step_lower,
            model = trajectory_gravity_model,
            absolute_time = abs_time_lower,
            additional_acceleration = add_acceleration,
            g = g,
            gravity_gradient = gravity_gradient,
            tungsten_positions = tungsten_positions,
            test_mass = test_mass
        )
        lower_heights_numerics.append([height_and_velocity[0], first_step_lower, internal_state_lower_path[index + 2]])
        lower_velocities_numerics.append(height_and_velocity[1])

        abs_time_lower += first_step_lower

        """ Step 2: While-loop propagation through full time windows, until only one more full time window would fit before the next laser pulse starts. """
        while (
            abs_time_upper + time_window <= next_end_of_interval + absolute_time_offset
        ):
            height_and_velocity = atom_step(
                start_height = upper_heights_numerics[-1][0],
                start_velocity = upper_velocities_numerics[-1],
                time_step = time_window,
                model = trajectory_gravity_model,
                absolute_time = abs_time_upper,
                additional_acceleration = add_acceleration,
                g = g,
                gravity_gradient = gravity_gradient,
                tungsten_positions = tungsten_positions,
                test_mass = test_mass
            )
            upper_heights_numerics.append([height_and_velocity[0], time_window, internal_state_upper_path[index + 2]])
            upper_velocities_numerics.append(height_and_velocity[1])
            abs_time_upper += time_window

        while (
            abs_time_lower + time_window <= next_end_of_interval + absolute_time_offset
        ):
            height_and_velocity = atom_step(
                start_height = lower_heights_numerics[-1][0],
                start_velocity = lower_velocities_numerics[-1],
                time_step = time_window,
                model = trajectory_gravity_model,
                absolute_time = abs_time_lower,
                additional_acceleration = add_acceleration,
                g = g,
                gravity_gradient = gravity_gradient,
                tungsten_positions = tungsten_positions,
                test_mass = test_mass
            )
            lower_heights_numerics.append([height_and_velocity[0], time_window, internal_state_lower_path[index + 2]])
            lower_velocities_numerics.append(height_and_velocity[1])
            abs_time_lower += time_window

        """ Step 3: Final propagation step to reach the exact end of the segment, i.e. the emission of the next pulse. Its length is between 0 and time_window.
        Afterwards, the absolute time counters of both arms stand at the nominal time of the next pulse, where the next iteration (or the last pulse) starts. """
        upper_time_till_next_laser_pulse = (next_end_of_interval + absolute_time_offset - abs_time_upper)
        lower_time_till_next_laser_pulse = (next_end_of_interval + absolute_time_offset - abs_time_lower)

        height_and_velocity = atom_step(
            start_height = upper_heights_numerics[-1][0],
            start_velocity = upper_velocities_numerics[-1],
            model = trajectory_gravity_model,
            time_step = upper_time_till_next_laser_pulse,
            absolute_time = abs_time_upper,
            additional_acceleration = add_acceleration,
            g = g,
            gravity_gradient = gravity_gradient,
            tungsten_positions = tungsten_positions,
            test_mass = test_mass
        )
        upper_heights_numerics.append([height_and_velocity[0], upper_time_till_next_laser_pulse, internal_state_upper_path[index + 2]])
        upper_velocities_numerics.append(height_and_velocity[1])
        height_and_velocity = atom_step(
            start_height = lower_heights_numerics[-1][0],
            start_velocity = lower_velocities_numerics[-1],
            model = trajectory_gravity_model,
            time_step = lower_time_till_next_laser_pulse,
            absolute_time = abs_time_lower,
            additional_acceleration = add_acceleration,
            g = g,
            gravity_gradient = gravity_gradient,
            tungsten_positions = tungsten_positions,
            test_mass = test_mass,
        )
        lower_heights_numerics.append([height_and_velocity[0], lower_time_till_next_laser_pulse, internal_state_lower_path[index + 2]])
        lower_velocities_numerics.append(height_and_velocity[1])

        abs_time_upper += upper_time_till_next_laser_pulse
        abs_time_lower += lower_time_till_next_laser_pulse


    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # ~~~ Last laser propagation: Upper/lower atomic path ~~~~
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


    """ The last pulse, e.g. the final beam splitter of a Mach-Zehnder interferometer. We treat it as a middle pulse (see the loop above):
    1. Photon flight to each arm, 2. noise and carrier phase, 3. spatial and temporal kick phase, 4. light travel step.
    Unlike the middle pulses, no segment follows: The propagation after the pulse runs until the detection (see "Last atom propagation" below).
    Indices: trans_momentum_upper_path[-1] is the momentum transfer of the last pulse, internal_state_upper_path[-2] the internal state before it
    and internal_state_upper_path[-1] the one after it (the same for the lower path). """

    """ For the last pulse we now need two relative time counters -- one for each atomic path. Each one counts the light travel time from the emission of the pulse to the interaction
    with its arm (for two-photon pulses: the flight of laser 1 via the mirror). Without the finite speed of light, both stay zero. """
    relative_time_counter_upper_path = Decimal(0)
    relative_time_counter_lower_path = Decimal(0)

    """ UPPER PATH CALCULATION """

    """ State of the upper arm at the emission of the pulse: the end of the last segment. The emission time is the nominal pulse time, the same for both arms (see the middle pulses). """
    atom_height_upper_path_before = upper_heights_numerics[-1][0]
    atom_vel_upper_path_before = upper_velocities_numerics[-1]
    emission_time_upper = abs_time_upper

    if include_FSL_contribution:
        """ Gravitational Wave Analysis:
        All heights are stretched by (1 + h(t) / 2) at the emission time, as for the middle pulses. The stretched height virtual_upper_atomic_height of the atom
        is only used to find the light travel time; the interaction height below is computed from the unstretched height atom_height_upper_path_before. """
        current_lower_laser_height = lower_laser_height * (Decimal(1) + GW_strain(gw = gw, time = abs_time_upper) / 2)
        current_upper_laser_height = upper_laser_height * (Decimal(1) + GW_strain(gw = gw, time = abs_time_upper) / 2)

        virtual_upper_atomic_height = atom_height_upper_path_before * (Decimal(1) + GW_strain(gw = gw, time = abs_time_upper) / 2)

        """ Flight time of laser 1 over the full (stretched) baseline, from the upper laser down to the retro-reflection mirror. Only two-photon pulses use it below;
        single photon pulses travel directly from their laser to the atom. """
        time_duration_photon_baseline = propagation_time_photon_full_baseline(
            height_upper = current_upper_laser_height,
            height_lower = current_lower_laser_height,
        )

        if interaction_type[-1] == "Two_Photon":
            """ To calculate the interaction times, one needs to know the interaction process.
            If this is a two-photon process, laser 1 first travels the full baseline from the upper laser down to the mirror and then back up to the atom.
            We therefore start by adding the flight time over the baseline to both time counters of the upper arm (relative and absolute). """
            relative_time_counter_upper_path += time_duration_photon_baseline
            abs_time_upper += time_duration_photon_baseline

            """ Then we can calculate the atom's position and velocity at the time when the photon reaches the lower mirror (one step from the stretched height, as for the middle pulses). """
            height_and_velocity = light_travel_step(
                start_height = virtual_upper_atomic_height,
                start_velocity = atom_vel_upper_path_before,
                model = trajectory_gravity_model,
                time_step = relative_time_counter_upper_path,
                absolute_time = abs_time_upper - relative_time_counter_upper_path,
                additional_acceleration = add_acceleration,
                g = g,
                gravity_gradient = gravity_gradient,
                tungsten_positions = tungsten_positions,
                test_mass = test_mass,
            )
            atom_height_upper_path = height_and_velocity[0]
            atom_vel_upper_path = height_and_velocity[1]

            """ Lower laser height (the mirror) at the time of the reflection, as for the middle pulses. """
            current_lower_laser_height = lower_laser_height * (Decimal(1) + GW_strain(gw = gw, time = abs_time_upper) / 2)

            """ Now the photon travels from the lower mirror up to the atom, which takes some additional time depending on the atom's position and velocity at this time.
            We add it to both time counters of the upper arm. """
            time_delta = photon_atom_interaction_time(
                photon_start_height = current_lower_laser_height,
                light_direction = "up",
                target_height = atom_height_upper_path,
                target_velocity = atom_vel_upper_path,
                trajectory_gravity_model = trajectory_gravity_model,
                absolute_time = abs_time_upper,
                add_acceleration = add_acceleration,
                g = g,
                gravity_gradient = gravity_gradient,
                tungsten_positions = tungsten_positions,
                test_mass = test_mass,
            )


            relative_time_counter_upper_path += time_delta
            abs_time_upper += time_delta

        elif interaction_type[-1] == "Single_Photon":
            """ In a single photon process, the photon travels directly from the upper laser down to the atom or from the lower laser up to the atom, depending on the light direction of this pulse.
            Note that the light direction is not the direction of the atomic kick: Stimulated emission kicks the atom against the light.
            The photon starts at the emission of the pulse, when the atom is at its (stretched) height at the end of the last segment. We add the travel time to both time counters of the upper arm. """
            atom_height = virtual_upper_atomic_height
            atom_vel = atom_vel_upper_path_before

            if laser_direction[-1] == "down":
                """ The photon travels from the upper laser down to the atom, which takes some time depending on the atom's position and velocity at this time. """
                time_delta = photon_atom_interaction_time(
                    photon_start_height = current_upper_laser_height,
                    light_direction = "down",
                    target_height = atom_height,
                    target_velocity = atom_vel,
                    trajectory_gravity_model = trajectory_gravity_model,
                    absolute_time = abs_time_upper,
                    add_acceleration = add_acceleration,
                    g = g,
                    gravity_gradient = gravity_gradient,
                    tungsten_positions = tungsten_positions,
                    test_mass = test_mass,
                )

                relative_time_counter_upper_path += time_delta
                abs_time_upper += time_delta



            elif laser_direction[-1] == "up":
                """ The photon travels from the lower laser up to the atom, which takes some time depending on the atom's position and velocity at this time. """
                time_delta = photon_atom_interaction_time(
                    photon_start_height = current_lower_laser_height,
                    light_direction = "up",
                    target_height = atom_height,
                    target_velocity = atom_vel,
                    trajectory_gravity_model = trajectory_gravity_model,
                    absolute_time = abs_time_upper,
                    add_acceleration = add_acceleration,
                    g = g,
                    gravity_gradient = gravity_gradient,
                    tungsten_positions = tungsten_positions,
                    test_mass = test_mass,
                )

                relative_time_counter_upper_path += time_delta
                abs_time_upper += time_delta



            else:
                raise ValueError("Single photon pulse without light direction. Set the direction of its LightPulse.")

        """ Now we know that the travel time of the photon(s) of the last pulse to the upper arm took relative_time_counter_upper_path seconds.
        From this we can calculate the atom's position and velocity at the time of the last interaction: one light_travel_step from the unstretched height at the emission,
        starting at the emission time, as for the middle pulses (see there). """

        height_and_velocity = light_travel_step(
            start_height = atom_height_upper_path_before,
            start_velocity = atom_vel_upper_path_before,
            model = trajectory_gravity_model,
            time_step = relative_time_counter_upper_path,
            absolute_time = abs_time_upper - relative_time_counter_upper_path,
            additional_acceleration = add_acceleration,
            g = g,
            gravity_gradient = gravity_gradient,
            tungsten_positions = tungsten_positions,
            test_mass = test_mass,
        )
        last_interaction_height_upper = height_and_velocity[0]
        last_interaction_velocity_upper = height_and_velocity[1]

    else:
        """ Without the finite speed of light, the pulse interacts with the arm at the nominal pulse time, i.e. at the end of the last segment. """
        last_interaction_height_upper = Decimal(atom_height_upper_path_before)
        last_interaction_velocity_upper = Decimal(atom_vel_upper_path_before)

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # ~~~~~ Mirror Jitter Last Interaction Upper Path ~~~~~
    # ~~~ Laser Phase Noise Last Interaction Upper Path ~~~
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    """ All noise contributions of the last pulse to the upper arm and its carrier phase, as for the middle pulses: The upper arm enters kick_phase_jitter and laser_carrier_kick_phase
    (upper minus lower arm) with a plus sign. """

    """ Doppler parameter v / c of the laser frequency of the pulse, the same for both arms and both ensembles (see doppler_shift_pulse). """
    doppler_shift_upper = doppler_shift_pulse[-1]

    if mirror_jitter_bool and interaction_type[-1] == "Two_Photon":
        """ Mirror jitter, only for two-photon pulses: 2 p k_1 x at the reflection time of laser 1, as for the middle pulses. """
        jitter = Decimal(
            create_displacement_noise_at_time(
                random_phases = random_phases_mirror_jitter,
                time = mirror_reflection_time(emission_time = emission_time_upper)
            )
        )

        k_vector_reflected_beam = k_vector_1 * (1 + doppler_shift_upper)
        kick_phase_jitter += (
            2 * trans_momentum_upper_path[-1] * k_vector_reflected_beam * jitter
        )

    if laser_phase_noise_bool:
        """ Laser phase noise of the emission time, see laser_phase_noise_kick (for two-photon pulses with the emission time of laser 2 of this arm). """
        kick_phase_jitter += laser_phase_noise_kick(
            pulse = -1,
            momentum_transfer = trans_momentum_upper_path[-1],
            emission_time = emission_time_upper,
            travel_time_laser_1 = relative_time_counter_upper_path,
            interaction_height = last_interaction_height_upper
        )

    """ Carrier phase of the laser at the emission, see laser_carrier_phase. """
    laser_carrier_kick_phase += laser_carrier_phase(
        arm = "upper",
        pulse = -1,
        emission_time = emission_time_upper
    )

    """
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    ~~~ Setback everything to calculate the lower path independently now. ~~~
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    """

    """ LOWER PATH CALCULATION """

    """ The same as for the upper path above, now for the lower arm with its own time counters. The lower arm starts at the same emission time,
    since both arms end the last segment at the nominal pulse time. """
    atom_height_lower_path_before = lower_heights_numerics[-1][0]
    atom_vel_lower_path_before = lower_velocities_numerics[-1]
    emission_time_lower = abs_time_lower

    if include_FSL_contribution:
        """ Gravitational Wave Analysis:
        All heights are stretched by (1 + h(t) / 2) at the emission time, as for the upper path. Since the emission time is the same, the laser heights are the same as there.
        The stretched height virtual_lower_atomic_height of the atom is only used to find the light travel time. """
        current_lower_laser_height = lower_laser_height * (Decimal(1) + GW_strain(gw = gw, time = abs_time_lower) / 2)
        current_upper_laser_height = upper_laser_height * (Decimal(1) + GW_strain(gw = gw, time = abs_time_lower) / 2)

        virtual_lower_atomic_height = atom_height_lower_path_before * (Decimal(1) + GW_strain(gw = gw, time = abs_time_lower) / 2)

        """ Flight time of laser 1 over the full (stretched) baseline, from the upper laser down to the retro-reflection mirror. Only two-photon pulses use it below. """
        time_duration_photon_baseline = propagation_time_photon_full_baseline(
            height_upper = current_upper_laser_height,
            height_lower = current_lower_laser_height,
        )

        if interaction_type[-1] == "Two_Photon":
            """ Two-photon process: Laser 1 first travels the full baseline from the upper laser down to the mirror and then back up to the atom.
            We therefore start by adding the flight time over the baseline to both time counters of the lower arm (relative and absolute). """
            relative_time_counter_lower_path += time_duration_photon_baseline
            abs_time_lower += time_duration_photon_baseline

            """ Then we can calculate the atom's position and velocity at the time when the photon reaches the lower mirror (one step from the stretched height, as for the upper path). """
            height_and_velocity = light_travel_step(
                start_height = virtual_lower_atomic_height,
                start_velocity = atom_vel_lower_path_before,
                model = trajectory_gravity_model,
                time_step = relative_time_counter_lower_path,
                absolute_time = abs_time_lower - relative_time_counter_lower_path,
                additional_acceleration = add_acceleration,
                g = g,
                gravity_gradient = gravity_gradient,
                tungsten_positions = tungsten_positions,
                test_mass = test_mass,
            )
            atom_height_lower_path = height_and_velocity[0]
            atom_vel_lower_path = height_and_velocity[1]

            """ Lower laser height (the mirror) at the time of the reflection, as for the upper path. """
            current_lower_laser_height = lower_laser_height * (Decimal(1) + GW_strain(gw = gw, time = abs_time_lower) / 2)

            """ Now the photon travels from the lower mirror up to the atom. We add this time to both time counters of the lower arm, as for the upper path. """
            time_delta = photon_atom_interaction_time(
                photon_start_height = current_lower_laser_height,
                light_direction = "up",
                target_height = atom_height_lower_path,
                target_velocity = atom_vel_lower_path,
                trajectory_gravity_model = trajectory_gravity_model,
                absolute_time = abs_time_lower,
                add_acceleration = add_acceleration,
                g = g,
                gravity_gradient = gravity_gradient,
                tungsten_positions = tungsten_positions,
                test_mass = test_mass,
            )

            relative_time_counter_lower_path += time_delta
            abs_time_lower += time_delta



        elif interaction_type[-1] == "Single_Photon":
            """ In a single photon process, the photon travels directly from its laser to the atom, depending on the light direction of this pulse (see the upper path).
            It starts at the emission of the pulse, when the atom is at its (stretched) height at the end of the last segment. """
            atom_height = virtual_lower_atomic_height
            atom_vel = atom_vel_lower_path_before

            if laser_direction[-1] == "down":
                """ The photon travels from the upper laser down to the atom, which takes some time depending on the atom's position and velocity at this time. """
                time_delta = photon_atom_interaction_time(
                    photon_start_height = current_upper_laser_height,
                    light_direction = "down",
                    target_height = atom_height,
                    target_velocity = atom_vel,
                    trajectory_gravity_model = trajectory_gravity_model,
                    absolute_time = abs_time_lower,
                    add_acceleration = add_acceleration,
                    g = g,
                    gravity_gradient = gravity_gradient,
                    tungsten_positions = tungsten_positions,
                    test_mass = test_mass,
                )

                relative_time_counter_lower_path += time_delta
                abs_time_lower += time_delta

            elif laser_direction[-1] == "up":
                """ The photon travels from the lower laser up to the atom, which takes some time depending on the atom's position and velocity at this time. """
                time_delta = photon_atom_interaction_time(
                    photon_start_height = current_lower_laser_height,
                    light_direction = "up",
                    target_height = atom_height,
                    target_velocity = atom_vel,
                    trajectory_gravity_model = trajectory_gravity_model,
                    absolute_time = abs_time_lower,
                    add_acceleration = add_acceleration,
                    g = g,
                    gravity_gradient = gravity_gradient,
                    tungsten_positions = tungsten_positions,
                    test_mass = test_mass,
                )

                relative_time_counter_lower_path += time_delta
                abs_time_lower += time_delta


            else:
                raise ValueError("Single photon pulse without light direction. Set the direction of its LightPulse.")

        """ Now we know that the travel time of the photon(s) of the last pulse to the lower arm took relative_time_counter_lower_path seconds.
        From this we can calculate the atom's position and velocity at the time of the last interaction (see the NOTE for the middle pulses). """

        height_and_velocity = light_travel_step(
            start_height = atom_height_lower_path_before,
            start_velocity = atom_vel_lower_path_before,
            model = trajectory_gravity_model,
            time_step = relative_time_counter_lower_path,
            absolute_time = abs_time_lower - relative_time_counter_lower_path,
            additional_acceleration = add_acceleration,
            g = g,
            gravity_gradient = gravity_gradient,
            tungsten_positions = tungsten_positions,
            test_mass = test_mass,
        )
        last_interaction_height_lower = height_and_velocity[0]
        last_interaction_velocity_lower = height_and_velocity[1]

    else:
        """ Without the finite speed of light, the pulse interacts with the arm at the nominal pulse time, i.e. at the end of the last segment. """
        last_interaction_height_lower = Decimal(atom_height_lower_path_before)
        last_interaction_velocity_lower = Decimal(atom_vel_lower_path_before)

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # ~~~~~ Mirror Jitter Last Interaction Lower Path ~~~~~
    # ~~~ Laser Phase Noise Last Interaction Lower Path ~~~
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    """ All noise contributions of the last pulse to the lower arm and its carrier phase, as for the middle pulses: The lower arm enters kick_phase_jitter and laser_carrier_kick_phase
    (upper minus lower arm) with a minus sign. """

    """ Doppler parameter v / c of the laser frequency of the pulse, the same as for the upper arm (see doppler_shift_pulse). """
    doppler_shift_lower = doppler_shift_pulse[-1]

    if mirror_jitter_bool and interaction_type[-1] == "Two_Photon":
        """ Mirror jitter at the reflection time of laser 1, the same time as for the upper arm (see the middle pulses). """
        jitter = Decimal(
            create_displacement_noise_at_time(
                random_phases = random_phases_mirror_jitter,
                time = mirror_reflection_time(emission_time = emission_time_lower)
            )
        )

        k_vector_reflected_beam = k_vector_1 * (1 + doppler_shift_lower)

        kick_phase_jitter += (- 2 * trans_momentum_lower_path[-1] * k_vector_reflected_beam * jitter)

    if laser_phase_noise_bool:
        """ Laser phase noise of the emission time, with a minus sign for the lower arm, see laser_phase_noise_kick and the middle pulses. """
        kick_phase_jitter += - laser_phase_noise_kick(
            pulse = -1,
            momentum_transfer = trans_momentum_lower_path[-1],
            emission_time = emission_time_lower,
            travel_time_laser_1 = relative_time_counter_lower_path,
            interaction_height = last_interaction_height_lower
        )

    """ Carrier phase of the laser at the emission, with a minus sign for the lower arm, see laser_carrier_phase. """
    laser_carrier_kick_phase += - laser_carrier_phase(
        arm = "lower",
        pulse = -1,
        emission_time = emission_time_lower
    )

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # ~~~ Imprinted Laser Phase ~~~~
    # ~~~ ("Spatial Kick Phase") ~~~
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    """ The last pulse imprints the spatial part of its laser phase on each arm, as the other pulses. """

    if interaction_type[-1] == "Single_Photon":
        """ Single photon pulse: the laser phase of the light, see single_photon_spatial_kick_phase. """
        upper_spatial_kick_phase_list.append(
            single_photon_spatial_kick_phase(
                arm = "upper",
                pulse = -1,
                interaction_height = last_interaction_height_upper
            )
        )
        lower_spatial_kick_phase_list.append(
            single_photon_spatial_kick_phase(
                arm = "lower",
                pulse = -1,
                interaction_height = last_interaction_height_lower
            )
        )

    else:
        """ Two-photon pulse: Velocity change of each arm by the last pulse, i.e. momentum transfer times the Doppler and mass corrected kick velocity per hbar k_eff
        (doppler_and_mass_corrected_kick_velocity) at the reference velocity of the pulse, with the mass of the internal state after the pulse (internal_state_upper_path[-1]).
        Divided by hbar / m, it is the corrected wave number p k of the spatial kick phase below. """
        last_spatial_kick_phase_laser_contribution_Doppler_corrected_upper = (
            trans_momentum_upper_path[-1]
            * doppler_and_mass_corrected_kick_velocity(
                vel = reference_velocity_pulse[-1],
                internal_state = internal_state_upper_path[-1]
            ).normalize()
        )
        last_spatial_kick_phase_laser_contribution_Doppler_corrected_lower = (
            trans_momentum_lower_path[-1]
            * doppler_and_mass_corrected_kick_velocity(
                vel = reference_velocity_pulse[-1],
                internal_state = internal_state_lower_path[-1]
            ).normalize()
        )

        """ The last laser pulse imprints the spatial phase p k (z - z_mirror) on the atoms, with the height of each arm above the mirror as the light measures it
        (see two_photon_height_above_mirror, as for the middle pulses).
        Note (previous version): The heights were last_interaction_height_upper / lower - laser_reference_height(pulse = len(interaction_type) - 1), which a gravitational wave did not change. """
        last_height_above_mirror_upper = two_photon_height_above_mirror(
            travel_time_laser_1 = relative_time_counter_upper_path,
            interaction_height = last_interaction_height_upper,
            emission_time = emission_time_upper
        )
        last_height_above_mirror_lower = two_photon_height_above_mirror(
            travel_time_laser_1 = relative_time_counter_lower_path,
            interaction_height = last_interaction_height_lower,
            emission_time = emission_time_lower
        )

        upper_spatial_kick_phase_list.append(
            last_height_above_mirror_upper.normalize()
            * last_spatial_kick_phase_laser_contribution_Doppler_corrected_upper.normalize()
            / hbar_over_m
        )
        lower_spatial_kick_phase_list.append(
            last_height_above_mirror_lower.normalize()
            * last_spatial_kick_phase_laser_contribution_Doppler_corrected_lower.normalize()
            / hbar_over_m
        )

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # ~~~ Photon Flight Times ~~~
    # ~~~ Temporal Kick Phase ~~~
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~

    if include_FSL_contribution:
        """ Light travel times of both arms, counted from the emission of the pulse (as for the middle pulses):
        travel_time_laser_1: flight of the light to the arm, i.e. its relative time counter (two-photon pulses: laser 1 from the upper laser down to the mirror and back up to the atom).
        Both types of pulses use it for the light travel step below.
        travel_time_laser_2_Doppler: flight of laser 2 from the upper laser down to the atom.
        travel_time_laser_2: delay of the emission of laser 2 after laser 1, s.t. both beams meet at the atom.
        The times of laser 2 are only used by two-photon pulses. current_upper_laser_height is the one of the lower path calculation above;
        both paths take it at the same emission time, so it is the same for both arms.
        Without the finite speed of light, the light reaches the atoms at the emission, and neither the temporal kick phase nor the light travel step is added. """
        travel_time_laser_1_upper = relative_time_counter_upper_path
        travel_time_laser_2_Doppler_upper = (current_upper_laser_height - last_interaction_height_upper) / c

        travel_time_laser_2_upper = (travel_time_laser_1_upper - travel_time_laser_2_Doppler_upper)

        travel_time_laser_1_lower = relative_time_counter_lower_path
        travel_time_laser_2_Doppler_lower = (current_upper_laser_height - last_interaction_height_lower) / c  # Note that the upper laser height is used here, since the photon from laser 2 always starts from the upper laser.

        travel_time_laser_2_lower = (travel_time_laser_1_lower - travel_time_laser_2_Doppler_lower)

        """ We store the temporal kick phase (i.e. the wt part of the phase imprint) for both paths in the following variables. """
        upper_imprinted_temporal_phase = Decimal(0)
        lower_imprinted_temporal_phase = Decimal(0)

        """ Denote the overall minus sign in the "temporal kick phase" here, since the phase of an EM field is given by +- k z - w t with w = |k| c. """
        if interaction_type[-1] == "Two_Photon":
            """ In this two-photon case, both light fields need to be considered. """

            """ Comment on Doppler shift convention: Laser one travels up (after reflection) and laser two travels down.
            The signs for the Doppler effect are therefore positive for laser one and negative for laser two.
            Because laser one has a positive k vector (traveling upwards), atoms with positive velocity are "moving away" from the light field -- hence the atoms see a lower frequency of the light field one.
            The light field is therefore detuned in the opposite direction, i.e. it is tuned with a positive Doppler shift: Laser 1 has the frequency k_1 c (1 + v / c), laser 2 the frequency k_2 c (1 - v / c), with the reference velocity v of the pulse (see doppler_shift_pulse).
            For the second laser it is the other way around. And with an additional global minus sign, because the photon is emitted into the light field, the phase is therefore subtracted from the atom.
            If the atom is kicked downwards, this is taken into account by the trans_momentum variables -- emission and absorption then switch roles.
            The Doppler parameter v / c of the pulse is the same for both arms (doppler_shift_upper = doppler_shift_lower). """

            # ~~~~~~~~~~~~~~~~~~
            # ~~~ Upper Path ~~~
            # ~~~~~~~~~~~~~~~~~~

            # Laser 1: Travels down and then up to the atom. For its whole travel time it is Doppler detuned.
            upper_imprinted_temporal_phase += (
                - trans_momentum_upper_path[-1] * travel_time_laser_1_upper * k_vector_1 * (1 + doppler_shift_upper) * c
            )

            # Laser 2: Two contributions, the delay of its emission (no Doppler detuning) and its flight down to the atom (with Doppler detuning).
            upper_imprinted_temporal_phase += (
                trans_momentum_upper_path[-1] * travel_time_laser_2_upper * k_vector_2 * c
            )

            upper_imprinted_temporal_phase += (
                trans_momentum_upper_path[-1] * travel_time_laser_2_Doppler_upper * k_vector_2 * (1 - doppler_shift_upper) * c
            )

            # ~~~~~~~~~~~~~~~~~~
            # ~~~ Lower Path ~~~
            # ~~~~~~~~~~~~~~~~~~

            # Laser 1: Travels down and then up to the atom. For its whole travel time it is Doppler detuned.
            lower_imprinted_temporal_phase += (
                - trans_momentum_lower_path[-1] * travel_time_laser_1_lower * k_vector_1 * (1 + doppler_shift_lower) * c
            )

            # Laser 2: Two contributions, the delay of its emission (no Doppler detuning) and its flight down to the atom (with Doppler detuning).
            lower_imprinted_temporal_phase += (
                trans_momentum_lower_path[-1] * travel_time_laser_2_lower * k_vector_2 * c
            )

            lower_imprinted_temporal_phase += (
                trans_momentum_lower_path[-1] * travel_time_laser_2_Doppler_lower * k_vector_2 * (1 - doppler_shift_lower) * c
            )

        elif interaction_type[-1] == "Single_Photon":
            """ Single photon pulse: Each arm picks up the temporal part of the laser phase of the light travelling in the direction laser_direction[-1], see single_photon_temporal_kick_phase.
            Absorption (g -> e) and stimulated emission (e -> g) differ in the sign of the momentum transfer relative to the light direction. """
            upper_imprinted_temporal_phase += single_photon_temporal_kick_phase(
                arm = "upper",
                pulse = -1,
                interaction_height = last_interaction_height_upper
            )
            lower_imprinted_temporal_phase += single_photon_temporal_kick_phase(
                arm = "lower",
                pulse = -1,
                interaction_height = last_interaction_height_lower
            )

        """ Append the temporal kick phases to their respective lists. """
        upper_temporal_kick_phase_list.append(
            upper_imprinted_temporal_phase
        )

        lower_temporal_kick_phase_list.append(
            lower_imprinted_temporal_phase
        )

        """ Light travel step of the last pulse: Each arm moves freely from the emission of the pulse to its interaction (time step travel_time_laser_1 of the arm),
        still in the internal state before the last pulse, internal_state_upper_path[-2] / internal_state_lower_path[-2].
        The propagation phase integrates the Lagrangian along this step as well (as for the middle pulses). The new height and velocity are last_interaction_height_upper / lower
        and the velocity at the interaction (light_travel_step with the same start, velocity, step and time). The stored velocity is not used further: The propagation until the detection
        starts from the velocity at the interaction plus the kick (see "Last atom propagation" below).
        Note (previous version): The stored velocity used the acceleration at the height after the step (semi-implicit Euler).

        Note (previous version): The internal state was taken as internal_state_upper_path[index + 2] / internal_state_lower_path[index + 2], with index left over from the loop
        of the middle pulses. With middle pulses, index + 2 = len(internal_state_upper_path) - 2, i.e. the same state [-2]. Without middle pulses (two pulses only),
        the loop does not run and index was left over from an earlier loop over the pulses, s.t. index + 2 was out of range: With the finite speed of light,
        two-pulse interferometers raised an IndexError. """
        height_and_velocity = light_travel_step(
            start_height = upper_heights_numerics[-1][0],
            start_velocity = upper_velocities_numerics[-1],
            model = trajectory_gravity_model,
            time_step = travel_time_laser_1_upper,
            absolute_time = abs_time_upper - travel_time_laser_1_upper,
            additional_acceleration = add_acceleration,
            g = g,
            gravity_gradient = gravity_gradient,
            tungsten_positions = tungsten_positions,
            test_mass = test_mass,
        )
        upper_heights_numerics.append([height_and_velocity[0], travel_time_laser_1_upper, internal_state_upper_path[-2]])
        upper_velocities_numerics.append(height_and_velocity[1])
        height_and_velocity = light_travel_step(
            start_height = lower_heights_numerics[-1][0],
            start_velocity = lower_velocities_numerics[-1],
            model = trajectory_gravity_model,
            time_step = travel_time_laser_1_lower,
            absolute_time = abs_time_lower - travel_time_laser_1_lower,
            additional_acceleration = add_acceleration,
            g = g,
            gravity_gradient = gravity_gradient,
            tungsten_positions = tungsten_positions,
            test_mass = test_mass,
        )
        lower_heights_numerics.append([height_and_velocity[0], travel_time_laser_1_lower, internal_state_lower_path[-2]])
        lower_velocities_numerics.append(height_and_velocity[1])

        # The absolute time counters already contain the photon travel time (see the photon timing of the last pulse above), as for the other pulses.
        # Adding it a second time would let both arms end at different times for detection_time > 0. Both arms have to end at the same time, also since action_per_mass leaves out
        # the constant rest energy - m c^2, which only cancels for equal end times (with a difference dt, it would add m c^2 dt / hbar).

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # ~~~ Last atom propagation ~~~
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    """ Detection and phase assembly. After the last pulse, both arms move freely until the detection. We
    1. kick both arms with the momentum transfer of the last pulse (output velocities),
    2. propagate both arms until the common detection time (propagate_until_detection),
    3. check that both arms stayed between the lasers (AtomOutsideBaselineError),
    4. and assemble the phase, upper minus lower arm: the kick phase from the laser phases stored at all pulses, the separation phase from both arms at the detection
    and the propagation phase from the stored trajectories (action_per_mass). """

    """ Step length of the propagation until the detection. time_intervals has one entry per interval between two consecutive pulses and none after the last pulse,
    so we take the step length of the last interval of the given interferometer, last_interval_length / time_discretization. Without split LMT pulses, the steps after
    the last pulse are therefore as long as the ones before it. With split LMT pulses, last_interval_length is the last interval of the given interferometer,
    not the short interval within the split sequence of the last pulse (see split_lmt_pulses). """
    last_interval_length = original_interval_lengths[-1]
    time_window = last_interval_length / time_discretization

    """ Velocities directly after the last pulse: the velocity of each arm at its interaction plus the kick of the last pulse. The separation phase needs them for every
    detection time, also if there is no further propagation (detection_time = 0 without the finite speed of light).
    Single photon pulses: see single_photon_kick_velocity (momentum conservation with the mass before and after the pulse).
    Two-photon pulses: p hbar k_eff / m, with the mass m (1 + clock_mass_gain) in the excited state.
    NOTE: The two-photon branches take the mass from the state before the last pulse (internal_state_upper_path[-2]); the first and middle pulses, and the spatial kick phase
    of the last pulse, take it from the state after the pulse. Both agree for two-photon pulses without a change of the internal state (Bragg). For a two-photon pulse
    with a state change (Raman) and clock_mass_gain != 0, the kick here uses the mass before the pulse instead of the one after it. Unlike single_photon_kick_velocity,
    none of the two-photon kicks conserves the momentum m v if the mass changes (the term - v (m' - m) / m' is missing). Both effects are of order clock_mass_gain
    (3.5e-16 for the Rb hyperfine splitting of 6.8 GHz) times the kick velocity or the velocity of the arm. """
    if interaction_type[-1] == "Single_Photon":
        output_velocity_upper = last_interaction_velocity_upper + single_photon_kick_velocity(
            arm = "upper",
            pulse = -1,
            velocity = last_interaction_velocity_upper
        )

    elif internal_state_upper_path[-2] == "e":
        output_velocity_upper = last_interaction_velocity_upper + trans_momentum_upper_path[-1] * Decimal(hbar_over_m * k_effective / (1 + clock_mass_gain))

    else:
        output_velocity_upper = last_interaction_velocity_upper + trans_momentum_upper_path[-1] * Decimal(hbar_over_m * k_effective)

    if interaction_type[-1] == "Single_Photon":
        output_velocity_lower = last_interaction_velocity_lower + single_photon_kick_velocity(
            arm = "lower",
            pulse = -1,
            velocity = last_interaction_velocity_lower
        )

    elif internal_state_lower_path[-2] == "e":
        output_velocity_lower = last_interaction_velocity_lower + trans_momentum_lower_path[-1] * Decimal(hbar_over_m * k_effective / (1 + clock_mass_gain))

    else:
        output_velocity_lower = last_interaction_velocity_lower + trans_momentum_lower_path[-1] * Decimal(hbar_over_m * k_effective)

    """ State directly after the last pulse: No time passes (a step of length 0 at the interaction height), but the stored velocity includes the momentum transfer
    of the last pulse, and the internal state is the one after the last pulse. The propagation until the detection starts from this entry. """
    upper_heights_numerics.append([last_interaction_height_upper, Decimal(0), internal_state_upper_path[-1]])
    upper_velocities_numerics.append(output_velocity_upper)
    lower_heights_numerics.append([last_interaction_height_lower, Decimal(0), internal_state_lower_path[-1]])
    lower_velocities_numerics.append(output_velocity_lower)

    """ Detection: Both arms end at the same time, detection_time after the interaction of the later arm with the last pulse. The earlier arm catches up with the later one,
    i.e. the arms are only propagated forwards. upper_duration and lower_duration are the sums of all steps of each arm, i.e. the times since the emission of the first pulse
    (absolute_time_offset). With the finite speed of light, they include the light travel times and differ by the difference of the light travel times of the last pulse;
    without it, they are equal. Both arms have to end at the same time: The separation phase compares both arms at one time, and action_per_mass leaves out
    the constant rest energy - m c^2, which only cancels for equal end times (see there). """
    upper_duration = sum((entry[1] for entry in upper_heights_numerics), Decimal(0))
    lower_duration = sum((entry[1] for entry in lower_heights_numerics), Decimal(0))
    end_of_propagation = max(upper_duration, lower_duration) + detection_time

    def propagate_until_detection(
        heights: list[list],  # Height list of the arm: [height, time window, internal state] per step.
        velocities: list[Decimal],  # Velocity list of the arm.
        absolute_time: Decimal,  # Absolute time at the start of the propagation.
        remaining_time: Decimal,  # Time until the detection.
        internal_state: str,  # Internal state after the last pulse.
    ) -> Decimal:

        """ Appends the propagation of one arm until the detection to its height and velocity lists and returns the absolute time at the detection.
        As in the free propagation between the pulses, each step moves the atom on the parabola of atom_step (acceleration at the start of the step) and updates
        the velocity with the mean of the accelerations at both ends of the step (velocity Verlet). All steps are time_window long, except the last one,
        which ends exactly at the detection. The internal state does not change after the last pulse.
        If time_window is zero (a last interval of length zero), we take the whole remaining time as one step, since the loop would not end otherwise. """
        while remaining_time > 0:
            step = min(time_window, remaining_time) if time_window > 0 else remaining_time
            height_and_velocity = atom_step(
                start_height = heights[-1][0],
                start_velocity = velocities[-1],
                model = trajectory_gravity_model,
                time_step = step,
                absolute_time = absolute_time,
                additional_acceleration = add_acceleration,
                g = g,
                gravity_gradient = gravity_gradient,
                tungsten_positions = tungsten_positions,
                test_mass = test_mass,
            )
            height = height_and_velocity[0]
            velocity = height_and_velocity[1]
            heights.append([height, step, internal_state])
            velocities.append(velocity)
            absolute_time += step
            remaining_time -= step

        return absolute_time

    """ Each arm is propagated from the end of its last step to end_of_propagation. The returned absolute times at the detection are not used further:
    action_per_mass counts the time from absolute_time_offset along the stored steps. """
    abs_time_upper = propagate_until_detection(
        heights = upper_heights_numerics,
        velocities = upper_velocities_numerics,
        absolute_time = abs_time_upper,
        remaining_time = end_of_propagation - upper_duration,
        internal_state = internal_state_upper_path[-1],
    )
    abs_time_lower = propagate_until_detection(
        heights = lower_heights_numerics,
        velocities = lower_velocities_numerics,
        absolute_time = abs_time_lower,
        remaining_time = end_of_propagation - lower_duration,
        internal_state = internal_state_lower_path[-1],
    )

    """ Both arms have to stay between the lower laser (or the retro-reflection mirror) and the upper laser until the detection, else we raise an AtomOutsideBaselineError.
    Outside, the light cannot reach the atoms, so the phase has no meaning. With the finite speed of light, photon_atom_interaction_time already stops the calculation
    at a pulse that cannot reach an atom; this check also covers the calculation without it, the propagation between the pulses and the propagation until the detection.
    We check initial_height and the heights at the ends of all steps. Since the acceleration points down, the lowest point of a step is one of its ends. The highest point
    can lie above both ends by up to g h^2 / 8 (h: length of the step), i.e. 1.2e-6 m for h = 1 ms; the check does not resolve this. """
    for arm, heights in (("upper", upper_heights_numerics), ("lower", lower_heights_numerics)):
        lowest_height = min([initial_height] + [entry[0] for entry in heights])
        highest_height = max([initial_height] + [entry[0] for entry in heights])
        if lowest_height < lower_laser_height or highest_height > upper_laser_height:
            raise AtomOutsideBaselineError(
                f"The {arm} arm moves between z = {float(lowest_height):.6g} m and z = {float(highest_height):.6g} m and leaves the baseline between the lasers "
                f"at z = {lower_laser_height} m and z = {upper_laser_height} m. Change the launch, the pulse separations or the lasers (lower_laser_height, baseline)."
            )

    # ~~~~~~~~~~~~~~~~~~
    # ~~~ Kick phase ~~~
    # ~~~~~~~~~~~~~~~~~~

    """ Kick phase: the laser phases imprinted on both arms at all pulses, upper minus lower arm.
    Temporal part (- w t of the light, see the temporal kick phases of the pulses): only with the finite speed of light. Without it, both lists are empty and the sum is zero. """
    temporal_kick_phase = sum(upper_temporal_kick_phase_list) - sum(lower_temporal_kick_phase_list)

    """ Spatial part (k z at the interaction heights, see the spatial kick phases of the pulses). """
    spatial_kick_phase = sum(upper_spatial_kick_phase_list) - sum(lower_spatial_kick_phase_list)

    """ kick_phase_jitter collects the noise of all pulses (mirror jitter and laser phase noise), already as upper minus lower arm. """

    """ The kick phase also holds the carrier phase of the lasers at the emissions (laser_carrier_kick_phase, see laser_carrier_phase).
    Note (previous version): It was spatial_kick_phase + temporal_kick_phase + kick_phase_jitter, i.e. the laser phase at each emission was zero. """
    full_kick_phase = spatial_kick_phase + temporal_kick_phase + laser_carrier_kick_phase + kick_phase_jitter

    # ~~~~~~~~~~~~~~~~~~~~~~~~
    # ~~~ Separation phase ~~~
    # ~~~~~~~~~~~~~~~~~~~~~~~~

    """ Separation phase: At the detection, the arms are at different heights z_upper and z_lower. Each wave packet carries the phase p (z - z_arm) / hbar relative to its center,
    and we compare both at the midpoint (z_upper + z_lower) / 2. Upper minus lower arm, this gives p_mean (z_lower - z_upper) / hbar with the mean momentum
    p_mean = m (v_upper + v_lower) / 2, i.e. separation * aver_output_velocity / hbar_over_m.
    NOTE: The momentum uses the ground state mass m. If both arms end in the excited state, the momentum is m (1 + clock_mass_gain) v, and the separation phase misses
    the factor 1 + clock_mass_gain (relative 2.2e-11 for the Sr clock transition). The interferometers of geometries.py (mach_zehnder, create_MZI) end both arms in the ground state. """
    aver_output_velocity = (upper_velocities_numerics[-1] + lower_velocities_numerics[-1]) / 2
    separation = lower_heights_numerics[-1][0] - upper_heights_numerics[-1][0]

    separation_phase = separation * aver_output_velocity / hbar_over_m

    # ~~~~~~~~~~~~~~~~~~~~~~~~~
    # ~~~ Propagation phase ~~~
    # ~~~~~~~~~~~~~~~~~~~~~~~~~

    """ Propagation phase: the difference of the actions of both arms along their stored trajectories, in units of hbar. We define the potential and the Lagrangian per mass
    and integrate the Lagrangian along each step of each arm with Simpson's rule (action_per_mass). """

    def potential_energy_per_mass(height: Decimal, absolute_time: Decimal) -> Decimal:

        """ Potential energy per mass phi(z, t) of the propagation phase. With only_tungsten, only the test masses (and the GGN) enter. """
        return model_phi(
            h = height,
            model = gravity_model,
            absolute_time = absolute_time,
            additional_global_acceleration = add_acceleration,
            tungsten_positions = tungsten_positions,
            g = g,
            gravity_gradient = gravity_gradient,
            test_mass = test_mass,
            only_tungsten = only_tungsten,
            GGN_noise = GGN_noise,
            z_offset = z_offset
        )

    def lagrangian_per_mass(velocity: Decimal, potential: Decimal) -> Decimal:

        """ L / m = v^2 / 2 - phi, without the rest energy (see action_per_mass). With only_tungsten, the kinetic energy is left out.
        Note (previous version): With internal states, it also contained the rest energy - c^2. """
        if only_tungsten:
            kinetic_energy = Decimal(0)

        else:
            kinetic_energy = velocity ** 2 / 2

        return kinetic_energy - potential

    def action_per_mass(heights: list[list]) -> Decimal:

        """ Action of an arm divided by the mass m of the ground state: the integral of the Lagrangian along the trajectory, with the mass m (1 + clock_mass_gain) in the excited state.
        This yields the phase - clock_frequency * (time in the excited state) and its redshift.

        The rest energy (only with include_internal_state_changes): The full Lagrangian is L = - m c^2 + m (v^2 / 2 - phi) in the ground state and
        L = m (1 + clock_mass_gain) (v^2 / 2 - phi - c^2) = - m c^2 + m (1 + clock_mass_gain) (v^2 / 2 - phi) - m clock_mass_gain c^2 in the excited state.
        We leave out the constant - m c^2, which is the same in both states: Both arms end at the same time (see the detection), so it adds the same - c^2 * (total time) to both actions
        and cancels in the propagation phase. It has no physical effect, but it is large: about - 4.5e17 m^2/s for 5 s, so the last of the 45 digits of the action sat at 1e-27 m^2/s,
        i.e. 1e-27 / (hbar / m) = 1.4e-18 rad of propagation phase. Small signals were multiples of this step (e.g. the gravitational wave response of a clock gradiometer at h = 1e-27).
        What remains is the extra rest energy - clock_mass_gain c^2 of the excited state (the clock phase), which we compute directly, not as the difference of two large numbers.
        Its largest contribution is about clock_mass_gain c^2 * 2.5 s = 5e6 m^2/s, i.e. the rounding of the action is now about 1e-29 rad (in the 5 s of the gravitational wave gradiometer).
        Note (previous version): The Lagrangian contained the full rest energy, - c^2 in the ground state and - c^2 (1 + clock_mass_gain) in the excited state.

        Each entry of the height list holds the state at the end of a time step, the arm starts at initial_height. Within a step, atom_step moves the atom on the parabola
        z(t) = z_s + v_s t - a t^2 / 2 with the acceleration a = model_g(z_s), so the start velocity v_s follows from the heights at both ends of the step, also directly after a pulse.
        Simpson's rule on this parabola is exact for the quadratic Lagrangian of the homogeneous field and fourth order in the time step otherwise.
        The light travel steps at the pulses (light_travel_step) also follow the change of the acceleration along the step, so their end height lies up to Gamma v t^3 / 6 off this
        parabola (1.5e-24 m for 200 m of light path). We keep the parabola through both ends: It deviates from the path of the atom within the step by about this much,
        which changes the action only in second order, since the action is stationary for fixed end points.
        The phase still inherits the second order error of the trajectories themselves (velocity Verlet, see atom_step and time_discretization).
        A sum of the Lagrangian at the end points of the steps would be first order: Its error is large for each arm and only cancels between the arms in symmetric geometries such as the
        Mach-Zehnder interferometer (e.g. 2 k g T^2 / time_discretization for a butterfly with the pulse separations T, 2T, T). """

        action = Decimal(0)
        start_height, start_time = initial_height, absolute_time_offset
        start_potential = potential_energy_per_mass(height = start_height, absolute_time = start_time)

        for end_height, step, internal_state in heights:
            if step > 0:
                acceleration = model_g(
                    h = start_height,
                    model = trajectory_gravity_model,
                    absolute_time = start_time,
                    additional_global_acceleration = add_acceleration,
                    g = g,
                    gravity_gradient = gravity_gradient,
                    tungsten_positions = tungsten_positions,
                    test_mass = test_mass
                )
                """ Within the step, atom_step moves the atom on the parabola z(t) = z_s + v_s t - a t^2 / 2, v(t) = v_s - a t.
                The lists only hold the end of each step, and directly after a pulse the kicked start velocity is not stored at all.
                z_e = z_s + v_s h - a h^2 / 2 therefore gives the start velocity v_s = (z_e - z_s) / h + a h / 2. """
                start_velocity = (end_height - start_height) / step + acceleration * step / 2
                half_step = step / 2
                mid_height = start_height + start_velocity * half_step - acceleration * half_step ** 2 / 2
                mid_potential = potential_energy_per_mass(height = mid_height, absolute_time = start_time + half_step)
                end_potential = potential_energy_per_mass(height = end_height, absolute_time = start_time + step)

                """ The excited state has the mass m (1 + clock_mass_gain), i.e. L = m (1 + clock_mass_gain) (v^2 / 2 - phi) - m clock_mass_gain c^2 without the constant - m c^2.
                The action is divided by the ground state mass m, so the factor (1 + clock_mass_gain) remains. It is constant within a step, since the internal state only changes at the pulses.
                Note (previous version): mass_factor = 1 + clock_mass_gain if internal_state == "e" else Decimal(1), with the full rest energy - c^2 in lagrangian_per_mass. """
                if internal_state == "e":
                    mass_gain = clock_mass_gain

                else:
                    mass_gain = Decimal(0)

                mass_factor = 1 + mass_gain

                """ Simpson's rule for the integral of L / m over the step of length h: h / 6 * (f(0) + 4 f(h / 2) + f(h)), with f(t) = v(t)^2 / 2 - phi(z(t)).
                The three nodes are the start (v_s, phi(z_s)), the middle (v_s - a h / 2, phi(z(h / 2))) and the end (v_s - a h, phi(z_e)) of the parabola.
                The rule is exact for polynomials up to degree 3: In a homogeneous field, f(t) is quadratic in t and the integral is exact for any step length.
                With a gravity gradient, - Gamma z^2 / 2 adds a term of degree 4, and the error per step is of order h^5.
                The former sum of L(end) * h, i.e. only the last node with the weight h, was first order in the time step.
                The extra rest energy of the excited state is constant within the step, so its integral is - mass_gain c^2 h. """
                action += mass_factor * step / 6 * (
                    lagrangian_per_mass(velocity = start_velocity, potential = start_potential)
                    + 4 * lagrangian_per_mass(velocity = start_velocity - acceleration * half_step, potential = mid_potential)
                    + lagrangian_per_mass(velocity = start_velocity - acceleration * step, potential = end_potential)
                )

                if include_internal_state_changes:
                    action -= mass_gain * c ** 2 * step

                start_potential = end_potential

            elif end_height != start_height:
                """ A step of length zero (e.g. the state directly after the last pulse) adds nothing to the action.
                If it still changes the height, the next step starts from the potential at the new height. """
                start_potential = potential_energy_per_mass(height = end_height, absolute_time = start_time)

            start_height, start_time = end_height, start_time + step

        return action

    """ The propagation phase is the difference of the actions of both arms, in units of hbar (the prefactor m / hbar was left out of the Lagrangian). """
    propagation_phase = (action_per_mass(heights = upper_heights_numerics) - action_per_mass(heights = lower_heights_numerics)) / hbar_over_m

    if print_trajectory:
        """ Plot of both trajectories (upper arm black, lower arm red) over the time since the emission of the first pulse: the start at initial_height and the heights
        at the ends of all steps. We import matplotlib only here, so that numerical_phases needs it only for this plot. """
        import matplotlib.pyplot as mpl

        """ Time at the end of each step, counted from the emission of the first pulse. """
        upper_plot_times = [0.0]
        upper_time = Decimal(0)
        for time_index in range(len(upper_heights_numerics)):
            upper_time += upper_heights_numerics[time_index][1]
            upper_plot_times.append(float(upper_time))

        lower_plot_times = [0.0]
        lower_time = Decimal(0)
        for time_index in range(len(lower_heights_numerics)):
            lower_time += lower_heights_numerics[time_index][1]
            lower_plot_times.append(float(lower_time))

        mpl.figure()
        mpl.xlabel("$t$ in [s]", size = 15)
        mpl.ylabel("$z$ in [m]", size = 15)

        # for index in range(len(interval_length_num)):
        #     mpl.axvline(x = 0.0, color = "b", label = "axvline - full height")
        #     mpl.axvline(x = float(sum(interval_length_num[:(index + 1)])), color = "b", label = "axvline - full height")

        mpl.step(
            upper_plot_times,
            [float(initial_height)] + [float(item[0]) for item in upper_heights_numerics],
            "-",
            color = "black",
            linewidth = 1,
        )
        mpl.step(
            lower_plot_times,
            [float(initial_height)] + [float(item[0]) for item in lower_heights_numerics],
            "-",
            color = "red",
            linewidth = 1,
        )

        mpl.show()

    """ The three phases and both trajectories, see Returns in the docstring. """
    #print("Prop, Sep, Kick: ", propagation_phase, separation_phase, full_kick_phase)
    return [
        propagation_phase,
        separation_phase,
        full_kick_phase,
        upper_heights_numerics,
        lower_heights_numerics,
    ]


@accept_deprecated_gravity_model_names
@_with_phase_precision
def num_phase_with_origin(
    interferometer: Interferometer,
    init_height: Decimal | float | int,
    init_velocity: Decimal | float | int,
    gravity_model: GravityModel = "homogeneous",
    trajectory_gravity_model: GravityModel | None = None,
    phase_output: str = "All",
    detection_time: Decimal = Decimal(0),
    absolute_time_offset: Decimal = Decimal(0),
    random_phases_laser_noise: list | None = None,
    random_phases_laser_noise_2: list | None = None,
    random_phases_mirror_jitter: list | None = None,
    add_gravity: Decimal | float | int | None = None,
    gw: GravWave = zeroGW,
    g: Decimal | float | int = DEFAULT_G,
    gravity_gradient: Decimal | float | int = DEFAULT_GRAVITY_GRADIENT,
    include_FSL_contribution: bool = True,
    include_Doppler_effect: bool = True,
    include_internal_state_changes: bool = False,
    test_mass: TestMass | None = None,
    tungsten_positions: list | float | None = None,
    only_tungsten: bool = False,
    print_trajectory: bool = False,
    GGN_noise: GGN_Noise_Model | None = None,
    z_offset: float = 10.0,
    time_discretization: int = 1000,
) -> Decimal:

    """Phase of a single interferometer, or one part of it (phase_output). Calls numerical_phases with the same arguments, see there.

    Args:
        init_height, init_velocity: Initial height in m and velocity in m/s of the atoms (initial_height and initial_velocity of numerical_phases).
        phase_output (str): "Propagation", "Separation", "Kick", or "All" for their sum (any other value also gives the sum).
            "Upper" and "Lower" return the trajectory of the respective arm instead of a phase: a list of [height, time step, internal state].

    Returns:
        Decimal: Phase in rad. An atom outside the baseline raises an AtomOutsideBaselineError, see numerical_phases.
            NOTE: The return type says Decimal, but "Upper" and "Lower" return the trajectory, a list.
    """

    phases = numerical_phases(
        interferometer = interferometer,
        initial_height = init_height,
        initial_velocity = init_velocity,
        gravity_model = gravity_model,
        trajectory_gravity_model = trajectory_gravity_model,
        detection_time = detection_time,
        absolute_time_offset = absolute_time_offset,
        random_phases_laser_noise = random_phases_laser_noise,
        random_phases_laser_noise_2 = random_phases_laser_noise_2,
        random_phases_mirror_jitter = random_phases_mirror_jitter,
        add_gravity = add_gravity,
        gw = gw,
        g = g,
        gravity_gradient = gravity_gradient,
        include_FSL_contribution = include_FSL_contribution,
        include_Doppler_effect = include_Doppler_effect,
        include_internal_state_changes = include_internal_state_changes,
        tungsten_positions = tungsten_positions,
        test_mass = test_mass,
        only_tungsten = only_tungsten,
        print_trajectory = print_trajectory,
        GGN_noise = GGN_noise,
        z_offset = z_offset,
        time_discretization = time_discretization
    )

    if phase_output == "Propagation":
        return phases[0]

    elif phase_output == "Separation":
        return phases[1]

    elif phase_output == "Kick":
        return phases[2]

    elif phase_output == "Upper":
        return phases[3]

    elif phase_output == "Lower":
        return phases[4]

    else:
        # Write output_type == "All"
        return phases[0] + phases[1] + phases[2]


def check_same_laser_geometry(
    interferometer_1: Interferometer,
    interferometer_2: Interferometer
) -> None:

    """Raises a ValueError unless both interferometers have the same lower_laser_height (laser or retro-reflection mirror) and baseline.
    Both interferometers of a differential measurement are driven by the same lasers. The k-vectors may differ (two species).
    """

    if Decimal(interferometer_1.lower_laser_height) != Decimal(interferometer_2.lower_laser_height) or Decimal(interferometer_1.baseline) != Decimal(interferometer_2.baseline):
        raise ValueError(
            f"The interferometers {interferometer_1.name} and {interferometer_2.name} share the lasers and need the same lower_laser_height and baseline "
            f"(given: {interferometer_1.lower_laser_height} m and {interferometer_1.baseline} m, {interferometer_2.lower_laser_height} m and {interferometer_2.baseline} m)."
        )


@accept_deprecated_gravity_model_names
@_with_phase_precision
def numerical_differential_interferometer(
    interferometer_1: Interferometer,
    interferometer_2: Interferometer,
    init_height: Decimal,
    init_velocity: Decimal,
    gravity_model: GravityModel = "homogeneous",
    trajectory_gravity_model: GravityModel | None = None,
    phase_output: str = "All",
    detection_time: Decimal = Decimal(0),
    absolute_time_offset: Decimal = Decimal(0),
    random_phases_laser_noise: list | None = None,
    random_phases_laser_noise_2: list | None = None,
    random_phases_mirror_jitter: list | None = None,
    add_gravity: Decimal | float | int | None = None,
    gw: GravWave = zeroGW,
    g: Decimal | float | int = DEFAULT_G,
    gravity_gradient: Decimal | float | int = DEFAULT_GRAVITY_GRADIENT,
    include_FSL_contribution: bool = True,
    include_Doppler_effect: bool = True,
    include_internal_state_changes: bool = False,
    test_mass: TestMass | None = None,
    tungsten_positions: list | float | None = None,
    only_tungsten: bool = False,
    GGN_noise: GGN_Noise_Model | None = None,
    z_offset: float = 10.0,
    print_trajectory: bool = False,
    time_discretization: int = 1000
) -> Decimal:

    """Differential phase phi_1 - phi_2 of two interferometers with the same lasers and the same initial conditions, e.g. two atomic species.
    Both phases come from num_phase_with_origin with the same arguments (phase_output selects the part, see there), including time_discretization and z_offset.

    Returns:
        Decimal: phi(interferometer_1) - phi(interferometer_2) in rad. An atom outside the baseline raises an AtomOutsideBaselineError, see numerical_phases.

    Raises:
        ValueError: If both interferometers do not share the lasers (lower_laser_height and baseline), see check_same_laser_geometry.
    """

    check_same_laser_geometry(interferometer_1 = interferometer_1, interferometer_2 = interferometer_2)

    if1 = num_phase_with_origin(
        interferometer = interferometer_1,
        gravity_model = gravity_model,
        trajectory_gravity_model = trajectory_gravity_model,
        init_height = init_height,
        init_velocity = init_velocity,
        phase_output = phase_output,
        detection_time = detection_time,
        absolute_time_offset = absolute_time_offset,
        random_phases_laser_noise = random_phases_laser_noise,
        random_phases_laser_noise_2 = random_phases_laser_noise_2,
        random_phases_mirror_jitter = random_phases_mirror_jitter,
        add_gravity = add_gravity,
        gw = gw,
        g = g,
        gravity_gradient = gravity_gradient,
        include_FSL_contribution = include_FSL_contribution,
        include_Doppler_effect = include_Doppler_effect,
        include_internal_state_changes = include_internal_state_changes,
        tungsten_positions = tungsten_positions,
        test_mass = test_mass,
        only_tungsten = only_tungsten,
        GGN_noise = GGN_noise,
        z_offset = z_offset,
        print_trajectory = print_trajectory,
        time_discretization = time_discretization
    )

    if2 = num_phase_with_origin(
        interferometer = interferometer_2,
        gravity_model = gravity_model,
        trajectory_gravity_model = trajectory_gravity_model,
        init_height = init_height,
        init_velocity = init_velocity,
        phase_output = phase_output,
        detection_time = detection_time,
        absolute_time_offset = absolute_time_offset,
        random_phases_laser_noise = random_phases_laser_noise,
        random_phases_laser_noise_2 = random_phases_laser_noise_2,
        random_phases_mirror_jitter = random_phases_mirror_jitter,
        add_gravity = add_gravity,
        gw = gw,
        g = g,
        gravity_gradient = gravity_gradient,
        include_FSL_contribution = include_FSL_contribution,
        include_Doppler_effect = include_Doppler_effect,
        include_internal_state_changes = include_internal_state_changes,
        tungsten_positions = tungsten_positions,
        test_mass = test_mass,
        only_tungsten = only_tungsten,
        GGN_noise = GGN_noise,
        z_offset = z_offset,
        print_trajectory = print_trajectory,
        time_discretization = time_discretization
    )

    return if1 - if2


@accept_deprecated_gravity_model_names
@_with_phase_precision
def numerical_same_interferometer_height_difference(
    interferometer: Interferometer,
    height_delta: Decimal,
    init_height: Decimal,
    init_velocity: Decimal,
    gravity_model: GravityModel = "homogeneous",
    trajectory_gravity_model: GravityModel | None = None,
    phase_output: str = "All",
    detection_time: Decimal = Decimal(0),
    absolute_time_offset: Decimal = Decimal(0),
    random_phases_laser_noise: list | None = None,
    random_phases_laser_noise_2: list | None = None,
    random_phases_mirror_jitter: list | None = None,
    add_gravity: Decimal | float | int | None = None,
    gw: GravWave = zeroGW,
    g: Decimal | float | int = DEFAULT_G,
    gravity_gradient: Decimal | float | int = DEFAULT_GRAVITY_GRADIENT,
    include_FSL_contribution: bool = True,
    include_Doppler_effect: bool = True,
    include_internal_state_changes: bool = False,
    test_mass: TestMass | None = None,
    tungsten_positions: list | float | None = None,
    only_tungsten: bool = False,
    GGN_noise: GGN_Noise_Model | None = None,
    print_trajectory: bool = False,
    z_offset: float = 10.0,
    time_discretization: int = 1000
) -> Decimal:

    """Gradiometer phase: the same interferometer, once at init_height and once at init_height + height_delta, with the same initial velocity, lasers and noise.
    Both phases come from num_phase_with_origin with the same arguments (phase_output selects the part, see there), including time_discretization and z_offset.

    Returns:
        Decimal: phi(init_height) - phi(init_height + height_delta) in rad, i.e. lower minus upper interferometer for height_delta > 0.
            An atom outside the baseline raises an AtomOutsideBaselineError, see numerical_phases.
    """

    if1 = num_phase_with_origin(
        interferometer = interferometer,
        gravity_model = gravity_model,
        trajectory_gravity_model = trajectory_gravity_model,
        init_height = init_height,
        init_velocity = init_velocity,
        phase_output = phase_output,
        detection_time = detection_time,
        absolute_time_offset = absolute_time_offset,
        random_phases_laser_noise = random_phases_laser_noise,
        random_phases_laser_noise_2 = random_phases_laser_noise_2,
        random_phases_mirror_jitter = random_phases_mirror_jitter,
        add_gravity = add_gravity,
        gw = gw,
        g = g,
        gravity_gradient = gravity_gradient,
        include_FSL_contribution = include_FSL_contribution,
        include_Doppler_effect = include_Doppler_effect,
        include_internal_state_changes = include_internal_state_changes,
        tungsten_positions = tungsten_positions,
        test_mass = test_mass,
        only_tungsten = only_tungsten,
        GGN_noise = GGN_noise,
        z_offset = z_offset,
        print_trajectory = print_trajectory,
        time_discretization = time_discretization
    )

    if2 = num_phase_with_origin(
        interferometer = interferometer,
        gravity_model = gravity_model,
        trajectory_gravity_model = trajectory_gravity_model,
        init_height = init_height + height_delta,
        init_velocity = init_velocity,
        phase_output = phase_output,
        detection_time = detection_time,
        absolute_time_offset = absolute_time_offset,
        random_phases_laser_noise = random_phases_laser_noise,
        random_phases_laser_noise_2 = random_phases_laser_noise_2,
        random_phases_mirror_jitter = random_phases_mirror_jitter,
        add_gravity = add_gravity,
        gw = gw,
        g = g,
        gravity_gradient = gravity_gradient,
        include_FSL_contribution = include_FSL_contribution,
        include_Doppler_effect = include_Doppler_effect,
        include_internal_state_changes = include_internal_state_changes,
        tungsten_positions = tungsten_positions,
        test_mass = test_mass,
        only_tungsten = only_tungsten,
        GGN_noise = GGN_noise,
        z_offset = z_offset,
        print_trajectory = print_trajectory,
        time_discretization = time_discretization
    )

    return if1 - if2


# END OF FILE

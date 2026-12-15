from decimal import Decimal

import scipy.constants as scp

from phase.classes import Interferometer, LightPulse

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# ~~~ Interferometer Geometries ~~~
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

""" Ready-made interferometer geometries. Each Interferometer is a list of laser pulses: For P pulses (P LightPulses in pulses), the momentum and internal state lists of both arms
have P + 1 entries (before, between and after the pulses) and time_intervals has P - 1 entries. """

c = Decimal(scp.speed_of_light)


def mach_zehnder(
        T: Decimal | float | int,
        k_vector: Decimal | float | int | list,
        n: int = 1,
        interaction_type: str = "Two_Photon",
        clock: bool = False,
        direction: str = "Up",
        nucleon_number: int = 87,
        clock_frequency: Decimal | float | int | None = None,
        lower_laser_height: Decimal | float | int = -1,
        baseline: Decimal | float | int = 12
    ) -> Interferometer:

    """ Mach-Zehnder interferometer (beam splitter - mirror - beam splitter) with the pulse separation T and n photon momenta per pulse.

    Args:
        T: Time between two consecutive pulses in s.
        k_vector: k-vector in 1/m. Two-photon pulses: the k-vectors of both beams, [k_1, k_2] with k_eff = k_1 + k_2. Single photon pulses: the k-vector of the photon.
        n: Number of photon momenta transferred by each pulse (LMT). With the finite speed of light, numerical_phases splits each pulse into n pulses with one photon momentum each
            (split_lmt_pulses in numerical_interferometer.py), without it the n photon momenta are imprinted in a single instant.
        interaction_type: "Two_Photon" or "Single_Photon" (e.g. a clock transition). Two-photon pulses are Raman pulses if clock = True (the internal state changes)
            and Bragg pulses otherwise.
        clock: If True, the internal states change: Raman pulses, or single photon transitions, of which each photon changes the internal state. With an odd n, the kicked arm is then
            in the excited state "e" between the pulses. With an even n, it is back in "g" after each pulse, and the arms are in "e" only within the split sequence of a pulse
            (the states are the same as for clock = False). Requires include_internal_state_changes in numerical_phases. With the finite speed of light, single photon pulses
            need clock = True or an even n, since photon momenta without a change of the internal state are Bragg pulses.
            Note (previous version): With clock = True, the kicked arm was in "e" between the pulses for every n, and all single photon pulses came from the same laser.
        direction: Propagation direction of the light for single photon pulses, "Up" (emitted by the lower laser) or "Down" (emitted by the upper laser).
            The absorption g -> e kicks the atom along the light, s.t. the momentum transfer of the first pulse points in this direction. With an even n, the closing pulse kicks an arm in "g"
            against this direction, so its light comes from the other laser.
        nucleon_number: Mass of the atom in proton masses. Default: Rubidium-87.
        clock_frequency: Angular frequency of the clock transition in rad/s. For single photon pulses with the finite speed of light, it has to equal k_eff c.
            None keeps the default of the Interferometer class.
        lower_laser_height: Height of the lower laser (or retro-reflection mirror) in m.
        baseline: Distance between the lower and the upper laser in m.
    """

    if direction not in ("Up", "Down"):
        raise ValueError(f"The light direction has to be 'Up' or 'Down' (given: {direction!r}).")

    sign = 1 if direction == "Up" else -1
    optional: dict = {} if clock_frequency is None else dict(clock_frequency = clock_frequency)

    """ Type and light direction of the three pulses. Only single photon pulses have a light direction, two-photon pulses have the fixed light geometry of laser 1 and laser 2. """
    if interaction_type == "Single_Photon":
        pulse_type = "Single_Photon"
        pulse_direction: str | None = direction

    elif interaction_type == "Two_Photon":
        if clock:
            pulse_type = "Raman"

        else:
            pulse_type = "Bragg"

        pulse_direction = None

    else:
        raise ValueError("The interaction type has to be \"Two_Photon\" or \"Single_Photon\" (given: " + str(interaction_type) + ").")

    """ Internal states: Raman pulses change the internal state once per pulse. Each photon of a single photon pulse changes it, so an even n brings the kicked arm back to "g". """
    if clock and (pulse_type == "Raman" or n % 2 == 1):
        upper_internal_state = ["g", "e", "g", "g"]
        lower_internal_state = ["g", "g", "e", "g"]

    else:
        upper_internal_state = ["g"] * 4
        lower_internal_state = ["g"] * 4

    """ With an even n, the lower arm is in "g" before the closing pulse and is kicked against the direction of the light. Absorption kicks along the light,
    so the first photon of the closing pulse comes from the other laser (see split_lmt_pulses). """
    if direction == "Up":
        opposite_direction = "Down"

    else:
        opposite_direction = "Up"

    pulses = list[LightPulse]()
    for index in range(3):
        light_direction = pulse_direction
        if pulse_type == "Single_Photon" and n % 2 == 0 and index == 2:
            light_direction = opposite_direction

        pulses.append(
            LightPulse(
                type = pulse_type,
                k_vector = k_vector,
                direction = light_direction,
                detuning = 0
            )
        )

    return Interferometer(
        name = "MZI",
        time_intervals = [T, T],
        upper_momentum = [0, sign * n, 0, 0],
        lower_momentum = [0, 0, sign * n, 0],
        upper_internal_state = upper_internal_state,
        lower_internal_state = lower_internal_state,
        pulses = pulses,
        nucleon_number = nucleon_number,
        lower_laser_height = lower_laser_height,
        baseline = baseline,
        **optional
    )


def create_MZI(
        time: Decimal | float | int,
        diamonds: int,
        N_LMT: int,
        k_eff: int | float | Decimal,
        lower_laser_height: Decimal | float | int = -1,
        baseline: Decimal | float | int = 12,
        direction: str = "Up"
    ) -> Interferometer:

    """Creates a Mach-Zehnder type interferometer with time T, Q diamonds and periodic internal state changes, driven by single photon pulses. Each pulse transfers N_LMT photon momenta (LMT).
    With the finite speed of light, numerical_phases splits each pulse into single photon pulses with alternating light directions (split_lmt_pulses in numerical_interferometer.py);
    without it, the N_LMT photon momenta are imprinted in a single instant. Each photon changes the internal state: With an odd N_LMT, the kicked arm is in the excited state between
    the pulses, with an even N_LMT, it is back in the ground state after each pulse. The pulses between the first and the last one then kick both arms (in g) in opposite directions,
    which takes N_LMT + 1 split pulses, and the last pulse starts with light from the other laser.
    Note (previous version): LMT was imprinted in a single instant also with the finite speed of light ("It is left for future work to model LMT via individual light pulses"),
    and the kicked arm was in the excited state for every N_LMT.

    Args:
        time (Decimal | float | int): Time T between the (main) interferometry pulses.
        diamonds (int): Number of diamonds in the interferometer geometry.
        N_LMT (int): Number of photon momenta (Large Momentum Transfer, LMT) per pulse. With the finite speed of light, each photon is a single photon pulse of its own, see above.
        k_eff (int | float | Decimal): k-vector of the single photon pulses. It also sets the clock frequency k_eff c.
        lower_laser_height (Decimal | float | int): Height of the lower laser in m.
        baseline (Decimal | float | int): Distance between the lower and the upper laser in m.
        direction (str): Propagation direction of the light, "Up" (emitted by the lower laser, default) or "Down" (emitted by the upper laser).
            The absorption g -> e kicks the atom along the light and the stimulated emission e -> g against it. With "Down", the momentum transfers of the first pulse therefore point down.
            With an even N_LMT, the last pulse kicks an arm in g against this direction, so its light comes from the other laser.
            The laser at the top in Werner, Alibabaei and Gaaloul, "Terrestrial gravitational wave detection with atom interferometers",
            doi:10.48550/arXiv.2609.01227, corresponds to "Down".
            For the gradiometer of its Fig. 3, both directions give the same magnitude of the gravitational wave response (tests/test_numerical_interferometer.py).
    """

    if direction not in ("Up", "Down"):
        raise ValueError(f"The light direction has to be 'Up' or 'Down' (given: {direction!r}).")

    sign = 1 if direction == "Up" else -1
    number_of_intervals = 2 * diamonds

    # One time interval between two consecutive pulses. The time after the last pulse is the detection_time of numerical_phases.
    time_intervals = [time] * number_of_intervals

    # Desired photon momenta within the interferometry paths
    momentum_quanta_upper_path = [0] + [sign * N_LMT, 0] * diamonds + [0]
    momentum_quanta_lower_path = [0] + [0, sign * N_LMT] * diamonds + [0]

    # Ground or excited state: "g" = ground state, "e" = excited state
    # The first element in the list refers to the atomic state *prior* to the first interferometry laser.
    # Each photon changes the internal state, so the kicked arm is in "e" after an odd number of photon momenta and back in "g" after an even number.
    if N_LMT % 2 == 1:
        kicked_state = "e"

    else:
        kicked_state = "g"

    internal_state_upper_path = ["g"] + [kicked_state, "g"] * diamonds + ["g"]
    internal_state_lower_path = ["g"] + ["g", kicked_state] * diamonds + ["g"]

    # Light pulses: single photon pulses, from the laser of the given direction. The absorption g -> e kicks the atom along the light and the stimulated emission e -> g against it.
    # With an even N_LMT, the last pulse kicks the lower arm (in g) against the direction of the first pulse, so its light comes from the other laser.
    if direction == "Up":
        opposite_direction = "Down"

    else:
        opposite_direction = "Up"

    pulses = list[LightPulse]()
    for index in range(number_of_intervals + 1):
        light_direction = direction
        if N_LMT % 2 == 0 and index == number_of_intervals:
            light_direction = opposite_direction

        pulses.append(
            LightPulse(
                type = "Single_Photon",
                k_vector = k_eff,
                direction = light_direction,
                detuning = 0
            )
        )

    return Interferometer(
        name = "MZI",
        time_intervals = time_intervals,
        upper_momentum = momentum_quanta_upper_path,
        lower_momentum = momentum_quanta_lower_path,
        upper_internal_state = internal_state_upper_path,
        lower_internal_state = internal_state_lower_path,
        pulses = pulses,
        clock_frequency = Decimal(k_eff) * c,
        lower_laser_height = lower_laser_height,
        baseline = baseline
    )


# END OF FILE

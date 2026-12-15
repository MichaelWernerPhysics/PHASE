from collections.abc import Sequence
from datetime import datetime, timedelta
from decimal import Decimal

import numpy as np
from astropy import coordinates
from astropy.time import Time
from scipy.constants import day, hour

from phase.decimal_additional_functions import pi, sin

# ~~~~~~~~~~~~~~~
# ~~~ Classes ~~~
# ~~~~~~~~~~~~~~~


# Light pulse class definition: one object per laser pulse of an interferometer.
class LightPulse:
    def __init__(
            self,
            # Type of the interaction of the atoms with the light:
            # "Single_Photon": one photon per momentum transfer, e.g. a clock transition. The light comes from one of the two lasers.
            # "Bragg": two photons per momentum transfer, absorption from one beam and stimulated emission into the counter-propagating one. The internal state stays.
            # "Raman": two photons as for "Bragg", but the internal state changes.
            # Bragg and Raman pulses share the light geometry of two-photon pulses: laser 1 comes from the upper laser and is retro-reflected by the mirror, laser 2 is the direct beam (see numerical_phases).
            type: str,
            # k-vector in 1/m, no default. Single photon pulses: the k-vector of the photon. Two-photon pulses: the k-vectors of both beams, [k_1, k_2] with k_eff = k_1 + k_2,
            # e.g. [k / 2, k / 2] with k = 4 pi / 780 nm for the Raman transition of Rubidium. For single photon pulses with the finite speed of light, k c has to equal the clock_frequency of the Interferometer.
            # The k-vector also sets the frequency of the light, w = k c (single photon) and w_1 - w_2 = (k_1 - k_2) c (two-photon). With include_internal_state_changes, the laser phase
            # accumulates - w t (see laser_carrier_phase in numerical_interferometer.py): [k / 2, k / 2] is a Raman pair off resonance by the clock_frequency w_0, which an open
            # interferometer (T_1 != T_2) shows as w_0 (T_2 - T_1). A resonant Raman pair has k_1 - k_2 = w_0 / c.
            k_vector: int | float | Decimal | list,
            # Propagation direction of the light of a single photon pulse: "Up" (emitted by the lower laser) or "Down" (emitted by the upper laser). Upper or lower case does not matter.
            # This is the direction of the light, not of the atomic kick: Absorption kicks the atom along the light, stimulated emission against it.
            # Only needed with the finite speed of light. Two-photon pulses have no direction (None): their light geometry is fixed, see type.
            direction: str | None = None,
            # Dimensionless detuning parameter of the pulse: the momentum transfer of the pulse is multiplied by (1 + detuning).
            detuning: int | float | Decimal = 0,
            # Duration of the pulse in s, i.e. the minimum time between two pulses. The interaction itself is instantaneous; the duration is a placeholder until temporal pulse shapes exist.
            # It is only used with the finite speed of light, where numerical_phases splits a pulse with several photon momenta per arm (LMT) into one pulse per photon momentum.
            # The split pulses are emitted one duration apart (plus baseline / c if the light direction flips), see split_lmt_pulses in numerical_interferometer.py.
            duration: int | float | Decimal = Decimal(10) ** -6
        ) -> None:

        self.type = type
        self.k_vector = k_vector
        self.direction = direction
        self.detuning = detuning
        self.duration = duration

        # Validate input data
        if type not in ("Single_Photon", "Bragg", "Raman"):
            raise ValueError("A LightPulse has the type \"Single_Photon\", \"Bragg\" or \"Raman\" (given: " + str(type) + ").")

        if Decimal(duration) <= 0:
            raise ValueError("The duration of a LightPulse is the minimum time between two pulses and has to be positive (given: " + str(duration) + ").")

        if self.number_of_photons() == 2:
            if not isinstance(k_vector, list) or len(k_vector) != 2:
                raise ValueError(
                    "A " + type + " pulse needs the k-vectors of both beams, k_vector = [k_1, k_2] with k_eff = k_1 + k_2 (given: " + str(k_vector) + ")."
                )

            if direction is not None:
                raise ValueError(
                    "A " + type + " pulse has the fixed light geometry of two-photon pulses, its direction has to be None (given: " + str(direction) + ")."
                )

        else:
            if isinstance(k_vector, list):
                raise ValueError(
                    "A single photon pulse needs the k-vector of one photon, not a list (given: " + str(k_vector) + "). Two-photon pulses have the types \"Bragg\" and \"Raman\"."
                )

            if direction is not None and direction.lower() not in ("up", "down"):
                raise ValueError(
                    "The light direction of a single photon pulse is \"Up\" or \"Down\" (given: " + str(direction) + ")."
                )

    def number_of_photons(self) -> int:

        """ Number of photons per momentum transfer: 1 for single photon pulses, 2 for Bragg and Raman pulses. """
        if self.type == "Single_Photon":
            return 1

        else:
            return 2

    def effective_k_vector(self) -> Decimal:

        """ Effective k-vector in 1/m: the momentum transfer of the pulse is a multiple of hbar k_eff. Single photon pulses: k_eff = k. Two-photon pulses: k_eff = k_1 + k_2. """
        if isinstance(self.k_vector, list):
            return Decimal(self.k_vector[0]) + Decimal(self.k_vector[1])

        else:
            return Decimal(self.k_vector)


# Interferometer class definition
class Interferometer:
    def __init__(
            self,
            # Name of the Interferometer
            name: str,
            # List of time intervals between consecutive pulses: P - 1 entries for P pulses. The propagation after the last pulse is the detection_time of numerical_phases.
            time_intervals: Sequence[int | float | Decimal],
            # List of momentum states within the upper path (for each segment + initial + final)
            upper_momentum: list[int],
            # List of momentum states within the lower path (for each segment + initial + final)
            lower_momentum: list[int],
            # List of internal states within the upper path (for each segment + initial + final)
            upper_internal_state: list[str],
            # List of internal states within the lower path (for each segment + initial + final)
            lower_internal_state: list[str],
            # List of the laser pulses, one LightPulse per pulse: type of the interaction, k-vector, light direction and detuning.
            # Note (previous version): The Interferometer took these as separate lists interaction_type, detunings and single_photon_laser_direction, and one k_vector for all pulses.
            pulses: list[LightPulse],
            # Default value is for Rubidium-87, which is commonly used in atom interferometry.
            nucleon_number: int = 87,
            # List of strings or None to indicate which noise sources to include. Noise list convention includes "Mirror Jitter" and "Laser Phase" (fluctuations of the gravitational field are included via GGN_noise of numerical_phases). So an example noise list would be ["Mirror Jitter"] if we want to include the mirror jitter, but not laser phase noise.
            noise: list[str] | None = None,
            # Default value for Rubidium. Angular frequency in rad/s.
            clock_frequency: int | float | Decimal = Decimal(2 * np.pi * 6.8 * 10 ** 9),
            # Height in m of the lower laser (emits the light travelling up) or of the retro-reflection mirror (two-photon pulses).
            lower_laser_height: int | float | Decimal = -1,
            # Distance in m between the lower and the upper laser: the upper laser (emits the light travelling down) sits at lower_laser_height + baseline.
            baseline: int | float | Decimal = 12,
            # List of upper and lower relaunches in m/s
            upper_relaunches: list[int | float | Decimal] | None = None,
            lower_relaunches: list[int | float | Decimal] | None = None
        ) -> None:

        self.name = name
        self.time_intervals = time_intervals
        self.upper_momentum = upper_momentum
        self.lower_momentum = lower_momentum
        self.upper_internal_state = upper_internal_state
        self.lower_internal_state = lower_internal_state
        self.pulses = pulses
        self.nucleon_number = nucleon_number
        self.noise = noise
        self.clock_frequency = clock_frequency
        self.lower_laser_height = lower_laser_height
        self.baseline = baseline
        self.upper_relaunches = upper_relaunches
        self.lower_relaunches = lower_relaunches

        # Validate input data: For P laser pulses (P entries of pulses), the momentum and internal state lists have P + 1 entries (before, between and after the pulses)
        # and time_intervals has P - 1 entries (one per interval between two consecutive pulses). The propagation after the last pulse is given by the detection_time of numerical_phases.
        number_of_pulses = len(pulses)
        path_names = ["upper_momentum", "lower_momentum", "upper_internal_state", "lower_internal_state"]
        path_lengths = [len(upper_momentum), len(lower_momentum), len(upper_internal_state), len(lower_internal_state)]

        wrong_lengths = list[str]()
        for index in range(len(path_names)):
            if path_lengths[index] != number_of_pulses + 1:
                wrong_lengths.append(path_names[index] + " has " + str(path_lengths[index]))

        if len(wrong_lengths) > 0:
            raise ValueError(
                "Interferometer " + name + ": With " + str(number_of_pulses) + " pulses (length of pulses), the momentum and internal state lists need "
                + str(number_of_pulses + 1) + " entries, but " + ", ".join(wrong_lengths) + "."
            )

        if len(time_intervals) != number_of_pulses - 1:
            raise ValueError(
                f"Interferometer {name}: With {number_of_pulses} pulses, time_intervals needs {number_of_pulses - 1} entries (one per interval between two consecutive pulses), "
                f"but has {len(time_intervals)}. The propagation after the last pulse is given by the detection_time of numerical_phases."
            )

        if Decimal(baseline) <= 0:
            raise ValueError(f"Interferometer {name}: The baseline is the distance between the lower and the upper laser and has to be positive (given: {baseline}).")

        """ The k-vectors and light directions of the pulses are checked by LightPulse itself. Here we check the pulses against the arms. """
        for pulse in range(number_of_pulses):
            self._validate_pulse(pulse = pulse)

    @property
    def upper_laser_height(self) -> Decimal:
        """ Height in m of the upper laser: one baseline above the lower laser (or retro-reflection mirror). """
        return Decimal(self.lower_laser_height) + Decimal(self.baseline)

    def _validate_pulse(
            self,
            # Index of the pulse in pulses.
            pulse: int
        ) -> None:

        """ Checks the type and the light direction of a pulse against the momentum transfers and the internal state changes of both arms.
        Bragg pulses keep the internal state of both arms. Raman pulses change the internal state of at least one arm, otherwise they would be Bragg pulses.
        Single photon pulses with a light direction: see _validate_light_direction. """

        light_pulse = self.pulses[pulse]
        upper_state_change = self.upper_internal_state[pulse] != self.upper_internal_state[pulse + 1]
        lower_state_change = self.lower_internal_state[pulse] != self.lower_internal_state[pulse + 1]

        if light_pulse.type == "Bragg" and (upper_state_change or lower_state_change):
            raise ValueError(
                "Interferometer " + self.name + ": Pulse " + str(pulse) + " is a Bragg pulse, but changes the internal state. "
                + "Two-photon pulses that change the internal state have the type \"Raman\"."
            )

        if light_pulse.type == "Raman" and not upper_state_change and not lower_state_change:
            raise ValueError(
                "Interferometer " + self.name + ": Pulse " + str(pulse) + " is a Raman pulse, but changes the internal state of neither arm. "
                + "Two-photon pulses that keep the internal state have the type \"Bragg\"."
            )

        if light_pulse.type == "Single_Photon" and light_pulse.direction is not None:
            self._validate_light_direction(
                pulse = pulse,
                arm = "upper",
                momentum = self.upper_momentum,
                internal_state = self.upper_internal_state
            )

            self._validate_light_direction(
                pulse = pulse,
                arm = "lower",
                momentum = self.lower_momentum,
                internal_state = self.lower_internal_state
            )

    def _validate_light_direction(
            self,
            # Index of the single photon pulse in pulses.
            pulse: int,
            # "upper" or "lower"
            arm: str,
            # Momentum and internal state list of the arm.
            momentum: list[int],
            internal_state: list[str]
        ) -> None:

        """ Checks the light direction of a single photon pulse against the momentum transfer and the internal state change of one arm.
        Light travelling in the direction s (+1 = up, -1 = down) kicks the atom by +s hbar k when it absorbs a photon (g -> e) and by -s hbar k under stimulated emission (e -> g).
        A pulse in which the arm changes its internal state and receives momentum therefore fixes the direction s = sign(Delta p) for g -> e and s = -sign(Delta p) for e -> g.
        An arm without internal state change carries no information about the direction and is not checked. """

        direction = self.pulses[pulse].direction
        momentum_transfer = momentum[pulse + 1] - momentum[pulse]
        if direction is None or momentum_transfer == 0:
            return

        if internal_state[pulse] == "g" and internal_state[pulse + 1] == "e":
            process = "Absorption"
            kick = "along"
            if momentum_transfer > 0:
                required_direction = "up"

            else:
                required_direction = "down"

        elif internal_state[pulse] == "e" and internal_state[pulse + 1] == "g":
            process = "Stimulated emission"
            kick = "against"
            if momentum_transfer > 0:
                required_direction = "down"

            else:
                required_direction = "up"

        else:
            return

        if direction.lower() != required_direction:
            raise ValueError(
                "Interferometer " + self.name + ": In pulse " + str(pulse) + ", the " + arm + " arm changes from " + internal_state[pulse] + " to " + internal_state[pulse + 1]
                + " with a momentum transfer of " + str(momentum_transfer) + " hbar k. " + process + " kicks the atom " + kick + " the light, i.e. the light has to travel "
                + required_direction + ", but the direction of pulse " + str(pulse) + " is " + direction + "."
            )


class location:
    def __init__(
            self,
            starttime: int | float | datetime,
            location_lon: int | float,
            location_lat: int | float,
            name: str = "Test",
            length: int | float = 14 * day,
            resolution: int | float = hour
        ) -> None:

        self.starttime = Time(starttime, format = 'datetime', scale = 'utc')
        self.location_lon = location_lon
        self.location_lat = location_lat
        self.location = coordinates.EarthLocation.from_geodetic(location_lon,location_lat)
        position = []
        distance = []

        self.length = length
        self.resolution = resolution # (seconds)

        self.name = name

        for i in range(int(self.length/self.resolution)):

            altazframe = coordinates.AltAz(obstime = self.starttime+timedelta(seconds = self.resolution*i), location = self.location)
            self.sunaltaz = coordinates.get_sun(self.starttime+timedelta(seconds = self.resolution*i)).transform_to(altazframe)

            position.append([self.sunaltaz.az.degree,self.sunaltaz.alt.degree])
            distance.append(self.sunaltaz.distance.meter)

        self.az = [x[0] for x in position]
        self.alt = [x[1] for x in position]
        self.distance = distance

        moonposition = []
        moondistance = []

        for i in range(int(self.length/self.resolution)):

            altazframe = coordinates.AltAz(obstime = self.starttime+timedelta(seconds = self.resolution*i), location = self.location)
            self.moonaltaz = coordinates.get_body("moon", self.starttime+timedelta(seconds = self.resolution*i)).transform_to(altazframe)

            moonposition.append([self.moonaltaz.az.degree,self.moonaltaz.alt.degree])
            moondistance.append(self.moonaltaz.distance.meter)

        self.moonaz = [x[0] for x in moonposition]
        self.moonalt = [x[1] for x in moonposition]
        self.moondistance = moondistance


'''
GRAVITATIONAL WAVES (GWs)
'''

class GravWave:
    def __init__(
            self,
            frequency: float | int,
            strain: Decimal | float | int,
            phase_offset: float | int = np.pi / 2
        ) -> None:

        self.frequency = frequency
        self.strain = strain
        self.phase_offset = phase_offset

        """
        Stores a gravitational wave with a (dimensionless) strain of form
        s(t) = strain * sin(2 * Pi * frequency * t + phase_offset)
        """


def GW_strain(
        gw: GravWave,
        time: float | int | Decimal
    ) -> Decimal:

    """
    Calculates the change in strain of a GW as a function of time.
    """

    argument = Decimal(2) * pi() * Decimal(gw.frequency) * Decimal(time) + Decimal(gw.phase_offset)
    return Decimal(gw.strain) * Decimal(sin(argument % (Decimal(2) * pi())))

zeroGW = GravWave(frequency = 1, strain = 0, phase_offset = 0)

'''
Tungsten Test Mass Geometries
'''


class StanfordMass:
    def __init__(
        self,
        name: str = "Stanford",
        height: float | int = 0.03,                         # in meters
        inner_radius: float | int = 0.068,                  # in meters
        outer_radius: float | int = 0.078,                  # in meters
        final_integration_angle: float | int = 2.97         # rad (corresponds to 170°)
    ) -> None:

        self.name = name
        self.height = height                                        # Height of the ring in meters
        self.inner_radius = inner_radius                            # Inner radius of the ring in meters
        self.outer_radius = outer_radius                            # Outer radius of the ring in meters
        self.final_integration_angle = final_integration_angle      # Angular extent of the ring segment in rad


class StanfordMassSimplified:
    def __init__(
        self,
        name: str = "StanfordSimplified",
        mean_radial_distance: float | int = 0.073,      # mean radial distance
        mass: float | int = 1.25,                       # total mass in kg
    ) -> None:

        self.name = name
        self.mean_radial_distance = mean_radial_distance        # Radius of the thin ring around the baseline in meters
        self.mass = mass                                        # Total mass of the ring in kg


class TestMass:
    def __init__(
        self,
        experiment: StanfordMass | StanfordMassSimplified,
        radial_distance: float | int,
        mass_density: float | int = 19.25 * 10 ** 3
    ) -> None:

        self.experiment = experiment     # TestMass used in the corresponding experiment
        self.radial_distance = radial_distance                          # Radial distance from the reference point (usually center of mass) to the baseline
        self.mass_density = mass_density                                # Mass density of tungsten in kg / m^3 (StanfordMass only, the simplified ring has its total mass)

        # The simplified ring is a thin ring centred on the baseline. Its potential on the axis is - G M / sqrt(z^2 + R^2); off the axis, it would need elliptic integrals.
        # A radial distance would be ignored silently, so it is rejected. StanfordMass takes it into account.
        if isinstance(experiment, StanfordMassSimplified) and radial_distance != 0:
            raise ValueError(
                f"StanfordMassSimplified is a thin ring centred on the baseline and has no radial distance (given: {radial_distance} m). Use StanfordMass for a mass off the axis."
            )


class GGN_Noise_Model:
    def __init__(
        self,
        type: str | None = None,                 # Noise level: "NLNM" or "NHNM" (models "underground" and "seismic"), "low" or "high" (model "atmospheric")
        frequencies: np.ndarray | None = None,
        rng: int | None = None,
        model: str = "underground"               # "underground", "seismic" or "atmospheric", see gravity_gradient_noise_potential
    ) -> None:

        self.type = type
        self.frequencies = frequencies
        # Seed of the random GGN phases. It fixes the noise realization: The modes are drawn once per realization (see ggn_modes) and used at every evaluation of the potential.
        self.rng = rng if rng is not None else int(np.random.default_rng().integers(2**32))
        self.model = model


# END OF FILE

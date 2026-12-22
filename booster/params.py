"""Vehicle, world and task parameters.

Numbers marked [pub] come from public sources (see docs/RESEARCH.md); numbers marked
[est] are my engineering estimates because SpaceX does not publish them. Change
them freely; the tests only check physics consistency, not these values.
"""
from dataclasses import dataclass, field, replace
import math


@dataclass
class Vehicle:
    # --- geometry (Falcon 9 first stage, landing configuration) ---
    length: float = 41.2          # m [pub, approx: first stage ~41 m]
    radius: float = 1.83          # m [pub: 3.66 m diameter]
    l_engine: float = 15.0        # m, CoM -> gimbal point (CoM sits low when tanks are empty) [est]
    l_bottom: float = 17.0        # m, CoM -> leg feet along the body axis [est]
    l_fins: float = 18.0          # m, CoM -> grid fins (top of interstage) [est]
    l_cp: float = 6.0             # m, CoM -> centre of pressure, above CoM with fins out (stabilising) [est]
    leg_span: float = 18.0        # m [pub: ~18 m span]

    # --- mass ---
    dry_mass: float = 25_600.0    # kg [est: public estimates ~22-26 t for Block 5]
    prop_mass: float = 6_000.0    # kg of landing propellant left at the start of the episode [est]

    # --- engine (single centre Merlin 1D for the landing burn) ---
    thrust_max: float = 845e3     # N, sea level [pub]
    throttle_min: float = 0.40    # [pub: Merlin 1D "can throttle to 40%"]
    isp: float = 282.0            # s, sea level [pub]
    gimbal_max: float = math.radians(5.0)       # rad [est; not published]
    gimbal_rate: float = math.radians(20.0)     # rad/s [est]
    throttle_tau: float = 0.15    # s, first-order throttle lag [est]
    ignition_delay: float = 0.6   # s from ignite command to thrust [est]

    # --- aerodynamics (crude cylinder + grid fins) ---
    cd_axial: float = 0.9         # on end area pi r^2 [est]
    cd_normal: float = 1.2        # on side area L*2r (cross-flow drag) [est]
    fin_area: float = 1.5         # m^2 effective per fin pair channel [est]
    fin_cl_max: float = 0.7       # force coefficient at full deflection (~20 deg) [est]
    fin_rate: float = 2.0         # normalised deflection units per second [est]

    # --- cold-gas RCS (nitrogen thrusters near the top) ---
    rcs_torque: tuple = (15e3, 15e3, 8e3)   # N*m max about body x, y, z [est]

    inertia_k2: tuple | None = None     # optional (transverse, transverse, axial) radii of gyration squared, m^2

    @property
    def wet_mass(self) -> float:
        return self.dry_mass + self.prop_mass

    def inertia_per_kg(self):
        """Radii of gyration squared (transverse, transverse, axial): the preset's own values if it has them,
        else a uniform solid cylinder."""
        if self.inertia_k2 is not None:
            return tuple(self.inertia_k2)
        kt = self.length ** 2 / 12.0 + self.radius ** 2 / 4.0
        ka = self.radius ** 2 / 2.0
        return (kt, kt, ka)


@dataclass
class World:
    g: float = 9.81
    g0: float = 9.80665
    rho0: float = 1.225           # kg/m^3 sea level
    scale_height: float = 8500.0  # m
    dt: float = 0.01              # physics step (s)
    substeps: int = 5             # physics steps per control step -> 20 Hz control
    max_time: float = 70.0        # s per episode


@dataclass
class Task:
    """Initial-state ranges and success criteria. See TASKS below for the curriculum."""
    name: str = "terminal"
    alt: tuple = (900.0, 1500.0)          # m, CoM altitude at start
    vz: tuple = (-120.0, -80.0)           # m/s
    horiz_offset: float = 60.0            # m, max |x|,|y| offset from the pad
    horiz_vel: float = 8.0                # m/s, max |vx|,|vy|
    tilt_max: float = math.radians(5.0)   # rad, initial tilt from vertical
    omega_max: float = math.radians(2.0)  # rad/s, initial body rate magnitude per axis
    engine_lit: bool = True               # start with the engine already burning
    aero: bool = True
    wind_mean: float = 0.0                # m/s, max mean horizontal wind speed
    gust_sigma: float = 0.0               # m/s, Ornstein-Uhlenbeck gust std
    gust_tau: float = 4.0                 # s
    obs_noise: bool = False
    randomize_vehicle: bool = False       # domain randomisation of mass/Isp/thrust/aero/lag
    noisy_state: bool = False             # controllers also get the noisy state, no wind sensor, nominal dry mass
    # touchdown success (Blackmore: 10 m drone-ship accuracy) [pub/est]
    pad_radius: float = 10.0
    max_vz_td: float = 2.0                # m/s [est]
    max_vh_td: float = 1.0                # m/s [est]
    max_tilt_td: float = math.radians(5.0)
    max_omega_td: float = math.radians(5.0)
    # optional tower catch (chopsticks). If catch=True the episode ends at the arm plane.
    catch: bool = False
    tower_xy: tuple = (0.0, 0.0)          # catch point (between the arms)
    catch_height: float = 50.0            # m, height of the arm plane [Kumar & Dubey 2612.06528]
    pin_height: float = 20.0              # m, catch pins above CoM [est]
    catch_radius: float = 1.0             # m [2612.06528]
    catch_vz: float = 2.0                 # m/s [2612.06528]
    catch_vh: float = 1.0                 # m/s [2612.06528]
    catch_tilt: float = math.radians(5.0)
    catch_omega: float = math.radians(5.0)
    tower_half: float = 5.0               # m, half width of the square tower, centred 12 m behind the catch point [est]
    tower_height: float = 144.0           # m [est]


# Curriculum: each stage is a Task. Train on one, warm-start the next.
TASKS = {
    # 0: short, slow, engine already lit, no wind: learn attitude + braking
    "drop": Task(name="drop", alt=(250.0, 400.0), vz=(-70.0, -55.0), horiz_offset=20.0,
                 horiz_vel=3.0, aero=True),
    # 1: the last ~1 km of a landing burn, with lateral divert
    "terminal": Task(name="terminal"),
    # 2: full landing burn: coast at near-terminal speed, choose when to light the engine (hoverslam)
    "landing_burn": Task(name="landing_burn", alt=(2500.0, 3500.0), vz=(-280.0, -200.0),
                         horiz_offset=120.0, horiz_vel=15.0, engine_lit=False,
                         wind_mean=8.0, gust_sigma=3.0),
    # 3: same plus noise and vehicle randomisation (the sim2real-style stage)
    "landing_burn_dr": Task(name="landing_burn_dr", alt=(2500.0, 3500.0), vz=(-280.0, -200.0),
                            horiz_offset=120.0, horiz_vel=15.0, engine_lit=False,
                            wind_mean=12.0, gust_sigma=4.0, obs_noise=True, randomize_vehicle=True),
    # 4: chopstick catch: hit a 1 m window 50 m up next to a tower, kinematic grader
    "catch": Task(name="catch", alt=(900.0, 1500.0), vz=(-120.0, -80.0), horiz_offset=60.0,
                  horiz_vel=8.0, catch=True, wind_mean=5.0, gust_sigma=2.0),
    # 5: landing_burn_dr, but every controller (classical ones too) flies on the noisy measurements,
    # without a wind sensor and with the nominal dry mass. In landing_burn_dr the cascade reads the true state.
    "landing_burn_sensed": Task(name="landing_burn_sensed", alt=(2500.0, 3500.0), vz=(-280.0, -200.0),
                                horiz_offset=120.0, horiz_vel=15.0, engine_lit=False, wind_mean=12.0,
                                gust_sigma=4.0, obs_noise=True, randomize_vehicle=True, noisy_state=True),
    # 6: the whole thing: full burn from 2.5-3.5 km, engine off at the start, into the tower arms
    "burn_catch": Task(name="burn_catch", alt=(2500.0, 3500.0), vz=(-280.0, -200.0), horiz_offset=120.0,
                       horiz_vel=15.0, engine_lit=False, catch=True, wind_mean=8.0, gust_sigma=3.0),
}


def get_task(name: str, **overrides) -> Task:
    if name not in TASKS:
        from . import vehicles  # noqa: F401  (registers the accurate-vehicle tasks: landing_burn_f9, catch_sh)
    return replace(TASKS[name], **overrides)

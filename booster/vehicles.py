"""Vehicle presets with sourced numbers. `Vehicle()` (params.py) stays the default the existing runs were trained on;
these presets are the accurate versions. Tags: [pub] published, with the source in the comment; [fit] fitted to
webcast telemetry by scripts/fit_telemetry.py; [est] engineering estimate (SpaceX does not publish it).

Sources
  F9   SpaceX Falcon 9 vehicle page; Wikipedia "Falcon 9 Block 5" and "SpaceX Merlin" (retrieved Dec 2026);
       Spaceflight101 "Falcon 9 FT" (stage 42.6 m, ~47 m with interstage, legs ~2,100 kg, ~18 m span).
  SH   Wikipedia "SpaceX Super Heavy" (71 m with the 1.8 m vented interstage, 9 m, 275 t dry, 33 Raptor 2,
       73.5 MN, Isp 327 s sea level, landing on the inner 13 then the centre 3 engines).
  Telemetry: shahar603/Telemetry-Data (speed and altitude read off SpaceX webcasts), 5 RTLS landings 2017-2018.
"""
import math
from .params import Vehicle, Task, TASKS

# --- Falcon 9 Block 5 first stage, landing configuration -------------------------------------------------
# Mass budget used for the CoM and inertia [est]: tanks and structure 16 t spread over 1.6-42.6 m above the
# bell exits, engines and octaweb 5.5 t at 1.5 m (9 x 470 kg Merlin 1D [pub] plus thrust structure), legs
# 2.1 t at ~6 m [pub mass], interstage and fins 1.9 t at ~45 m, ~6 t of landing propellant low in the tanks.
# That puts the CoM ~17 m above the bell exits and the transverse inertia near 6.2e6 kg m^2 (k^2 ~ 197 m^2).
F9_B5 = Vehicle(
    length=47.1,                # m [pub 42.6 m stage + est 4.5 m interstage]
    radius=1.83,                # m [pub: 3.66 m]
    l_engine=15.4,              # m CoM -> centre-engine gimbal [est from the mass budget]
    l_bottom=19.0,              # m CoM -> feet: CoM 17 m above the bells, feet 2 m below them [est]
    l_fins=29.7,                # m CoM -> grid-fin hinge line, 1.4 m below the interstage top [est]
    l_cp=8.0,                   # m CoM -> centre of pressure (fins out, engine first) [est]
    leg_span=18.0,              # m [pub]
    dry_mass=25_000.0,          # kg [est: 22.2 t empty per Wikipedia/Spaceflight101 + legs and fins; range 22-26 t]
    prop_mass=8_000.0,          # kg at landing-burn ignition [fit: real burns run 27 s at 70-95% throttle, ~6-7 t; see results/telemetry_fit.md]
    thrust_max=845e3,           # N sea level, one Merlin 1D [pub]
    throttle_min=0.40,          # [pub: Merlin 1D throttles to 40%]
    isp=282.0,                  # s sea level [pub]
    gimbal_max=math.radians(5.0),     # [est; not published]
    gimbal_rate=math.radians(20.0),   # [est]
    throttle_tau=0.15,          # s [est]
    ignition_delay=0.6,         # s [est]
    cd_axial=1.05,              # on the end area, engine first [fit: pre-burn deceleration near Mach 1, ~1.1-1.3]
    cd_normal=1.2,              # [est]
    fin_area=1.8,               # m^2 per fin: ~1.2 x 1.5 m titanium grid fins [est from photos]
    fin_cl_max=0.7,             # [est]
    fin_rate=2.0,               # [est]
    rcs_torque=(15e3, 15e3, 8e3),     # N m [est: nitrogen thrusters on the interstage, thrust not published]
    inertia_k2=(197.0, 197.0, 2.6),   # m^2 [est from the mass budget above]
)

# --- Super Heavy (Block 1/2) for the tower catch ---------------------------------------------------------
# Landing on the centre 3 Raptor 2 engines. Raptor 2 sea-level thrust ~2.26 MN [pub, Wikipedia "SpaceX Raptor"],
# 73.5 MN / 33 = 2.23 MN [pub]. Minimum throttle is not published; 40% [est]. With 3 engines at 40% the stage can
# hover (thrust 2.7 MN vs ~2.9 MN weight), so a catch is a slow, controlled hover rather than a hoverslam.
SUPER_HEAVY_B2 = Vehicle(
    length=71.0,                # m [pub]
    radius=4.5,                 # m [pub: 9 m]
    l_engine=21.5,              # m [est: CoM ~24 m above the bells with engines 33 x ~1.6 t at the base]
    l_bottom=24.0,              # m CoM -> bell exits (no legs) [est]
    l_fins=43.8,                # m CoM -> grid fins, 3.2 m below the top [est]
    l_cp=10.0,                  # m [est]
    leg_span=9.0,               # no legs: the body diameter stands in
    dry_mass=275_000.0,         # kg [pub]
    prop_mass=60_000.0,         # kg at the start of the catch approach [est: residual propellant is not published; 25 t ran dry before the arms]
    thrust_max=3 * 2.23e6,      # N, centre 3 Raptor 2 [pub per-engine average]
    throttle_min=0.40,          # [est]
    isp=327.0,                  # s sea level [pub]
    gimbal_max=math.radians(15.0),    # [est: Raptor gimbals far more than Merlin]
    gimbal_rate=math.radians(20.0),   # [est]
    throttle_tau=0.25, ignition_delay=0.8,
    cd_axial=1.0, cd_normal=1.2,
    fin_area=24.0,              # m^2 per fin [est: ~4 x 6 m stainless fins, ~3 t each [pub]]
    fin_cl_max=0.7, fin_rate=1.0,
    rcs_torque=(6e5, 6e5, 3e5),       # N m [est]
    inertia_k2=(520.0, 520.0, 14.0),  # m^2 [est]
)

PRESETS = {"default": Vehicle(), "falcon9_b5": F9_B5, "superheavy_b2": SUPER_HEAVY_B2}


def get_vehicle(name: str = "default") -> Vehicle:
    return PRESETS[name]


# Tasks that match the presets. The landing burn starts where real RTLS burns start (webcast telemetry: ignition
# near 3.7-4.0 km at ~290-300 m/s); the catch puts Super Heavy's hardpoints at the arm height.
ACCURATE_TASKS = {
    "landing_burn_f9": Task(name="landing_burn_f9", alt=(3600.0, 4300.0), vz=(-310.0, -280.0), horiz_offset=120.0,
                            horiz_vel=15.0, engine_lit=False, wind_mean=8.0, gust_sigma=3.0),
    "catch_sh": Task(name="catch_sh", alt=(900.0, 1500.0), vz=(-90.0, -60.0), horiz_offset=60.0, horiz_vel=8.0,
                     catch=True, catch_height=110.0, pin_height=42.0, catch_radius=1.0, tower_radius=6.0,
                     wind_mean=5.0, gust_sigma=2.0),
}
TASKS.update(ACCURATE_TASKS)

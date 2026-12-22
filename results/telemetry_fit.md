# Sim vs real landing burns (webcast telemetry)

Speed and altitude read off SpaceX webcasts (shahar603/Telemetry-Data), five return-to-launch-site landings. Figure: renders/telemetry_fit.png.

| Landing | ignition altitude | speed at ignition | burn length | Cd·A/m near Mach 1 | Cd (axial) if m = 30 t | ignition mass the throttle range allows | propellant used | sim outcome | sim burn length |
|---|---|---|---|---|---|---|---|---|---|
| SAOCOM 1A | 4.4 km | 296 m/s | 28 s | 4.78e-4 m²/kg | 1.36 | 36.5-51.2 t | 4.9-6.9 t | landed | 28 s |
| NROL-76 | 4.0 km | 300 m/s | 26 s | 3.98e-4 m²/kg | 1.13 | 27.2-49.2 t | 3.9-7.1 t | landed | 28 s |
| SpaceX CRS-11 | 4.0 km | 303 m/s | 28 s | 4.18e-4 m²/kg | 1.19 | 28.2-51.5 t | 4.2-7.6 t | landed | 29 s |
| SpaceX CRS-12 | 3.9 km | 300 m/s | 27 s | 3.98e-4 m²/kg | 1.13 | 26.5-50.5 t | 3.9-7.4 t | landed | 28 s |
| X-37B OTV-5 | 4.0 km | 302 m/s | 26 s | 3.92e-4 m²/kg | 1.12 | 26.0-49.5 t | 3.8-7.2 t | landed | 29 s |

Reading it: before ignition the stage is decelerating at 5-7 m/s² with the engine off, so drag exceeds its weight near Mach 1; that fixes Cd·A/m. During the burn the implied throttle stays inside the Merlin's 40-100% band only for a limited range of masses, which brackets the stage's mass at ignition and the propellant the burn uses. Values in booster/vehicles.py marked [fit] come from this table. Altitude readouts are quantised to 0.1 km, so ignition altitude is good to about ±100 m.

# NetworkTables pathing

`vision_bot_main` uses its existing NT4 client and runs pathing in a separate
20 ms control loop with one context. It uses the roboRIO’s fused pose and loads
its settings from `/root/constants/vision-bot/pathing.json` before camera startup.

The live navgrid MJPEG stream is enabled by default when pathing runs. It serves
`/navgrid` on port 4975 and shows red obstacles, the green grid route, the blue
fitted spline, magenta control waypoints, and a cyan target-velocity arrow.
Frames are limited to 10 Hz. Set `streamer.enabled` to `false` to disable
visualization while keeping pathing enabled.

## Inputs from the roboRIO

| Topic | NT type | Meaning |
| --- | --- | --- |
| `/DriveState/Pose` | `struct:Pose2d` | Current fused robot pose |
| `/DriveState/Speeds` | `struct:ChassisSpeeds` | Measured robot-relative velocity |
| `/COS/Pathing/Goal` | `struct:Pose2d` | Desired field position and robot heading |

Publish the two poses in the same fixed field frame, in meters. The roboRIO
handles alliance conversion. Refresh pose and goal while pathing is requested,
including repeated values. Unpublish the goal to cancel immediately. A pause
longer than `command_timeout_ms` also makes the input stale.

Publish robot-relative speeds with FPGA capture timestamps on the same NT server.
The Orin uses the NT local timestamps to compare sample ages and rotates the
measured velocity into the field frame using the current pose heading. Missing,
future, or expired speeds prevent motion. Use the current roboRIO publisher
that sends repeated speeds, including zero when stationary.

COS treats mapped obstacle cells overlapping the robot's starting footprint as free. Collision
and robot-radius checks still apply to every other obstacle and the field
boundary.

## Command to the roboRIO

`/COS/Pathing/Command` is a `double[]` with exactly seven fields, published as a
single frame. Metadata and velocities must be read together, not from separate
topics.

| Index | Value | Units |
| --- | --- | --- |
| 0 | Target `vx`, field-relative | m/s |
| 1 | Target `vy`, field-relative | m/s |
| 2 | Target `omega`, positive counterclockwise | rad/s |
| 3 | Status code below | Integer encoded as a double |
| 4 | Pose input server timestamp | NT server microseconds |
| 5 | Goal input server timestamp | NT server microseconds |
| 6 | Command creation server timestamp | NT server microseconds |

Input timestamps identify the samples used for planning, not later heartbeats
received during the calculation. Creation time is converted from the COS local
NT clock using its server time offset. Unavailable input timestamps or an
unavailable server-time offset are represented by zero, never NaN.

| Code | Status | Meaning |
| --- | --- | --- |
| 0 | Inactive | Inputs have not been published, or orderly shutdown |
| 1 | Following | Valid translation and/or rotation command |
| 2 | ReachedGoal | Within both position and heading tolerances |
| 3 | InvalidInput | Invalid pose or command |
| 4 | StaleInput | Missing, future, or expired input timestamp |
| 5 | NoPath | No grid route exists |
| 6 | FitFailed | No usable clear spline/lookahead could be produced |
| 7 | Disconnected | NT connection or server time synchronization is unavailable |

Only status **1** can have nonzero velocity components. All other statuses set
all three components to zero. COS checks sample availability when reading inputs
and checks the NetworkTables connection immediately before publishing. Status changes are logged once
per transition. An orderly stop joins the pathing worker and publishes a final
zero command; a disconnected client cannot deliver that zero until reconnecting.

The roboRIO consumer must validate the array length, finite values, status,
input/creation timestamps, and whether the command belongs to its current goal.
It must stop/brake on any invalid or stale command, on cancellation, and whenever
the robot is disabled. It must enforce an independent **250 ms command watchdog**
using server-time age as well as local receipt age; receiving a cached command
does not make it fresh. Keep the consumer's maximum command age no longer than
COS's `command_timeout_ms`. These checks and actual drivetrain actuation
are not implemented in this repository.

## Following and configuration

A* searches the eight-connected grid using octile distance and keeps separate
states for each incoming direction. Edge cost includes travel distance and turn
angle. At each cell the planner computes clearance to the closest obstacle or
field edge after subtracting the footprint radius. Within the preferred margin,
it adds a distance penalty with multiplier
`clearance_weight * (1 - clearance / preferred_clearance_m)^2`, averaged across
the edge endpoints. Setting either clearance parameter to zero disables this
preference. Narrow passages remain usable when the robot fits.

Visibility simplification compares clearance-weighted segment lengths. The
fitter can try one extra refinement to reduce this cost while retaining the
original collision-free fit if the candidate fails. The continuous spline
collision check is independent of the soft cost.

Each cycle the follower samples the new spline at most 2 cm apart. It limits
speed using curvature, passes backward from a stopped goal to anticipate
braking and the command hold cap, then passes forward from measured along-path
speed. It aims at a visible point up to 0.5 m ahead. Field velocity changes
are limited using elapsed loop time. The hold-distance cap, collision check,
stops and invalid inputs take priority over smoothness. Any non-following
status clears the previous command.

Within 5 cm of the goal,
translation stops. The node uses the shortest angular error and caps rotation
at 1 rad/s by default. `ReachedGoal` also requires heading to be within 3 degrees.
Set the rotation cap to zero to disable rotation and use position alone for goal
completion. Live pathing uses a circular robot radius of **0.19 m**
(0.38 m diameter). Route search, spline collision checks, field boundaries,
and velocity lookahead all enforce this clearance from blocked navgrid cells.
The stream draws obstacles from the original navgrid in red.
The navgrid should describe obstacles without pre-inflating for the robot;
existing baked-in margins remain additional clearance. Set
`robot_radius_m` to override the radius (zero uses a point footprint).

| JSON field | Shipped value |
| --- | --- |
| `navgrid` | `/root/constants/assets/navgrid.json` |
| `topics.pose` | `/DriveState/Pose` |
| `topics.velocity` | `/DriveState/Speeds` |
| `topics.goal` | `/COS/Pathing/Goal` |
| `topics.command` | `/COS/Pathing/Command` |
| `streamer.enabled` | `true` |
| `streamer.port` | 4975 |
| `streamer.field_image` | `/root/constants/assets/field.png` |
| `period_ms` | 20 |
| `command_timeout_ms` | 250 |
| `robot_radius_m` | 0.19 |
| `lookahead_m` | 0.5 |
| `max_translation_mps` | 2.0 |
| `max_rotation_radps` | 1.0 |
| `velocity_timeout_ms` | 100 |
| `max_acceleration_mps2` | 1.5 |
| `max_deceleration_mps2` | 1.5 |
| `max_lateral_acceleration_mps2` | 1.5 |
| `preferred_clearance_m` | 0.30 |
| `clearance_weight` | 3.0 |
| `turn_penalty` | 0.3 meters/radian |

Use absolute paths for the navgrid and field image.

## Validation

Before driving, measure the farthest bumper corner from the drivetrain origin
and verify `robot_radius_m` covers the footprint in all headings. The shipped
radius is retained for comparison. The acceleration limits are provisional.

Run `tests/pathing_test` from the repository root on the Orin with the shipped
map. The timing case reports search, fitting and 95th-percentile planning times
with a target below 20 ms. The debug spline message includes those per-cycle
durations, expanded state count, route cost, curvature (1/m) and speed (m/s).
Verify fresh speed samples during standstill and motion, watchdog braking on
loss of updates, and measured stopping distance before tuning the limits.

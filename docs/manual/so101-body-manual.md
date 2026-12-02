# SO101 body manual — 0.1.0 observed, calibration unverified

Latest calibration continuation: user authorized necessary calibration and
explicitly approved fixed-base restart. Active articulation is `/World/Robot`,
fixed-base verified, gains1000/10, armforce10/gripperforce0.02 and position iterations32. Recorded
zero holds and wrist-roll/shoulder-pan probes pass .002rad endpoint bounds;
nonzero native velocities require per-step investigation before claiming settling.
Remaining joint/gripper/reset, TCP/Jacobian and pickup calibration is in progress.
The original v0.1 manual and older snapshots below remain historical/unverified.
Read [current session evidence](../evidence/2026-10-19-authorized-calibration/info.md)
and the current milestone for the actual latest state.


MacBook live verification on 2026-10-19 confirmed the SO101 USD scene on Isaac
Sim `6.2.0-rc.14+release.52805.02189a84.gl`, articulation `/World/Robot/base`,
six native revolute-joint mappings and two 640×480 cameras. It stayed paused at
0.03333333507180214 seconds with every joint position/velocity zero. Physics
timestep is 1/60 second. No movements or calibration probes were performed.

The machine-readable [manual](../robots/so101/body-manual.v0.1.json) blocks SO101
movement until a real asset and verified bounded skill policy are recorded.
Do not mark it calibrated solely because state lists joints. Calibration status
is maintained by Astra using asset inspection and measured evidence, never by Jev.
The original empty v0 manual and earlier TestArm evidence remain historical.

## Observed native mapping

These limits are runtime radians. Each path is `/World/Robot/joints/<name>`;
the mapping came from native physics DOF paths, not name matching. Every joint's
authored axis is Z **in its own joint frame**, whose rotations and offsets are
recorded in the JSON manual. Positive camera/world directions remain untested.

| Index | Joint | Parent → child | Lower | Upper |
| --- | --- | --- | ---: | ---: |
| 0 | shoulder_pan | base → shoulder | -1.919859886 | 1.919859886 |
| 1 | shoulder_lift | shoulder → upper_arm | -1.745329857 | 1.745329857 |
| 2 | elbow_flex | upper_arm → lower_arm | -1.745329857 | 1.570799947 |
| 3 | wrist_flex | lower_arm → wrist | -1.658059835 | 1.658059835 |
| 4 | wrist_roll | wrist → gripper | -2.792530060 | 2.792530060 |
| 5 | gripper | gripper → jaw | -0.174532995 | 1.745329857 |


## Current numeric Jev movement limits

The native table above describes **absolute joint positions** `q` in radians,
from the machine-readable manual's recorded mapping. It is not a list of movement
sizes. Fresh live lower/upper limits take precedence over these recorded values.
The experimental `jev-joints-run` route proposes six signed changes `delta_q`,
then computes each target as `q_measured + delta_q`. Zero change holds the
measured target; it does not mean absolute angle zero or a physical joint lock.

The route uses native numerical Score answers with the fixed conversion
`delta_q = 0.5 * (score - 1)`: score 0 means -0.5 rad, score 1 means zero,
and score 2 means +0.5 rad. Fractional scores give fractional deltas, without a
preset increment grid, clipping or deadband. This is a mapped ordinal expected
score, not a provider free-regression primitive; a central score can reflect
uncertain opposite directions. Numeric limits alone do not establish useful
motion or clearance.

The existing [experimental profile](../robots/so101/experimental-pickup.v1.json)
and the numeric route combine as follows. These are command limits, not calibrated
physical effects. Native limits and speed limits can narrow them further.

| Current phase | Existing Astra profile delta cap | Effective numeric Jev delta interval | Peak commanded speed cap |
| --- | ---: | --- | ---: |
| idle_return, free_approach | 0.55 rad | -0.5 through +0.5 rad per joint | 0.5 rad/s |
| pinch_advance | 0.05 rad | -0.05 through +0.05 rad per joint | 0.1 rad/s |
| gripper_close: arm joints | near profile; closure arm hold tolerance 0.002 rad | exactly 0 proposed delta | 0.1 rad/s arm bound |
| gripper_close: gripper | 0.25 rad | -0.25 through 0 rad; no opening | 0.25 rad/s |
| small_lift, hold: arm joints | 0.05 rad | -0.05 through +0.05 rad | 0.1 rad/s |
| small_lift, hold: gripper | 0.05 rad | -0.05 through 0 rad; no opening | 0.1 rad/s |

The Astra profile's free cap remains 0.55 rad; the new Jev global cap makes the
intersection 0.5 rad. The route does not raise or rewrite the underlying profile.
For each joint, intersect global `[-0.5,+0.5]`, the current phase interval,
`[native_lower-q_measured, native_upper-q_measured]`, and the speed/duration limit.
The context reports this exact permitted delta interval and its corresponding
Score interval. Narrowing the interval never rescales the Score mapping. For
example, near motion allows score 0.9 through 1.1; a closure arm requires score 1.

All six absolute targets share one duration. Smoothstep peak target speed is
`1.5 * abs(delta_q) / duration`; the runtime uses the stricter native, gateway
and phase speed cap. The recorded route caps duration at **2 simulation seconds**
(the native API's broader duration range is 0.1–10 seconds). A proposed target
outside any intersection is rejected, never silently clipped. Fresh measured
identity/state, control lease, recording, failure reconciliation and cleanup
remain required. Accepted commands do not prove contact, grasp or pickup.

Runtime stiffness/damping read back as approximately 17.800001/0.600000 for all
six joints; effort limit 10 and asset velocity limit 10 rad/s. The gateway cap
remains 1 rad/s. Authored degree-based gains are approximately 0.310668617 and
0.010471975. Multiplying those by 180/pi matches the observed runtime radian
gains; this numeric consistency is not a tracking test or evidence of overrides.

The generated stage root-file hash matches the Windows handoff:
`205a28b9a714d68d781f0b883ab84f9570d92b2bc4a3907c882865c9ed524cb5`.
Root and session layers report dirty. The hash excludes in-memory edits and
dependencies. The robot dependency hash was verified locally in the previous
reuse pass and reported by Windows; the current MCP does not rehash that dependency.

The front image shows the yellow arm, table and red cube. The wrist image shows
the fingers and table edge; the cube is not visible. Default-time world camera
matrices and optics are observed; local source mounts and ROS conversion are
separately attributed to source/Windows records. No calibrated pixel-to-world
mapping, settled home pose, reset behavior or gripper opening direction is known.

The live manifest lists nine CollisionAPI entries, including seven robot Xform
parents, and excludes instance proxies. Effective cooked shapes, filters and
contacts remain unverified. The Windows offline report's 17 descendant meshes
does not prove their PhysX collision participation. See the
[next-phase plan](so101-calibration-plan.md) and
[MacBook evidence](../evidence/2026-10-19-so101-live/info.md).

## Asset and frames

Record the trusted asset's source/version/hash, articulation prim, stage units,
root transform, controller version and tested drive settings. Windows must select
the trusted stage locally at startup. The gateway has no remote file-load API.
Include drives, limits, collision geometry, an overview camera and a test object.
Record object reset behavior separately from robot reset behavior.

For every actual joint record its exact name, parent/child links, joint type,
units, limit range, conservative working range, zero pose, home position, axis
and the frame defining it, positive direction, drive stiffness/damping/effort
limits, and tested speed cap. The live metadata above is recorded, while working
ranges, empirical direction, home pose and tested control behavior remain
**unverified**. Do not populate those from generic SO101 documentation.

For every camera record the gateway name, prim/frame, position/orientation,
resolution, image-axis convention, and any established world/image transform.
A camera name or image alone establishes no metric transform. Current gateway
snapshots carry simulation time; traces also record client UTC receipt times.

## Calibration record

From an inspected, paused, known pose choose one bounded revolute joint. Set
a conservative local range, probe size and speed from asset evidence before
authorizing a deterministic calibration probe. Save the complete starting state
and image. Execute one small positive probe, then measure and capture again.
Only after interpreting that result consider a return or negative probe. Each
probe is a separate validated command with fresh state and a lease.

Record for each probe: manual/asset/controller versions; joint; starting pose;
requested absolute target and duration; actual position and residual; uncommanded
joint motion; before/after images; camera identity; and locally observed motion.
An observed image direction applies to that pose and camera only. A failed or
ambiguous probe ends the sequence. Returning to home is another motion requiring
its own validation, not automatic recovery.

Gripper modeling, mimic/coupling, opening/closing direction, usable travel,
object contact and grasp detection need separate verification. A joint reaching
a target or fingers appearing closed does not prove grasp. The current API
supports bounded revolute joints in radians; prismatic control needs an explicit
gateway extension. FK/IK is unimplemented and must be validated separately.

## Wrist motion and gripper orientation

The existing JSON records three different articulations: `wrist_flex` connects
`lower_arm` to `wrist`, `wrist_roll` connects `wrist` to the `gripper` body, and
`gripper` connects that body to the moving `jaw`. Wrist motion changes the
downstream gripper pose; jaw articulation changes the opening relative to the
gripper body. Upstream shoulder/elbow movement also affects the tool pose, and
wrist rotation can move the fingertips as well as change their orientation.
Opening the jaw does not substitute for placing and orienting the whole gripper.

Each recorded axis is Z in a **different joint-local frame**. The JSON's
`local_frame_body0` and `local_frame_body1` contain positions and `rotation_wxyz`
quaternions relative to parent and child links. They are historical structural
metadata, not current world transforms or a calibrated instruction to move up,
down, left, right, clockwise or counterclockwise. The planner uses this full
manual to interpret the chain and joint frames when matching physical goals to
motor corrections. Missing fields remain unknown; the JSON manual, Jev input
projection, version, status and task bindings are unchanged.

In the [terminal-stop trial review](../evidence/2026-10-20-jev-terminal-stop-trial-001/evaluator/wrist-orientation-review.md),
the last two approach moves raised measured `wrist_flex` from about 0.50 through
0.75 to 0.90 radians while upstream and gripper targets stayed nearly fixed.
Those targets were `shoulder_pan=0.03999937`, `shoulder_lift=0.30116218`,
`elbow_flex=-0.24918923`, `wrist_roll≈0`, and `gripper=0.39999011` radians.
Maximum absolute wrist-flex residual was about 0.000118 radians; small upstream
measured changes remain, so this was wrist-dominant rather than isolated motion.
The fingers pitched farther downward in that particular pose without becoming
aligned around the block. `wrist_roll` stayed near zero and was not exercised.
This is pose-local evidence, not a global flex sign rule or a calibrated roll
direction. The historical 0.90-radian approach reference is **not a desired grasp
angle**.

The observation belongs to `/World/Robot` in the fixed-base experimental profile
and the [trial's bound task](../evidence/2026-10-20-jev-terminal-stop-prompt-001/authored/pickup.task.json),
whose scene root hash is
`0ff006c4077a4172ef5e795143503546a571b2998b275aaca71d90a8baae68b3`.
Its [saved trace](../evidence/2026-10-20-jev-terminal-stop-trial-001/runtime-001/trace.json)
and front snapshots camera011/016/021 are the source. Do not transfer this local
effect after asset, scene, camera, drive, controller or starting-pose changes
without checking relevant evidence again.

A task's physical guide should describe where the open pads need to sit relative
to the block and table, distinguishing arm placement, gripper orientation and jaw
opening. For the existing approach menu, map a supported coordinated reach to the
authored goalward composite candidate and a supported local correction to an
actual supplied joint nudge; neither description establishes a Cartesian
direction. Evaluate tool orientation and finger placement after each move instead
of treating convergence to the reference as alignment. Near the block, use both
views and the authored smaller-correction criteria to judge whether the pads
straddle it at a suitable depth before closure. State a missing candidate or
unknown local effect in the handoff; do not invent an orientation target or wrist
sign to fill the gap.

The planner must make the physical-goal-to-motor connection explicit:

| Physical role to assess | Native motors and recorded structure | Mapping into the existing task menu |
| --- | --- | --- |
| Place the arm and open gripper relative to the block | `shoulder_pan` base→shoulder, `shoulder_lift` shoulder→upper_arm, `elbow_flex` upper_arm→lower_arm; coordinate with the wrist because all upstream joints affect the downstream pose | Identify whether the current goalward composite or supplied single-joint correction supports the intended placement; name the participating motors and held targets |
| Adjust the downstream tool orientation while checking fingertip position | `wrist_flex` lower_arm→wrist and `wrist_roll` wrist→gripper | Name the available wrist motor candidate and its pose-local evidence; do not infer a world direction from “flex,” “roll,” or local Z |
| Set jaw opening around an already positioned block | `gripper` gripper→jaw | Map to the supplied gripper candidate and its phase constraints; distinguish aperture from whole-tool orientation and preserve the required arm targets |

For every proposed correction, the handoff connects the desired physical
relationship to those actual motor names, their coordinated or held roles, the
available candidate/primitive and current numeric limits, the expected visible
effect with its evidence/frame/uncertainty, and the next observable checkpoint.
Candidate directions remain hypotheses until supported by the current pose's
evidence. This is a planning guide, not new targets, motor calibration or a
prequeued sequence.

## Executable skill policies

Each entry under `skills` must specify `status: verified`, `max_joints`,
`position_tolerance` (radians), and a `joints` map keyed by observed joint names.
Each allowed joint specifies finite `lower`, `upper`, `max_delta`, `max_speed`.
Bounds are checked against fresh state and current backend limits. Speed uses
the smoothstep peak `1.5 * abs(target-current) / duration`, with an additional
1 rad/s global cap. These policies bound targets, not collision dynamics.

Alongside each policy record its evidence, preconditions, required camera/state
observations, applicable start poses, observable success, failure/stop conditions,
and recovery. Astra checks these contextual conditions before submitting a
proposal; numeric validation alone does not evaluate geometry or task success.
Initial skills should be single-joint probes and one calibrated joint nudge.
Add return-to-home and gripper open/close only after their own validation; add
Cartesian reach, pick/place or grasp only when planning and observations support
them. These later skills are not enabled capabilities today.

Any change to the asset, joint mapping, drive configuration, camera, scene
collision geometry or controller semantics invalidates affected calibration.
Version the manual and link new evidence before re-enabling affected skills.

## Primitive and Jev authoring consumers

The current [primitive adapters](so101-control-primitives.md) read these policies
and refuse the observed unverified manual. Named home/rest entries require their
own version-matched targets and evidence; gripper-angle control requires an
independently verified mapping. These fields describe future measured records,
not permission to fill the manual with upstream presets.

On an explicit Jev switch, `$so101-astra-to-jev` uses the calibrated manual and
saved state to compile a bounded task offline. Both manual version and canonical
content hash travel with the task; changing either calibration content or its
version requires reauthoring before execution.

## Evidence-backed local motor guidance

The 2026-10-20 [independent saved-evidence review](../evidence/2026-10-20-jev-action-guidance-001/evaluator/review.md)
and [exact requested/measured table](../evidence/2026-10-20-jev-action-guidance-001/evaluator/motor-table.md)
add sampled local effects without changing this manual's calibration status.
The [action-guidance comparison](jev-action-guidance.md) explains their runtime use.

From the recorded zero pose, a shoulder-lift target of −0.1 rad moved the open
hand upward, farther above the block, ending at −0.099239230 rad. Runtime003
continued negative lift and raised the fingers out of front view. Small joint
residuals did not indicate approach progress. This supports a warning about
repeating that sampled wrong-way correction, not a universal motor sign or a
verified automatic reversal. All six targets were submitted; nominally retained
joints drifted, including accumulated elbow drift in runtime003.

In the saved terminal-stop trial, coordinated positive lift, negative elbow,
positive wrist flex and opening-jaw targets lowered/pitched fingers toward the
block. Subsequent wrist-flex-dominant corrections pitched them farther downward.
They still ended above and image-right of the cube. Astra-only coordinated
approaches also improved the local front/wrist relation but failed to establish
pad depth and grasp. These observations distinguish reach, wrist orientation,
and aperture; they do not establish an individual-joint causal map for mixed
commands. Front image-right/image-down are image coordinates, not calibrated
world directions. A historical wrist target near 0.9 rad is not a desired grasp
angle. Negative jaw changes later closed empty fingers; closure did not prove
capture or useful grip force.

Only the sampled starting configurations and recorded scene/view context are
supported. No numeric neighborhood radius, repeatability/interpolation test,
object-pose match, or transferable safe coordinated correction was established.
The older wrist-range source has a different scene root hash and remains
historical tracking evidence. Current front/wrist names and native joint
identity alone do not attest unchanged cameras, drives or object placement.
Verified per-pose signs for the remaining motions, useful alignment/lift
patterns and successful destination estimates remain unknown. Historical
multi-joint vectors must not be scaled, split, or promoted to calibrated skills
without separate evidence.

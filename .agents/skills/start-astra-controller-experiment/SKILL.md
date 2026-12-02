---
name: start-astra-controller-experiment
description: Prepare or resume the SO-101 Bench study where Astra writes a small controller's weights. Check the new runner and Isaac handoff before authorized trials.
---

# Start the Astra controller experiment

The user describes the desired behavior. Astra creates and edits the numerical weights of a small controller. During a trial, the runner executes that exact controller, Isaac moves the arm, and Astra reviews the recorded results to decide what to change.

Use this skill for the small-controller study. The copied [Qwen runner](../../../src/astra_loop/info.md) and its launch instructions serve the earlier Qwen-editing study. The [controller runner guide](../../../src/astra_loop/info.md#astra-written-controller-mode) documents the implemented controller service and its request arguments. The retained production inputs passed an offline CPU check. Headless Isaac and the real encoder have passed a combined GPU startup check. Verify the specific session before each handoff. Read the current project evidence before claiming readiness. Match each setup, load, or trial to the user's current authorization. If the runner or a dependent decision is missing, report the specific gap and continue any work already authorized.

## Astra starts Isaac and the controller runner

1. Use the native [Astra controller creator](../../../.codex/agents/astra_controller_creator.toml) for startup as well as the study. The Orchestrator spawns Astra with a specific task and supplies the authorized scope, behavior description, verified config, intended runtime and output paths, earlier records if relevant, and the five saved scenes. Confirm which role instructions the session received. Astra owns the startup and recovery steps below and brings unresolved runtime or experiment decisions back to Root.
2. Check for an existing compatible Isaac session. Use the current study config and distinct session and runner directories under the new study. Astra runs the [startup command](../../../src/astra_loop/info.md#astra-startup), which starts headless Isaac, checks its worker identity and ready record, then starts the controller runner and checks that it is attached to that same worker. Reuse an existing verified session only when chosen in the handoff. Return both ready records and startup logs. Startup leaves the runner idle until a trial request is authorized.
3. From the ready runner verify that it can supply the agreed inputs, construct a requested architecture, read and write exact weights, and select a saved version. Check available requests for autonomous trial execution, both camera recordings and separate Astra stop and skip controls.
4. Follow the agreed order. Make the runner ready before selecting the remaining architecture settings. The user chose two layers, hidden width 128, and the head sequence 2, 4, then 8. Use the matched design of 64, 32 and 16 numbers per head, respectively. Each block uses one feed-forward hidden layer, from 128 to 256 and back to 128. Astra writes the actual starting weight values and edits them directly between trials. The runner holds each loaded version fixed for the whole trial. Use the approved arrival tolerance of 0.01 radians for all six joints. Astra authors the exact starting weights from the assigned task. Keep any task history or other experiment settings explicit. Use the [five saved scenes](../../../docs/astra-trials/run-2/config/scenes/info.md). Earlier study limits remain historical references.

## Verify the agreed input and movement flow

- Reuse Qwen 800M's tokenizer, text embedding table (`model.language_model.embed_tokens.weight`), and vision encoder with its image preprocessing and output merger. These components supply separate text and visual tokens with 1,024 numbers per token. Send those tokens and the measured joint angles to the small controller. The small controller combines the text and image inputs and makes the robot decision. Give the [SO-101 manuals](../../../docs/manual/info.md) to Astra as weight-design reference material. The controller receives the task instruction, visual tokens, and joint measurements.
- The controller begins with Astra-written weights that convert the incoming token vectors to the hidden width Astra chooses for each candidate. Count these weights in the controller. Report controller parameter count and total system parameter count, including the retained text table and vision encoder, separately.
- The controller outputs the following eight entries in order:

  ```text
  [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex,
   wrist_roll, gripper, stop_turn, stop_movement]
  ```

  The first six are **absolute joint angles in radians**. The runner checks the values against Isaac's measured native joint limits and sends the targets directly. Isaac moves at **half of each joint's configured maximum speed**. When the arm reaches its targets under the approved completion rule, the runner captures fresh camera images and measured angles, then supplies the new visual tokens and angles with the task instruction for the next turn. A gripper that settles short of its target while holding an object still has an unreached target. Wait for arrival before another controller turn during a pending movement.
- The controller emits the stop controls as separate entries in the same vector. `stop_turn` skips the move and requests a fresh observation. `stop_movement` ends the trial and requests its official score.
- Use saved scenes **11, 12, 57, 59 and 102**. Each is a four-object bin task. Keep the scene, inputs, robot interface, speed, and scoring matched when comparing models. Use the official bin result for task success and partial movement or grasp measurements to explain it. The controller chooses approach, grasp, lift, carry, and release.

## Write, run and improve the controller

Start from the task the Orchestrator assigned. Write the complete initial controller and save the actual numerical weights. Select the saved candidate and use it to run the first trials.

For the default initial trial, Astra supplies the task instruction at startup, selects and starts the exact saved controller, and lets it run unattended through the trial's end. Afterward Astra reviews the final state, the full scene/overhead and wrist camera recordings, the controller's recorded inputs and outputs, and official scoring. On the recording-capable worker, capture starts automatically from the first controllable frame of the loaded scene. The trial's end seals the capture and the runner links the recordings in the result. Confirm which recordings the runner actually provides and report missing evidence. Use the full trial's official outcome to decide which weights to edit. Save the edit as a new version and compare it with the prior version on matched scenes. Aim to improve official bin success and objects placed. Use partial motion measurements and recordings to diagnose the result.

Astra can issue separate stop or skip requests through the runner if an intervention is needed. These requests are independent of the two controls emitted by the controller. Record who triggered each intervention, the request, and the runner's actual outcome so the review can distinguish autonomous movement from intervention. Use the runner's verified behavior for a move already in flight.

## Resume a verified study

Use the study's existing records. Confirm the restored architecture, exact weights and version, observation and encoder settings, simulator state, and the last confirmed result. Preserve immutable evidence and treat an unconfirmed movement as unknown. Establish the simulator state before another movement and avoid replaying the uncertain command.

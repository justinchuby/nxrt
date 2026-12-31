# Inside Inference

An interactive companion to the NXRT white paper and architecture documents.
Read four parts in order, or open **Chapters** to search for an implementation
question or choose a shorter presentation. **Field notes** gathers every step,
a worked example, a check and links to the owning documents or code.

## Run locally

Use Node 22.12+ and npm from this directory.

```sh
npm ci
npm run dev
```

`npm run build` produces a static site in `dist/` and a standalone
`dist/Inside-Inference.html` for offline presentations. Open that file
directly in Chrome. Fonts, code and notices travel with it. Following a
source link requires access to GitHub. WebGL 2 enables spatial exhibits.
The written examples remain available through **Read contract**.

Use left and right for pages, Space or Page Down for individual explanations,
Page Up to reverse a step, and up and down for chapters. P toggles automatic
advance, F requests fullscreen, N opens field notes and Esc opens the index.
Drag an exhibit to rotate. Zoom and reset are beside the exhibit.
URLs preserve the page, reading step and playlist. Camera and local
experiment choices are transient.

## Trace a decision

Select **Trace a decision** to walk through twelve architectural choices.
Use the arrows to move, and click the green experiment button or press P
to change one assumption. A link such as `#/world/trace/4-1` restores
the extra observable output in the denoiser exercise.

The tour follows two separate paths that meet at a call. The package
describes the work. The runtime supplies an implementation and the resources
to use it. Look for the boundary where a decision becomes possible.

| Question | Read the owning code | Try changing |
| --- | --- | --- |
| Can we bind this declaration? | [Program resolution](../../crates/nxrt-metadata/src/program/resolve/mod.rs) and [typed instructions](../../crates/nxrt-metadata/src/program/resolve/lower.rs) | Remove an output from the supplied signature. Then compare the two calls to the same graph. |
| Who drives a repeated call? | [Workflow interpreter](../../crates/nxrt-engine/src/pipeline/workflow/mod.rs) and [native component backend](../../crates/nxrt-engine/src/pipeline/native_component.rs) | Require a host read on an otherwise device-resident edge. |
| Who may optimize a region? | [Shared recognition](../architecture/EP_GRAPH_PREPARATION.md), [provider contract](../../crates/nxrt-ep-api/src/lib.rs) and [session placement](../../crates/nxrt-session/src/placement.rs) | Expose an intermediate to change legality. Increase transfer cost to change profitability. |
| Which assumptions survive a new request? | [Bound programs](../../crates/nxrt-session/src/bound_program.rs), [selected execution](../../crates/nxrt-executor/src/selected/mod.rs) and [resource ownership](../whitepaper/08-scheduling.md) | Let captions compete with an image between solver steps. |
| Who can observe a candidate? | [State operators](../architecture/STATE_OPERATORS.md) and [publication](../../crates/nxrt-session/src/state/publication.rs) | Follow the conversation through two successors and relocate a logical block. |

These are architectural connections across separately maintained paths.
The [v3 engine](../../crates/nxrt-engine/src/pipeline/workflow/program/mod.rs) resolves against prepared sessions and budgets instructions, events and aggregate bytes. Its tensor program path, the native workflow backend and the teaching simulation have
different scopes. The walkthrough does not claim that the Rust runtime
executes every v3 fixture end to end. The placement illustration compares
two whole-turn alternatives with assumed costs. The session planner sees
a graph and its constraints. It cannot infer a caller’s future reuse alone.

## A path through the design

- Open `#/bindings/0` and switch between the local function slot, caller
  mapping and graph ports. Follow the same history to `#/pages/0`.
  Select a block, relocate the physical pages and check its new address.
- In `#/diffusion/0` inspect a sample through the four solver steps.
  The scalar browser calculation follows the repository's tiny SD 1.5 test
  fixture. It does not load production weights. Follow the same workload
  through the simulated capability matrix and placement costs.
- Compare `#/parallel/0` with `#/offload/0`. Choosing a replica preserves
  routing. Moving a weight bank changes the cost of servicing a row group.

## Maintain and verify

The [design brief](https://github.com/justinchuby/nxrt/issues/7017) gives the
editorial structure. The text is in `narrative.js`, `model.js`, `execution.js`
and `deployment.js`. `atlas.js` orders pages and reading paths. Preserve
stable page IDs. Keep contracts, implementation evidence, simulations and
research clearly distinguished. The source links point to main and may
advance independently of this edition. The 3D exhibits are educational
models. They do not capture runtime traces or measure hardware performance.

Run `npm test` with Google Chrome installed. The test builds the offline
file, checks numerical output against the repository fixture, exercises
navigation and reads every explanation at mobile and presentation widths.
Screenshots go to the ignored `shots/` directory.

## Explore one persistent scene

Select **Explore freely** on the landing screen. The model selector
switches among three V3 examples. Left retraces the inspection path,
right goes deeper and P plays the event timeline. Scrub to step back in
time. Rotate by dragging. Use the right rail to revisit a level.

1. Select Workflow, then Denoiser. Inspect the highlighted invocation,
   follow Open session and select a graph node.
2. Select Place, disable GPU, then inspect the selected provider and
   dispatch. The operator and the workflow cursor stay selected.
3. Inspect memory, change the block layout and zoom out to the four-rank
   deployment. The rank links illustrate a possible topology.
4. Select White paper to follow the chapters through the same scene.
   Read page opens the text edition with citations and supplemental labs.
   Explore 3D returns to that chapter in the guided scene.

World URLs such as `#/world/workflow/sd` preserve the level and model.
Guided URLs such as `#/tour/diffusion/2/0` preserve the page, explanation
and reading path. A shared URL does not include the orbit, event cursor or
experiment settings.

### Data and limits

The three YAML files in `examples/` are snapshots of
`examples/inference_metadata/v3/{28-sd15-guided,30-ace-music-streaming}.yaml`
and `specs/inference/examples/generate.yaml`. The last example illustrates
the generation loop within a coding agent. `denoiser.txt` comes from
`tests/fixtures/comfyui_workflows/txt2img_sd15/denoiser/model.onnx.textproto`.
Refresh these snapshots together with the parser tests after schema changes.

`program.js` walks the supported instructions and records source lines,
named dependencies and loop iterations. The playback groups policy calls
and counts tracked values using future reads. It assumes active generation
through the chosen bound and a ready music window every four tokens.
`world.js` keeps one scene graph, animates the camera and updates
visibility and physical bindings. `camera.js` maps the reading path to
that scene. The text edition retains separate focused examples.

Only the small diffusion calculation uses fixture arithmetic. Other model
results, capability choices, placement costs, grouping and replica layouts
are explanatory simulations. The search landscape is an illustrative score
surface. No trace collection or production model execution is required.

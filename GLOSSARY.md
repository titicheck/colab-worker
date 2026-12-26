# colab-worker

A portable cloud and local multi-agent worker runtime built around a single model-agnostic execution core, extensible orchestration mechanisms, and decoupled GPU inference lifecycle.

## Language

**Runtime Server**:
A persistent, independently managed OpenAI-compatible inference service hosted on cloud or local GPU hardware. Its lifecycle is explicit and decoupled from individual tasks or subagent runs.
_Avoid_: worker instance, notebook tab, subagent runtime

**Profile**:
A declarative directory binding one model family's hardware-specific serving parameters, revision pins, and compile cache references across GPU classes.
_Avoid_: model config, env preset

**Preset**:
A discrete, named inference tier within a Profile that pairs a native reasoning effort level with its calibrated hard thinking budget and output token limit.
_Avoid_: tier config, budget setting

**Execution Plane**:
Where tool execution takes place relative to inference: `local` runs tools against the caller's workspace over a remote inference URL, while `remote` runs a detached snapshot directly against `127.0.0.1` on the Runtime Server host.
_Avoid_: run mode, runner backend

**Mechanism**:
A reusable multi-agent orchestration pattern layered strictly on top of the unified execution core, such as `dispatch` for independent fan-out or `workflow` for code-constrained pipelines.
_Avoid_: adapter, plugin, wrapper

**Permission Mode**:
The explicit tool authorization level granted to a run: `read_only`, `verify`, or `coding`.
_Avoid_: sandbox level, tool policy

**Tool Loading Mode**:
How a registered tool's schema is exposed to the model: `eager` tools are mounted at session start, while `lazy` tools are discovered and enabled on demand during a run.
_Avoid_: eager/lazy flag, tool mount

**Compile Cache Key**:
A deterministic multi-dimensional fingerprint identifying a reusable GPU kernel compilation archive stored in GitHub Releases Assets.
_Avoid_: cache tag, build hash

**Trajectory**:
The append-only structured record of turns, tool calls, normalized arguments, context edits, and token telemetry emitted by a single worker execution.
_Avoid_: chat log, debug dump

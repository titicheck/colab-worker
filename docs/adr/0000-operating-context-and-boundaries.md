---
status: accepted
---

# Operating context, boundaries, and explicit non-goals

## 1. Operating Context
- **Users & tenancy**: Single-operator developer runtime; single-tenant per deployment.
- **Platforms, runtime & deployment**: Python 3.11+ runtime on local Windows and POSIX hosts and single-tenant Linux GPU containers; runs online against remote endpoints and offline against local backends.
- **Scale & resource envelope**: Single-operator workloads bounded by the configured inference backend's memory and throughput capacity and metered compute or API budgets.

## 2. Trust, Isolation & Data Boundaries
- **Trusted domain**: Everything inside the operator's control boundary: the local operator, host environment, operator-supplied local inputs and credentials, single-tenant persisted job state, and authenticated requests to an exposed endpoint, where public-network transport encryption is delegated to an external TLS-terminating tunnel.
- **Trusted-intent, fallible dependencies**: External services and non-deterministic models invoked by operator configuration, handled as non-adversarial dependencies subject to ordinary runtime faults and accidental errors.
- **Untrusted inputs**: Strictly any surface outside the operator's control exposed to arbitrary external callers—solely pre-authentication public-network ingress when an endpoint is publicly exposed, failing closed on authentication and pre-authentication resource consumption.
- **Execution & side-effect boundary**: Direct host or single-tenant container execution; side effects consist of local filesystem and process operations plus loopback listening and network calls to operator-configured endpoints.
- **Secret, privacy & data hygiene**: The runtime must never persist operator credentials to disk or leak them into version control, logs, diagnostics, or external artifacts.

## 3. State & Concurrency Model
- **Authoritative state & lifecycle**: In-process runtime state is ephemeral and scoped to one process and one active event loop; durable cross-process state lives exclusively in single-tenant persisted job directories.
- **Concurrency boundary**: Intra-loop `asyncio` concurrency, thread-pool offloading for blocking operations within that loop, and cross-process coordination via persisted job directories are supported; concurrent multi-OS-thread sharing or live cross-loop handoff of a single stateful async instance is unsupported.

## 4. Failure & Accuracy Contract
- **Fault model**: Naturally occurring runtime faults of networks, processes, external services, local I/O, and non-deterministic model outputs are in scope; adversarial, Byzantine, and synthetic OS or kernel-level fault models are out of scope.
- **Failure direction & accuracy**: Any path where silent continuation would breach authentication, leak credentials, corrupt durable state, or violate an explicit caller or runtime constraint fails closed; transient or optional dependency failures degrade fail-safely with readable diagnostics, and non-deterministic outputs plus approximate or briefly stale estimates and telemetry are accepted.

## 5. External Contracts & Compatibility
- **Stable external surface**: Pre-1.0 with no cross-version backward-compatibility guarantee prior to 1.0. External contracts cover solely documented user-facing top-level entry interfaces and conformance to standard external wire protocols.
- **Internal freedom**: Everything internal to the implementation carries zero compatibility guarantee.

## 6. Explicit Non-Goals
- Multi-tenant public service, shared gateway, or OS-level isolation sandbox.
- Concurrent multi-thread or cross-event-loop shared async library.
- Heavy all-in-one agent platform or managed cloud service.

## Considered Options
- **Adversarial zero-trust and OS-sandbox hardening**: Rejected as misaligned with a single-operator control boundary and adding unwarranted locking, sandboxing, and exploit-defense complexity.
- **Zero-boundary assumptions**: Rejected because exposed public pre-authentication ingress, credential hygiene, durable state integrity, and explicit runtime constraints still require strict fail-closed enforcement.

## Consequences
- Fail-closed complexity concentrates solely on uncontrolled public ingress, credential hygiene, durable state integrity, and explicit constraint enforcement; non-adversarial paths prioritize simplicity and readable fail-safe errors.
- In-process async state remains single-loop without cross-loop handoff machinery, and pre-1.0 internals stay free to evolve without compatibility debt.

---
status: accepted
---

# Operating context, boundaries, and explicit non-goals

## 1. Operating Context
- **Users & tenancy**: Single-operator developer runtime; single-tenant per deployment.
- **Usage mode & environment**: Consumed directly by the operator or automated developer tools on Windows and POSIX hosts and single-tenant Linux GPU environments, operating online against remote inference endpoints or offline against local backends.
- **Scale & resource envelope**: Single-operator workloads bounded by the configured inference backend's memory and throughput capacity and metered compute or API budgets.

## 2. Trust, Isolation & Data Boundaries
- **Trusted domain**: Everything within the operator's control boundary—the operator, controlled execution environments, operator-supplied inputs and credentials, single-tenant durable job state, and authenticated requests to an exposed endpoint, with public-network transport security delegated externally.
- **Fallible benign dependencies**: External services and non-deterministic models invoked by operator configuration, handled as non-adversarial dependencies subject to ordinary runtime faults and accidental errors.
- **Untrusted surfaces**: Strictly any publicly exposed network ingress prior to authentication, where callers are outside the operator's control and requests require strict validation and bounded pre-authentication resource consumption.
- **Execution & side-effect boundary**: Direct execution in operator-controlled environments without OS-level sandboxing; permitted side effects are filesystem and process operations, explicitly started network listening, and outbound network calls to operator-configured endpoints.
- **Secret, privacy & data hygiene**: Credentials must not be retained in durable state or leaked into version control, logs, diagnostics, or external artifacts.

## 3. State & Concurrency Model
- **Authoritative state & lifecycle**: In-process runtime state is ephemeral and scoped to one process; authoritative cross-process state lives exclusively in single-tenant durable job state.
- **Concurrency boundary**: Single-event-loop cooperative concurrency per process and cross-process coordination through single-tenant durable job state are supported; concurrent multi-thread use or live cross-event-loop handoff of in-process runtime state is unsupported.

## 4. Failure & Accuracy Contract
- **Fault model**: Naturally occurring runtime faults of networks, processes, external services, filesystem I/O, and non-deterministic model outputs are in scope; adversarial threats beyond untrusted surfaces, Byzantine faults, and synthetic OS or kernel-level fault models are out of scope.
- **Failure direction & accuracy**: Any path where silent continuation would breach authentication, leak credentials, corrupt durable state, or violate an explicit caller-declared execution or permission constraint fails closed; transient or optional dependency failures degrade fail-safely with readable diagnostics, and non-deterministic outputs plus approximate or briefly stale estimates and telemetry are accepted.

## 5. External Contracts & Compatibility
- **External commitments**: Prior to 1.0, there is no cross-version backward-compatibility commitment; external commitments cover solely documented user-facing top-level entry interfaces and conformance to standard external wire protocols, while all internal artifacts carry none.

## 6. Explicit Non-Goals
- Multi-tenant public service, shared gateway, or OS-level isolation sandbox.
- Concurrent multi-thread or cross-event-loop in-process runtime.
- Heavy all-in-one agent platform or managed cloud service.

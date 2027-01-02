---
status: accepted
---

# Operating context, boundaries, and explicit non-goals

## 1. Operating Context
- **Users & tenancy**: Single-operator developer runtime; single-tenant per deployment.
- **Usage mode & environment**: Consumed directly by the operator or automated developer tools across Windows and POSIX environments, operating online or offline with local or remote execution and operator-configured services.
- **Scale & resource envelope**: Single-operator workloads bounded by host capacity, configured service capacity, and metered compute or API budgets.

## 2. Trust, Isolation & Data Boundaries
- **Trusted domain**: Everything within the operator's control boundary—the operator, controlled execution environments, operator-supplied inputs and credentials, single-tenant durable state, and operator-initiated traffic over loopback or operator-controlled private networks, with public-network exposure, inbound transport security, and public-ingress authentication delegated externally.
- **Fallible benign dependencies**: External services and non-deterministic models invoked by operator configuration, handled as non-adversarial dependencies subject to ordinary runtime faults and accidental errors.
- **Untrusted surfaces**: Strictly untrusted browser contexts sending cross-origin or DNS-rebinding requests to local or private network listeners, where callers are outside the operator's control and require strict request validation.
- **Execution & side-effect boundary**: Direct execution in operator-controlled environments without OS-level sandboxing; permitted side effects are filesystem and process operations, explicitly started network listening, and outbound network calls to operator-configured endpoints.
- **Secret, privacy & data hygiene**: Credentials must not be retained in durable state or leaked into version control, process arguments, logs, diagnostics, or external artifacts; version-controlled content must exclude machine-specific paths and operator-identifying data.

## 3. State & Concurrency Model
- **Authoritative state & lifecycle**: In-process runtime state is ephemeral and scoped to one process; authoritative cross-process state lives exclusively in single-tenant durable state.
- **Concurrency boundary**: Single-threaded cooperative concurrency per process and cross-process coordination through single-tenant durable state are supported; concurrent multi-thread use of in-process runtime state is unsupported.

## 4. Failure & Accuracy Contract
- **Fault model**: Naturally occurring runtime faults of networks, processes, external services, filesystem I/O, and non-deterministic model outputs are in scope; adversarial threats beyond untrusted surfaces, Byzantine faults, and synthetic OS or kernel-level fault models are out of scope.
- **Failure direction & accuracy**: Any path where silent continuation would breach configured authentication or network-exposure boundaries, leak credentials, corrupt durable state, or violate an explicit caller-declared execution or permission constraint fails closed; transient or optional dependency failures degrade fail-safely with readable diagnostics, and non-deterministic outputs plus approximate or briefly stale estimates and telemetry are accepted.

## 5. External Contracts & Compatibility
- **External commitments**: Prior to 1.0, there is no cross-version backward-compatibility commitment; external commitments cover solely documented user-facing top-level entry interfaces and conformance to standard external wire protocols, while all internal artifacts carry none.

## 6. Explicit Non-Goals
- Multi-tenant or directly public-internet-facing service, shared gateway, or OS-level isolation sandbox.
- Cloud-vendor compute provisioning, account scheduling, keepalive, or billing lifecycle management.
- Concurrent multi-thread in-process runtime.
- Heavy all-in-one agent platform or managed cloud service.

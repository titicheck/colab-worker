---
status: accepted
---

# Operating context, boundaries, and explicit non-goals

## 1. Operating Context
- **Users & tenancy**: Single-operator developer tool (CLI, Python library, and planned local MCP server); single-tenant per deployment.
- **Platforms, runtime & deployment**: Python `>=3.11`; local host (Windows / POSIX) and single-tenant Linux GPU containers; online against remote inference or cache endpoints, offline against local endpoints.
- **Scale & resource envelope**: Typically 1 to a few dozen concurrent workers driven by one operator against a single GPU server or commercial API, bounded by single-GPU memory and metered compute or API budget.

## 2. Trust, Isolation & Data Boundaries
- **Trusted domain**: The local operator, host OS, operator-supplied local inputs (workspaces, configs, credentials), single-tenant persisted job directories, and authenticated traffic behind an external TLS-terminating tunnel (TLS delegated to the tunnel).
- **Trusted-intent, fallible dependencies**: External and loopback inference servers, commercial APIs, external MCP servers, remote model/cache endpoints, and LLM model outputs/tool calls (non-deterministic and error-prone — handled for realistic faults and accidental slips, not hostile exploits).
- **Untrusted inputs (fail-closed)**: Pre-authentication public-network traffic reaching an exposed tunnel proxy (when publicly exposed: fail closed on authentication bypass and pre-auth body/resource exhaustion).
- **Execution & side-effect boundary**: Host or single-tenant container execution (not an OS-level sandbox); side effects are local filesystem/process operations and network egress to operator-configured endpoints.
- **Secret, privacy & data hygiene**: Operator credentials (API keys, Bearer tokens, repository tokens) must never be persisted or leaked into Git, persisted artifacts, logs, error diagnostics, or cache archives.

## 3. State & Concurrency Model
- **Authoritative state & lifecycle**: Ephemeral in-process state scoped to one process and one active event loop; durable cross-process state lives exclusively in single-tenant persisted job directories.
- **Concurrency boundary**: Supported: intra-loop `asyncio` concurrency, thread-pool offloading for blocking I/O or subprocesses within that loop, and cross-process coordination via persisted job directories. Unsupported: concurrent multi-OS-thread sharing or live cross-loop handoff of a single stateful async instance.

## 4. Failure & Accuracy Contract
- **Fault model**: In-scope: realistic operational faults (network drops, timeouts, HTTP 429/5xx, process interrupts, cloud GPU preemption, interrupted local writes, malformed external or model payloads). Out-of-scope: synthetic OS/kernel fault injection, Byzantine local-disk tampering, and post-authentication DoS floods.
- **Failure direction & accuracy**: Fail-closed on untrusted pre-auth ingress, credential hygiene, persisted job-state integrity, and explicit contract or guardrail violations. Fail-safe / best-effort with readable errors on fallible external dependencies; non-deterministic LLM outputs and approximate or briefly stale estimates and telemetry are accepted.

## 5. External Contracts & Compatibility
- **Stable external surface**: Pre-1.0 (`0.1.0`): no cross-version backward-compatibility guarantee prior to `1.0`. The intended external surface is limited to top-level user-facing behavior (CLI commands and documented JSON output, top-level Python entry points, declarative model/hardware configs, serving/cache helper entry points, and OpenAI-compatible / MCP wire conformance).
- **Internal freedom**: Internal module layout, non-top-level package exports, internal data and persisted field schemas, and private helpers carry zero compatibility guarantee.

## 6. Explicit Non-Goals
- Not a multi-tenant public service, shared gateway, or OS-level untrusted-code sandbox.
- Not a thread-safe or cross-event-loop shared async library.
- Not an adversarial security boundary against the operator, local inputs/disk, trusted-intent services, authenticated traffic, or red-team prompt-injection jailbreaks.
- Not a heavy all-in-one agent platform or managed cloud orchestration service.

## Considered Options
- **Multi-tenant / zero-trust / OS-sandbox hardening**: Rejected — misaligned with a single-operator developer tool and introduces unwarranted locking, sandboxing, and adversarial-defense complexity.
- **Zero-boundary assumptions (omitting pre-auth tunnel bounds or credential hygiene)**: Rejected — public tunnel URLs face automated internet scanners, and leaked credentials cause irreversible account exposure.

## Consequences
- Strict fail-closed complexity concentrates on public pre-auth ingress, credential hygiene, persisted job-state integrity, and explicit contract/guardrail enforcement; other paths favor simplicity and readable fail-safe errors.
- In-process async state remains single-loop without cross-loop handoff machinery, and pre-1.0 internals stay free to simplify without legacy compatibility drag.

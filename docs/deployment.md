# Deployment Guide (Provider-Neutral Tailscale Mesh)

Single-source deployment guide for running `colab-worker` across a local control host (Windows / Linux / macOS) and any Linux GPU node (ephemeral containers like Colab, hourly cloud VMs, or persistent LAN servers).

> **Boundary reminder (`ADR-0000`, `ADR-0003`)**: GPU allocation, keepalive, billing teardown, and public-internet authentication stay strictly outside `colab-worker`. Cloud nodes install the same `colab-worker` package; entry-point control stays on your local host via dormant lazy-imported MCP, fixed `PathJail` worker tools, one-way Tailscale grants, and zero persisted credentials on cloud nodes.

---

## 1. One-Time Tailscale Admin Console Setup

Configure once per Tailscale account (survives new machines and ephemeral GPU churn).

### 1.1 Access Controls (`Access controls -> JSON editor`)

Use **double-tagging** so access control and model-pool routing stay cleanly separated: `tag:cw-worker` serves as the base worker role (OAuth issuance + `ssh.dst` isolation), while each **model / quantization pool tag** (`tag:qwen4-...`) drives `--tailscale-tag` backend routing:

```json
{
  "tagOwners": {
    "tag:cw-worker":         ["autogroup:admin", "tag:cw-worker"],
    "tag:qwen4-35b-a3b-fp8": ["autogroup:admin", "tag:cw-worker"],
    "tag:qwen4-35b-a3b-awq": ["autogroup:admin", "tag:cw-worker"]
  },
  "grants": [
    // Personal devices (and optional home LAN subnet if your subnet router forwards LAN -> Tailscale
    // without outbound SNAT) can reach everything. Tagged GPU nodes are excluded from src, so they
    // cannot initiate outbound connections to your devices or to each other.
    {
      "src": ["autogroup:member"],
      "dst": ["*"],
      "ip":  ["*"]
    }
  ],
  "ssh": [
    {
      "action": "check",
      "src":    ["autogroup:member"],
      "dst":    ["autogroup:self"],
      "users":  ["autogroup:nonroot", "root"]
    },
    // MUST be "accept" (NOT "check"): SshRemoteTransport uses -o BatchMode=yes for non-interactive plane="remote".
    // Scoped strictly to "tag:cw-worker" so unrelated tagged servers (e.g. NAS/VPS) stay isolated from GPU SSH rules.
    {
      "action": "accept",
      "src":    ["autogroup:member"],
      "dst":    ["tag:cw-worker"],
      "users":  ["root", "autogroup:nonroot"]
    }
  ]
}
```

- **Why self-owning `tag:cw-worker` + double-tagging**: When registering a node with multiple tags via an OAuth client secret, Tailscale requires every requested tag in `--advertise-tags` to be directly owned by the tag bound on that OAuth credential. Making `tag:cw-worker` self-owning (`["autogroup:admin", "tag:cw-worker"]`) and listing `"tag:cw-worker"` in each pool's `tagOwners` lets one OAuth secret bound **only** to `tag:cw-worker` issue `TS_TAGS="tag:cw-worker,tag:<pool>"`: `tag:cw-worker` scopes `ssh.dst` cleanly away from unrelated tagged machines, while `tag:<pool>` drives `--tailscale-tag` routing. Adding a new model pool requires only one line in `tagOwners` (never rotating `TS_AUTHKEY` or editing `ssh`).
- **Subnet router note**: If you run a LAN subnet router (e.g. OpenWrt) that forwards `192.168.1.0/24 -> tailscale0` without outbound SNAT, include `"192.168.1.0/24"` in `grants[0].src`.
- **Non-root Linux VMs**: Pass `--tailscale-user <user>` (or `COLAB_WORKER_TAILSCALE_USER`) on the local client when the remote VM runs under a non-root account.

### 1.2 Node Registration Credentials (`TS_AUTHKEY`)

`server/tailscale_up.sh` supports both credential formats seamlessly:

| Format | Where to Generate | Expiry | Notes |
| --- | --- | --- | --- |
| **Permanent OAuth Client Secret** (`tskey-client-...`, **recommended**) | `Settings -> Trust credentials -> OAuth -> Scopes: Custom -> Keys -> Auth Keys: Write` + select **only `tag:cw-worker`** | **Never expires** (until revoked) | One secret issues `tag:cw-worker` plus any pool tag owned by `tag:cw-worker`. Pass `TS_TAGS="tag:cw-worker,tag:<pool>"` when running `server/tailscale_up.sh`; the script automatically appends `?ephemeral=true&preauthorized=true`. |
| **Reusable Ephemeral Auth Key** (`tskey-auth-...`) | `Settings -> Keys -> Generate auth key` (check **Reusable**, **Ephemeral**, **Pre-authorized**, **Tags**: `tag:cw-worker` + `tag:<pool>`) | Max **90 days** | Tags are baked into the key; `TS_TAGS` is optional. |

- **Ephemeral node lifecycle**: If a cloud container is killed abruptly without running `tailscale logout`, the node goes offline immediately (`Online=False`) and Tailscale automatically garbage-collects it after ~30–60 minutes. `discover_tailscale_peers()` filters strictly on `Online == True`, so offline entries never affect routing. Run `tailscale logout` before manual teardown to remove the entry immediately.

---

## 2. Local Control Host Setup (4 Steps)

1. **Prerequisites**: Python `>= 3.11` (and `uv`), `git` (Git for Windows on Windows), `rg` (ripgrep), OpenSSH `ssh`, and Tailscale desktop/CLI logged into your Tailnet.
2. **Clone & install**:
   ```bash
   git clone <colab-worker-repo-url>
   cd colab-worker
   uv venv && uv pip install -e .
   ```
3. **Store `TS_AUTHKEY` locally (relay source only — never commit to Git)**:
   - PowerShell (Windows):
     ```powershell
     [Environment]::SetEnvironmentVariable("TS_AUTHKEY", "<tskey-client-... or tskey-auth-...>", "User")
     ```
   - Bash / Zsh (POSIX): store in your password manager or local `~/.profile` (`chmod 600`).
4. **Wire MCP (optional)**:
   - **IDE / CLI (`stdio`, default)**:
     ```bash
     cw mcp --tailscale-tag tag:qwen4-35b-a3b-fp8
     ```
   - **Local gateway / private-mesh cross-device (`streamable-http`)**:
     ```bash
     cw mcp --transport streamable-http --host 127.0.0.1 --port 8765 --tailscale-tag tag:qwen4-35b-a3b-fp8
     ```
   - **External security boundary (`ADR-0000 §2`)**: `cw mcp` itself has **no built-in authentication** and refuses non-private/non-mesh bind hosts. Never expose it directly to the public internet; mounting to external public model vendors requires an external HTTPS tunnel + Bearer/OAuth auth layer + Host-header bridge.

---

## 3. Persistent Linux VM / LAN Server (One-Time 2-Line Setup)

Persistent machines use `systemd` and survive reboots automatically — do **not** run `server/tailscale_up.sh` on them:

```bash
curl -fsSL https://tailscale.com/install.sh | sh
sudo tailscale up --ssh --advertise-tags=tag:cw-worker,tag:qwen4-35b-a3b-fp8
```

Bind `ops/proxy.py` (or raw vLLM `:8000`) directly to the Tailscale interface IP:

```bash
TS_IP="$(tailscale ip -4 | head -n 1)"
setsid python3 -m colab_worker.ops.proxy --host "$TS_IP" --port 8081 --no-auth >/tmp/cw_proxy.log 2>&1 </dev/null &
```

---

## 4. Ephemeral Cloud GPU Node Cold-Start (Colab / Hourly Cloud Containers)

Ordered for fast-fail and zero premature routing:

1. **Acquire GPU externally & clone repo**: Confirm GPU VRAM/SM matches the intended service tag (`<1s` check):
   ```bash
   nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
   git clone <colab-worker-repo-url> /content/colab-worker
   cd /content/colab-worker
   ```
2. **Install `colab-worker` and verify remote tools**:
   ```bash
   uv pip install --system -e .   # or: pip install -e .
   which python3 git rg
   ```
   - On PEP 668 / virtualenv hosts where `colab-worker` lives in a venv instead of system `python3`, pass `--remote-python /path/to/venv/bin/python` (or `COLAB_WORKER_REMOTE_PYTHON`) on the local control host.
3. **Join Tailscale via `server/tailscale_up.sh`**: Relay `TS_AUTHKEY` ephemerally from your local host (never write it to Git or persistent config). Safe to run before vLLM starts because `probe_ready_endpoints()` gates routing strictly on `/v1/models` returning a loaded model.
   ```bash
   # OAuth tskey-client-... requires TS_TAGS (base role + model pool); 90-day tskey-auth-... carries tags in the key itself.
   TS_AUTHKEY="<relayed-from-local-env>" TS_TAGS="tag:cw-worker,tag:qwen4-35b-a3b-fp8" bash server/tailscale_up.sh
   source /tmp/cw_tailscale.env
   ```
   - Emits `CW_TS_MODE` (`kernel` or `userspace`), `CW_TS_IP`, `CW_BIND_HOST` (`$CW_TS_IP` for kernel TUN; `127.0.0.1` for userspace containers), and `CW_TS_TAGS`.
4. **Start vLLM on loopback `:8000`**:
   ```bash
   bash server/serve_vllm.sh
   ```
   *(Or, if skipping `ops/proxy.py` and exposing raw vLLM `:8000` directly, launch with `HOST="$CW_BIND_HOST" bash server/serve_vllm.sh` and pass `--tailscale-port 8000` on the local client.)*
5. **Start `InferenceProxy` on default port `:8081`** (Colab permanently reserves `:8080`, so `:8081` is the project default across `ops/proxy.py`, `ops/tailscale.py`, CLI, and MCP; upstream defaults to loopback `:8000`):
   ```bash
   setsid python3 -m colab_worker.ops.proxy \
     --host "$CW_BIND_HOST" \
     --port 8081 \
     --no-auth >/tmp/cw_proxy.log 2>&1 </dev/null &
   curl -fsS --retry 15 --retry-connrefused --retry-delay 1 --max-time 3 "http://${CW_BIND_HOST}:8081/v1/models"
   ```
   - **Important**: `--tailscale-tag` probes `:8081` (`/v1/models` + `/metrics`) for **both** `plane="local"` and `plane="remote"` (use `--tailscale-port 8000` only if you intentionally skip `ops/proxy.py`).
6. **Local 3-step smoke test & clean teardown**:
   ```bash
   # 1. Local plane with gzip request compression over :8081
   cw run --preset qwen4-low --tailscale-tag tag:qwen4-35b-a3b-fp8 --compress-requests \
     --target-root . --prompt "List top-level files"

   # 2. Remote detached plane over Tailscale SSH (non-blocking submit -> status -> result)
   cw run --plane remote --no-wait --preset qwen4-low --tailscale-tag tag:qwen4-35b-a3b-fp8 \
     --target-root . --prompt "Inspect git status"
   cw jobs status <job_id>
   cw jobs result <job_id>
   ```
   Before manually releasing the GPU node, run `tailscale logout` on the cloud node to remove the ephemeral peer from `Machines` immediately.

# Codex Runtime in Arena

Run Codex-based harnesses through Arena's existing worker and provider broker.
Arena supplies the executable and a local Responses bridge; each harness
supplies `harness.run_icp(icp)`, local tools, instructions and company output.
The API, limits and request path are owned by `lab_arena/lab_arena_codex.py`,
`lab_arena/broker.py`, `lab_arena/lab_arena_checkpoint.py`, `scripts/install_arena_codex.py`
and the `tests/lab_arena/codex_*_test.py` files.

## Traps

- Codex HTTP and streaming retries are disabled. A transport failure or HTTP 5xx
  can have an unknown bill, so it must not create an automatic duplicate paid POST.
- The `session` `request_guard` is one local admission check per bridge HTTP
  request. It does not reserve quota: existing Codex, worker and credential retry
  paths can create more than one ledger identity around a model turn. A caller
  must obtain any authoritative state through a separate passive interface and own
  its phase and fallback decisions.
- The `quota_usage()` result is a point-in-time observation. It does not reserve a
  call or money, renew the lease, change admission, or promise that a later
  request will succeed.
- The upstream request is non-streaming and stateless (`stream=false`,
  `store=false`). Once billing is settled, the helper replays the native output
  items as SSE events for Codex. This deliberately buffers each model response;
  there is no token-by-token delivery from the provider.
- Codex disables its inner OS sandbox because the process is already inside
  gVisor, with a read-only image/source, an unprivileged UID, bounded writable
  directories and no external network interface. This helper is not a general
  host-side launcher and must not be used to run untrusted code outside Arena.

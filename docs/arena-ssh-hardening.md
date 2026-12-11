# Arena SSH server restrictions

The reviewed drop-in changes only `PermitRootLogin`, `AllowAgentForwarding`,
and `X11Forwarding` to `no`. Normal access stays `ec2-user` over SSM with sudo.
TCP forwarding remains available for the private TLS database tunnel. Public
SSH ingress stays closed. This does not change the SSM agent, authorized keys,
PAM, passwords, user lists, ports, or application processes.

Before application, independently verify the AWS account and exact instance,
keep the approved SSM recovery path available, and prove a fresh SSM SSH login,
sudo, binary stdin/SCP, and the existing local TCP database tunnel. Check the
actual effective connection contexts and any `Match` rules. Root authorized
keys do not substitute for this check. The helper checks loopback SSH contexts
for root and ec2-user on both IPv4 and IPv6 loopback; other address-specific
rules need separate operator inspection.

Run the exact reviewed committed helper as root on the verified host:

```bash
sudo python3 scripts/configure_arena_sshd.py --check
sudo python3 scripts/configure_arena_sshd.py --apply
```

Helper checks and rollback behaviour are owned by `scripts/configure_arena_sshd.py`
and `tests/test_configure_arena_sshd.py`.

Afterward, prove new SSM SSH connections and repeat sudo, binary stdin/SCP and
the existing TCP database tunnel. An existing open SSH session is not proof.
Keep the prior private inventory and native command results for review. Inspect
any reload or rollback failure before another application; do not clear public
SSH restrictions as a routine recovery step.

## OS security maintenance

Do not run a broad OS upgrade during a round. Kernel, container runtime and other
resident-service updates need separate drained maintenance and runtime verification.

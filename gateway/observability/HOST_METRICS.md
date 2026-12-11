# Gateway host metrics (CPU / memory / storage / network)

Host CPU / memory / disk / network come from a **separate** OpenTelemetry
Collector process installed on each gateway host. Its behaviour is owned by
`gateway/observability/install_hostmetrics_collector.sh`,
`gateway/observability/otelcol-hostmetrics.yaml` and
`tests/test_gateway_hostmetrics_collector.py`.

## Install — explicit host provisioning

This installer is intentionally **not** called by `gw_restart.sh`. Downloading a
package or changing systemd state must not become a dependency of the canonical
gateway restart. Install or refresh the collector as a separate, explicitly
authorized host operation:

```bash
cd /home/ec2-user/leadpoet_repo
sudo gateway/observability/install_hostmetrics_collector.sh
```

The operation is idempotent. Re-run it after rotating `GATEWAY_OTEL_TOKEN` or
changing the collector config.

Verify:

```bash
systemctl status otelcol-hostmetrics
journalctl -u otelcol-hostmetrics --since "10 minutes ago"
```

Then ask OnePatch to confirm recent
`service.name = leadpoet-gateway-host` metrics before considering the rollout
successful. A running service alone does not prove remote ingestion.

## Uninstall

```bash
sudo systemctl disable --now otelcol-hostmetrics
sudo rm -f /etc/systemd/system/otelcol-hostmetrics.service
sudo rm -f /etc/otelcol-hostmetrics/config.yaml /etc/otelcol-hostmetrics/collector.env
sudo rmdir /etc/otelcol-hostmetrics
sudo systemctl daemon-reload
```

The versioned binary and service account are intentionally retained for a safe
reinstall. The gateway's request spans are unaffected either way.

---
description: Automated scheduled backup timers running daily at 04:30 CET via systemd.
---

# Scheduled Backups

- Nightly database and etcd snapshot timers run daily at 04:30 CET via systemd user units with randomized jitter #time:2026-01-14 #conv:hermes:20260115_120000_00000001
- Retention policy prunes daily archives older than 14 days while keeping 4 weekly verified snapshots #time:2026-01-14 #conv:hermes:20260115_120000_00000001
- Always trigger an on-demand snapshot before rotating credentials documented in [Kubernetes Client Certificate CA Expiry](k8s-client-cert-expiry.md).

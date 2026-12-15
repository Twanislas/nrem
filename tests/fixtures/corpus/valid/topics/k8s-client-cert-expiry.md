---
description: Kubernetes client certificate CA expiry, kubeconfig renewal, and etcd peer CA rotation.
---

# Kubernetes Client Certificate CA Expiry

- Rotate cluster client CA certificates before kubeconfig expiry and renew admin credentials cleanly #time:2026-01-10 #conv:agy:a1b2c3d4
- Verify etcd peer CA rotation windows and check node clock sync (`ethtool` / NTP) before rolling control-plane nodes #time:2026-01-10 #conv:agy:a1b2c3d4
- Coordinate pre-rotation etcd snapshots with [Scheduled Backups](scheduled-backups.md) before applying CA bundle updates.

---
description: Diagnostic réseau WireGuard PPPoE, réglage MTU 1412 et bridage MSS nftables.
---

# Réseau WireGuard

- Régler le MTU à 1412 sur l'interface `wg0` pour éviter les blocages de poignées de main TLS sur les liaisons PPPoE #time:2026-01-15 #conv:agy:c3d4e5f6
- Activer le bridage TCP MSS (`clamp mss to pmtu`) dans nftables pour les sous-réseaux routés via le tunnel #time:2026-01-15 #conv:agy:c3d4e5f6
- Voir aussi [IDS Emerging Threats ET Categories](ids-signature-categories.md) pour le filtrage réseau périphérique et [Office Relocation IT Cutover](../projects/office-relocation.md) pour la migration VPN du nouveau site.

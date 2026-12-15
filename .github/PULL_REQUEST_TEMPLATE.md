## Summary

<!-- Briefly describe what this PR changes and why. -->

## Verification Checklist

- [ ] `make test` passes locally (`tests/fixtures/corpus/` used for any new corpus tests — never real personal notes)
- [ ] `make eval` passes (`15/15` Hit@1, `6/6` off-topic silence)
- [ ] Synced mirror files remain byte-identical if touched (`prompts/` x3 and `systemd/` x2)
- [ ] Harness plugin validated if touched (`agy plugin validate --strict plugins/antigravity` and/or `hermes plugins validate plugins/hermes`)
- [ ] Zero personal paths, real session UUIDs, or credentials introduced anywhere in code, tests, or docs

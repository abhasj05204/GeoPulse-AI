# Release-candidate checklist

This document separates completed development verification from deployment readiness. Phase 11 is documentation and placement preparation; it does not deploy or merge into main.

| Gate | Phase 10 reference status | Before production release |
|---|---|---|
| Python tests and lint | 181 passed; lint passed | Rerun on final release commit |
| Coverage | 82% combined statement/branch | Enforce 80% minimum |
| Dependency audit | No known findings in scanned environment | Rerun on resolved release dependencies |
| Static scan | No medium/high gate findings; 24 low findings remain | Review low findings and document dispositions |
| Fresh USGS retraining | Passed | Choose and verify final trusted bundles |
| API and dashboard | 40-request local concurrency smoke and 10 Chromium workspaces passed | Verify actual hosted services and mobile |
| Live Gemini | Skipped; Actions secret absent | Configure secret safely and run live verification, or explicitly disable provider |
| Chicago | Upstream acquisition HTTP 503 | Retry when practical or document as adapter-only |
| Hosting | Existing main deployment predates redesign | Verify branch, service configuration, storage and cold-start behavior |
| Public provider abuse protection | Per-process budgets only | Set provider quotas and deployment-appropriate access/rate limits |
| Documentation | Guides and reference evidence | Review links and ensure no stale deployment claim |

## Release order

1. Confirm production branch and current Render settings. Do not merge development changes until the artifact strategy and service start command are ready.
2. Build or restore trusted coherent model bundles, with exact source and environment provenance. Avoid retraining on every web-service start where possible.
3. Check dependencies, model compatibility, artifact hashes and readiness locally. Keep a known-good rollback bundle and previous deployment revision.
4. Configure secrets only in the hosting platform or GitHub Actions settings. Do not commit credentials. Confirm provider limits and spending controls.
5. Run final CI, security and real-data regressions. Document any optional skipped verification.
6. Only in Phase 12, merge develop into main and deploy intentionally. Verify hosted API health/readiness, dataset selection, prediction, dashboard, fallback and live provider if enabled.
7. Record deployed revision and smoke-test results. If readiness fails or artifacts mismatch, roll back; do not claim success based only on liveness.

No formal penetration test, exhaustive accessibility audit, production load certification or external prospective ML validation has been completed. These limits are especially important if the project moves beyond a research demo.

[Quality assurance](quality.md) · [Deployment guide](deployment.md) · [Model card](model-card.md)

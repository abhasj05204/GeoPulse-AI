# Deployment

GeoPulse uses the existing Render Free web services on the main branch:

- API: https://geopulse-api-hpjz.onrender.com
- Dashboard: https://geopulse-dashboard-u90n.onrender.com

These are the existing service addresses, not proof that the latest revision is live. Check the deployed commit and public smoke results after each release.

## Reference model release

The fixed release asset [geopulse-models-v1](https://github.com/abhasj05204/GeoPulse-AI/releases/tag/geopulse-models-v1) contains the verified historical NYC Phase 5 model with its matching Phase 4 panels and the USGS final regression bundle. It excludes raw records, browser screenshots, service logs and credentials. It is not a new independent model evaluation.

`configs/release-reference.json` pins the archive SHA-256 and source workflow IDs. The restore script downloads only that fixed public GitHub asset, limits compressed and unpacked sizes, allowlists managed file paths, verifies the archive digest and each dataset manifest, and publishes before the API starts. Never use user-supplied joblib artifacts.

## Existing Render services

The Blueprint retains both existing Free services and uses a single Uvicorn process. The API build restores the release bundle; its start script also restores it if missing or invalid. Render's built-in RENDER=true environment selects the reference startup path even if legacy GEOPULSE_TRAIN_ON_START is still true. Set GEOPULSE_DEPLOY_REFERENCE=true explicitly if needed. No live acquisition or training is required at cold start.

The API readiness route is /api/ready (NYC default). USGS readiness is /api/ready?dataset=usgs_socal. The dashboard uses the API's public URL, avoiding private networking requirements on Free instances.

If using existing manually configured services, the legacy build command still works: the start script restores the reference bundle before serving. Update build command and readiness health check to match render.yaml when appropriate. Do not create duplicate paid services.

## Release procedure

1. Run the Python quality checks and deployment candidate workflow.
2. Confirm the pinned model bundle is published and both datasets pass readiness and browser checks.
3. Merge the reviewed release into main. Both existing services have auto-deploy enabled.
4. Verify the actual Render deploy revision, public readiness and predictions for both datasets, and the dashboard in a browser.
5. Check logs for memory pressure, cold-start failures and errors. If a release fails, restore the previous known-good deployment using Render's rollback controls.

Free services can sleep after inactivity; cold start and capacity are not guaranteed. The filesystem is ephemeral; reference artifacts are restored from the checksummed release rather than retrained. Larger deployments should use persistent storage and separately validate resource capacity.

## Optional Gemini

Configure GEMINI_API_KEY only in the API service's environment. Never commit or disclose it. Gemini is optional; the local evidence fallback is supported. Provider quotas and distributed abuse controls are still required for production-scale public usage. Chicago's adapter is supported but no trained Chicago reference bundle is included.

See [quality assurance](quality.md) and [release checklist](release-checklist.md).

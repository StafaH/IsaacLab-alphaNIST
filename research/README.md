# Research tooling

This directory owns experiment orchestration, source-pinned runtime bundles,
memory calibration, Osmo launch, camera tuning, checkpoint playback, and reports.
Task configurations, models, algorithms, and simulator implementations stay under
`source/`.

Install from the repository root:

```bash
uv sync --extra alphanist-research
uv run --no-sync python -m alpha_nist_tools.play --help
uv run --no-sync python -m alpha_nist_tools.prepare --help
```

The extra installs this directory as the editable `alpha-nist-research` package,
alongside the AlphaNIST training dependencies. Existing `alpha_nist_tools` commands
work from either the development checkout or a bootstrapped runtime. See the
[AlphaNIST workflow guide](../docs/alphanist.md) for recipes and cluster commands.

Run the research tests from the repository root:

```bash
uv run --extra alphanist-research --extra test python -m pytest research/tests -q
```

Run `npm ci` and `npm run build:replay` here to rebuild the bundled browser viewer.
The utilities in `scripts/` check generated replays with Playwright installed in
the development environment. Browser assets and report templates are included in
the research package wheel.

Research tooling does not use Isaac Lab package changelogs or version-bump markers.
Document workflow changes here, in the workflow guide, and in pull requests.

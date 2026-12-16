---
hide:
    - navigation
---

# Community

ConfUSIus is developed in the open. This page gathers ways to contribute, report
issues, and connect with the people maintaining the project.

## Core Developers

<div class="grid cards" markdown>

-   [:fontawesome-brands-github: **Samuel Le Meur-Diebolt**](https://github.com/sdiebolt)

    ---

    Postdoctoral researcher,
    [Cortexlab](https://www.ucl.ac.uk/brain-sciences/cortexlab).

-   [:fontawesome-brands-github: **Felipe Cybis Pereira**](https://github.com/FelipeCybis)

    ---

    Independent researcher.

</div>

## Acknowledgments

We gratefully acknowledge Mark S. Blumberg, PhD, and Brett Dwyer, Research Associate, of
the University of Iowa Department of Psychological and Brain Sciences, for their
feedback on the ConfUSIus GUI plugin. We also thank them for providing an example SCAN
v2 file that helped guide the implementation of the experimental SCAN v2 loader.

## Contributing

We welcome contributions to ConfUSIus. This guide will help you get started.

### Getting Started

1. Open an issue to discuss your idea or bug fix.
2. Fork the repository on GitHub.
3. Clone your fork locally.
4. Set up the development environment.
5. Make your changes.
6. Submit a pull request.

### Development Installation

```bash
# Clone your fork
git clone https://github.com/confusius-tools/confusius.git
cd confusius

# Install with development dependencies
uv sync

# Run tests
just test

# Run pre-commit hooks
just pre-commit
```

### Code Style

- Use [ruff](https://docs.astral.sh/ruff/) for linting and formatting.
- Run pre-commits (e.g., using [prek](https://prek.j178.dev/)) and tests before
  committing.
- Add tests for new functionality.
- Update documentation as needed.

### Documentation

Documentation is built on GitHub Actions and deployed to a separate GitHub Pages
repository, the organization site
([confusius-tools/confusius-tools.github.io](https://github.com/confusius-tools/confusius-tools.github.io)).
Documentation is built and checked for every pull request. To publish a preview,
add the **`docs-preview` GitHub label** to the PR. The latest successful Docs build
for its current commit is deployed, and subsequent successful builds refresh the
preview automatically. A bot posts the preview URL and commit on the PR. Remove
the label to stop updates.
Build artifacts expire after 14 days; rerun the PR's Docs workflow if needed.
A nightly job deletes previews of closed PRs and of PRs without the label.

To build and serve the docs locally:

```bash
just sd
```

**Adding documentation images.** Image generators live in `docs/images/<topic>/generate.py`
(outputs are gitignored; only the script is committed). If you add a new one:

- Add it to the `just generate-doc-images` recipe in `justfile`.
- Register it in the **Generate documentation images** step of `.github/workflows/docs.yml`.
- If it uses an already-cached dataset, add the script path to that dataset's
  `hashFiles(...)` call in the workflow so the cache invalidates when the script changes.
  If it needs a new dataset, add a dedicated cache step.

**Adding examples.** Example scripts live in `docs/examples/` and are discovered
automatically by the gallery builder — no cache update needed (the cache key already
covers `docs/examples/**/*.py`). After adding a script, add its built output path to
the `nav` in `zensical.toml`. A new section also lists its own page first,
`examples/_built/<section>/index.md`, which makes the section name a link in the
navigation.

The gallery is built by [zallery](https://github.com/confusius-tools/zallery)
(`just gallery`). Its
[user guide](https://github.com/confusius-tools/zallery/tree/main/docs/user-guide)
covers the example format, the cell tags, and how a single run yields both the light
and the dark figures. What is specific to ConfUSIus:

- Pass the background to the plotting functions rather than relying on their
  `"black"` default: `bg_color = mpl.colors.to_hex(mpl.rcParams["figure.facecolor"])`.
  A figure left on pure black (the registration progress plot, a plotting call that
  makes its own figure without `bg_color`) is themed as a whole for both pages,
  pure-white data colors included.
- Leave `cmap` unset on `plot_stat_map` and `plot_matrix` so the library's
  background-aware default applies.
- For brand-colored lines, draw with the light-page variants `#d93a54` (red) and
  `#27906d` (turquoise); the dark rendering switches them to `#e94b5f` and `#3ad9a4`,
  and `inferno_r` becomes `inferno`. Default-cycle colors are the same on both pages.
  These pairs are the data of the `Figures` class in
  `tools/gallery.py`, a zallery
  [integration class](https://github.com/confusius-tools/zallery/blob/main/docs/user-guide/integrations.md);
  editing it invalidates the gallery cache.
- Nothing to write for the API links: each example page ends with the ConfUSIus
  functions and classes its cells use, linked to the API reference, and each of those
  API entries shows the example back as a card under "Examples using:". Only objects held
  by a name in a cell are found, so a method called on the result of another call
  (`cf.load(path).mean()`) is not listed.
- The gallery styles (cards, cell outputs, pandas tables, light and dark images) come
  from `zallery.css`, which zallery writes next to the built pages and `zensical.toml`
  lists before `docs/stylesheets/extra.css`. To change one, write a rule for the same
  class in `extra.css`, which wins; do not copy zallery's rules there.

### Reporting Issues

If you find a bug or have a feature request:

1. Check if the issue already exists.
2. Create a new issue with a clear description.
3. Include steps to reproduce (for bugs).
4. Include code examples if applicable.

### Code of Conduct

This project follows the [Contributor Covenant Code of Conduct](https://github.com/confusius-tools/confusius/blob/main/CODE_OF_CONDUCT.md).
By participating, you are expected to uphold it.

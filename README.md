# IMC Thesis — Method and experimental evaluation

This public working repository contains the thesis method chapter, its active appendices, and the progressively migrated experimental evaluation chapter. Chapters 1 and 2 are placeholders. Unpublished research notes, legacy files, and previous Git history are not included.

The source is typeset using XeLaTeX, BibTeX, and the Persian University of Tehran template. The font directory includes the nine font files needed by the current template settings, preserving the existing typography. See `font/README.md` for the template font notes.

## Build

On Ubuntu or Debian with TeX Live, install the dependencies listed in [the TeX Live Dockerfile](docker/texlive/Dockerfile) and run:

```bash
bash build.sh
```

The generated PDF is at `build/main.pdf`. The manually dispatched GitHub Actions workflow also builds and uploads the PDF as an artifact. This build performs no training or experimental computation.

The PDF workflow uses a reusable TeX Live container stored in GitHub Container
Registry. Its image tag is derived from the SHA-256 hash of
`docker/texlive/Dockerfile`. On an image miss, the workflow builds and publishes
the dependency image; otherwise it pulls the existing image without running APT.
For the first publication, select the optional `rebuild_image` input if the
registry reports an access error for a not-yet-created package. Select this input
again only to refresh the dependency image deliberately. Changes to the thesis
text, figures, fonts, or code do not invalidate the image.

The image contains dependencies only. The repository is mounted at PDF compilation time,
and compilation runs without network access. GitHub-hosted runners still pull
the image onto each new runner; the improvement is skipping the repeated
package installation and TeX format generation.

## Experiments

See [the research code documentation](code/README.md) for the importable package, tests, and reproducible E00 synthetic-data, E01 transition-convergence, E02 uniform-policy sensitivity, E03 guided-probability mixture, E04 shared-policy training, E05 paired-objective comparison, E06 graph sparsity, E07 large-reference training, E08 policy-family comparison and E09 independent-noise workflows. Results are generated independently of the PDF build.

See `README.upstream.md` and `LICENSE` for the template's original attribution and license.

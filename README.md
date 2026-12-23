# IMC Thesis — Method and experimental evaluation

This public working repository contains the thesis method chapter, its active appendices, and the progressively migrated experimental evaluation chapter. Chapters 1 and 2 are placeholders. Unpublished research notes, legacy files, and previous Git history are not included.

The source is typeset using XeLaTeX, BibTeX, and the Persian University of Tehran template. The font directory includes the nine font files needed by the current template settings, preserving the existing typography. See `font/README.md` for the template font notes.

## Build

On Ubuntu or Debian with TeX Live, install the dependencies listed in the GitHub Actions workflow and run:

```bash
bash build.sh
```

The generated PDF is at `build/main.pdf`. The manually dispatched GitHub Actions workflow also builds and uploads the PDF as an artifact. This build performs no training or experimental computation.

## Experiments

See [the research code documentation](code/README.md) for the importable package, tests, and reproducible E00 synthetic-data, E01 transition-convergence and E02 uniform-policy sensitivity workflows. Results are generated independently of the PDF build.

See `README.upstream.md` and `LICENSE` for the template's original attribution and license.

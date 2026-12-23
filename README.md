# IMC Thesis — Chapter 3 (working typeset snapshot)

This is the public, build-only snapshot of the thesis method chapter and its active appendices. Chapters 1 and 2 are placeholders to keep the third chapter and its section numbering intact. Chapter 4 (results), Chapter 5 (conclusion), experiment code, unpublished research notes, legacy files, and previous Git history are not included.

The source is typeset using XeLaTeX, BibTeX, and the Persian University of Tehran template. The font directory includes the nine font files needed by the current template settings, preserving the existing typography. See `font/README.md` for the template font notes.

## Build

On Ubuntu or Debian with TeX Live, install the dependencies listed in the GitHub Actions workflow and run:

```bash
bash build.sh
```

The generated PDF is at `build/main.pdf`. GitHub Actions also builds and uploads the PDF as an artifact. This build performs no training or experimental computation.

See `README.upstream.md` and `LICENSE` for the template's original attribution and license.

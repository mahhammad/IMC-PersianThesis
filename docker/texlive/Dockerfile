# Match the Ubuntu release used by the last successful native PDF build.
FROM ubuntu:26.04

ENV LANG=C.UTF-8 LC_ALL=C.UTF-8

RUN apt-get -o Acquire::Retries=3 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30 update \
    && DEBIAN_FRONTEND=noninteractive apt-get \
        -o Acquire::Retries=3 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30 \
        install -y --no-install-recommends \
        ca-certificates fontconfig fonts-dejavu-core poppler-utils xindy \
        texlive-xetex texlive-lang-arabic texlive-latex-extra texlive-fonts-recommended \
        texlive-pictures texlive-science texlive-bibtex-extra texlive-lang-other \
    && for tool in xelatex bibtex8 makeindex makeglossaries pdfinfo; do command -v "$tool" || exit 1; done \
    && kpsewhich xepersian.sty \
    && kpsewhich tikz.sty \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /work

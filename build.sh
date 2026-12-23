#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build/tex/appendices
root="$(pwd)"
run_xelatex() {
    local pass="$1"
    if ! xelatex -interaction=nonstopmode -halt-on-error -file-line-error \
        -output-directory=build main.tex > "build/xelatex-pass${pass}.log" 2>&1; then
        tail -n 100 "build/xelatex-pass${pass}.log"
        return 1
    fi
}
run_xelatex 1
cp tex/MyReferences.bib build/tex/MyReferences.bib
if ! (cd build && BIBINPUTS="$root:" bibtex8 -8 -W main) > build/bibtex.log 2>&1; then
    tail -n 100 build/bibtex.log
    exit 1
fi
if [ -s build/main.idx ]; then
    makeindex build/main.idx > build/makeindex.log 2>&1
fi
if [ -s build/main.glo ] || [ -s build/main.blo ] || [ -s build/main.acn ]; then
    makeglossaries -d build main > build/makeglossaries.log 2>&1 || {
        tail -n 100 build/makeglossaries.log
        exit 1
    }
fi
for pass in 2 3 4; do
    run_xelatex "$pass"
done
test -s build/main.pdf
if grep -E 'LaTeX Warning: There were (undefined references|multiply-defined labels)|LaTeX Warning: (Reference|Citation) .* undefined' build/main.log; then
    echo "Unresolved or duplicate references"
    exit 1
fi
pdfinfo build/main.pdf || true

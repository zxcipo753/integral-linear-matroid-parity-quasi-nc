# Integral linear matroid parity in deterministic quasi-NC

**Qian Peng and Peiwei Wu** · December 26, 2026  
Corresponding author [Qian Peng](mailto:qianpeng@student.unimelb.edu.au).

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [Exact finite checks](verify.py) · [Citation metadata](CITATION.cff)

## Result

Given a matrix with labelled pairs of columns, the algorithm returns a maximum-cardinality set of pairs whose columns are jointly linearly independent. It selects both columns of every chosen pair. Over any field, including characteristic two, the work is quasipolynomial and the depth polylogarithmic in the explicit dimensions, counting exact field operations and zero tests.

For binary rationals and explicitly represented finite fields, the algorithm gives uniform Boolean quasi-NC. An extension field is specified by a binary prime, a monic irreducible polynomial and polynomial-basis coordinates. The circuit generator uses logarithmic space in the size bound.

For $m$ labels the isolation family has $m^{O(\log^2 m)}$ members and uses $O(\log^3 m)$ bits per weight. Some member isolates each prescribed nonempty face of the paired bases. For search, $m$ includes all coordinate pairs added after padding to even row count. All trials run in parallel. Deterministic polynomial-work NC for exact cardinality search and quasi-NC for arbitrary binary weights remain open.

## Reading guide

- Sections 1–3 explain how cancellation can remove the cheapest graph matchings from a Pfaffian coefficient. Lemma 2 gives a local expansion. Section 2.3 illustrates the linear lift when three arguments of one star are dependent. Lemma 3 bounds the rank across a cut independently of the auxiliary graph size.
- Section 4 keeps old cuts when taking a minimum face. Lemma 4 gives signed incidence equations over the rationals for local state differences.
- Sections 5–6 choose digits on the current tree that cover all later refinements. Figure 1 illustrates partial chain endpoints. Equation (15) gives the explicit digits.
- Section 7 describes coordinate completion, determinant deletions and validation of candidate bases. The circuit enumerates digit sequences without constructing any of the proof's auxiliary trees.

## Reproduce the finite checks

Use Python 3.8 or later with the standard library. Run from this directory with assertions enabled.

```sh
OMP_NUM_THREADS=1 python3 -I -B -W error verify.py
```

The last line should be `PASS` and the exit status should be zero. The script uses exact arithmetic and fixed seeds. The following counts describe the supplied test cases.

| Test | Coverage |
|---|---|
| Generic pencils | 1,004 pencils, 588 singular, 62 with nonzero reconstructed constant components, 70 with relations |
| Cancellations and lifts | 2,484 nonzero two-site tensors, 300 cancelled minima repaired by basis changes, 120 relation-partner Pfaffian comparisons |
| Tree operations | 840 grouping tests, 2,252 equal-state comparisons, 19,200 greedy coefficient comparisons including 1,063 cancellations |
| Incidence and walks | 597 nonzero trivalent examples, 33 needing extra incidence rows, 274 walks with nonzero image, 302 short pieces and 146 nonzero vectors with zero image |
| Odd cut | A cut into two triples of the complete graph on six vertices leaves 9 of 15 perfect matchings and 3 states on each triangle |
| Search | 222 inputs, 666 trials, 330 isolated trials, 97 zero full determinants, 6,300 determinant computations and 2,784 binary gadget checks |

The pencil checks compute $u$ from the rank difference in (8). The short-piece test restricts $D$ to at most three, so the tested short pieces contain only one copy. The search checks compare the best valid projection with exhaustive optimization on small integer and prime-field inputs. They choose a separating digit using an enumerated optimum face and validate candidates against a basis table. The program omits general rational denominators, extension-field arithmetic, the full digit family and parallel circuit construction. The general expansion, termination, refinement induction and complexity bounds are analytic results.

## Build and integrity

The bibliography and vector figure are embedded in the single LaTeX source. To check the distributed files and build a separate copy with Tectonic, run the following commands.

```sh
shasum -a 256 -c SHA256SUMS.txt
mkdir -p build
tectonic --keep-logs --outdir build main.tex
```

The checksums cover the seven distributed files other than the checksum list. The PDF hash identifies the distributed build. A rebuild can have a different timestamp. The package uses the [MIT license](LICENSE).

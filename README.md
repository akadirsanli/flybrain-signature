# A fly brain learns to spot a signature

A real *Drosophila melanogaster* mushroom body — 2 439 Kenyon cells, 53 output
neurons and 31 197 measured synapses, taken from the FlyWire electron-microscope
connectome — is trained **in your browser, live**, to tell a **signature** from
**initials**, a **date**, a **redaction**, or ordinary **printed text** on
scanned documents.

Everything runs in one self-contained HTML file. No server, no network, no
machine-learning library, no gradient descent. The only thing that changes
during training is the strength of individual Kenyon-cell→output-neuron
synapses, and they change under the same local, dopamine-gated rule the animal
uses.

**[Open it in your browser](https://akadirsanli.github.io/flybrain-signature/)**
— or download [`index.html`](index.html) and double-click it. Press *Train the
fly*. There is no server, no build step and nothing to install: the page runs
entirely in the browser, offline, from that one file.

---

## What is real here, and what is not

This matters more than the accuracy number, so it comes first.

| | |
|---|---|
| **The wiring** | Real and unmodified. Every neuron, every connection and every synapse count comes from FlyWire FAFB v783 (an adult female fly), with cell types from Schlegel et al. (2024). Nothing was invented, added or pruned. |
| **The learning rule** | Real in form. A synapse weakens only when *its own* Kenyon cell is active *and* the dopaminergic neuron of *its own* compartment fires; it recovers when that neuron falls below baseline. No gradient, no backward pass, no optimiser — the whole update touches only the ~80 synapses whose presynaptic cell just fired. |
| **The input** | **Not real.** A fly has no retina for documents and cannot read. Ink marks are turned into 56 numbers by fixed image filters, and those numbers are fed in where the 56 olfactory glomeruli would be. The brain is being used as a learning machine on a task it never evolved for. |
| **The read-out** | **A simplification.** The 53 output neurons are grouped into 5 compartments, one per class, and the answer is the compartment with the most-weakened synapses. The real animal's 5 output neurons per compartment do not map onto 5 document categories. |
| **The task** | Real data. 2 299 scanned documents with 7 103 hand-drawn boxes (SignverOD). Scoring is on documents the brain never trained on. |

If you only remember one thing: **the connectome is real, the plasticity is
real, the eyes are fake.**

---

## The numbers

Trained for 16 000 conditioning trials on crops from 70 % of the documents, then
scored on crops from the other 30 % — **no page is in both halves**. Five seeds,
mean ± sd, produced by [`tools/benchmark.mjs`](tools/benchmark.mjs) running the
exact code the page runs:

| condition | balanced accuracy | signature | initials | date | redaction | print |
|---|---|---|---|---|---|---|
| **the fly, as wired** | **81.4 % ± 0.4** | 71.3 | 78.1 | 74.6 | 95.1 | 87.7 |
| dopamine switched off | 17.7 % ± 0.0 | 23.6 | 18.9 | 12.2 | 19.8 | 13.8 |
| labels shuffled | 23.7 % ± 9.7 | 18.4 | 30.6 | 15.1 | 38.0 | 16.7 |
| KC→MBON wiring shuffled | 81.2 % ± 0.5 | 71.0 | 78.2 | 74.4 | 95.2 | 87.2 |

Chance is 20 %. The best a perfectly fitted linear classifier can do from the
same 56 input channels — the ceiling this circuit is working under — is 88.5 %.

All four controls are in the page itself; you can run them yourself.

### The result that is least flattering, and most interesting

**Shuffling the wiring costs almost nothing.** Take every Kenyon
cell→output-neuron synapse, keep the counts, and deal them to the wrong
partners: 81.2 % instead of 81.4 %.

So the fly's *particular* wiring diagram is not what makes this work. What makes
it work is the shape of the circuit — a 56-channel input expanded into 2 439
sparsely firing cells (about 3 % active at a time), read out through a plastic
layer with a local teaching signal. That is exactly what the theory of this
circuit has long predicted, and it is consistent with the finding that
projection-neuron→Kenyon-cell connections are close to random in the animal
itself. It would have been convenient to leave this control out. It is in the
page, with its own paragraph.

What the first two rows show is the part that *is* load-bearing: with the
synapses frozen, or with the teaching signal scrambled, there is no learning at
all.

---

## How it works

```
page → ink blobs → 56 fixed filters → 56 PNs → 2 439 KCs → 53 MBONs → verdict
       (plain CV)   (not learned)    (divisive   (sparse,    (plastic)
                                     normalisation) APL-gated)
```

1. **Blob finding.** Binarise, dilate horizontally by about one character width,
   label 8-connected components, filter by size and ink fraction. Plain image
   processing, no learning. ([`src/proposals.js`](src/proposals.js))

2. **56 channels.** Each crop is letterboxed to 96×32 and summarised by oriented
   edge energy, ink density by zone, an orientation histogram, stroke thickness
   from successive erosions, neighbour-count topology, connected-component
   statistics, column-run and gap regularity, and baseline sharpness. These
   filters are identical for every class and never see a label.
   ([`src/sensor.js`](src/sensor.js))

3. **Antennal lobe.** The 56 channels pass through the divisive normalisation
   measured by Olsen & Wilson (2010), `R·x^1.5 / (σ^1.5 + x^1.5 + (m·x̄)^1.5)`,
   which is what keeps a faint pencil mark and a heavy signature in the same
   working range.

4. **Kenyon cells.** Each KC sums its own real claws — the actual
   projection-neuron→KC synapses from the connectome, signed by transmitter so
   that GABAergic input subtracts. The APL neuron then raises a global threshold
   until only ~3 % of KCs survive, each KC scaled by *its own* measured APL→KC
   synapse count. This is the sparse, high-dimensional code everything else
   depends on.

5. **Output neurons and dopamine.** Each MBON's drive is the sum of its real
   KC→MBON synapse counts times the current plastic weights, divided by what
   that same sum would be before any learning — so every compartment starts at
   exactly 1.0 and no neuron wins just by being large. Dopamine is *what the
   teaching signal says minus what the circuit already predicts*, which is a
   Rescorla–Wagner prediction error, and in the animal it reaches the
   dopaminergic neurons through real MBON→DAN feedback edges (864 of them exist
   in this data). Where KC activity and dopamine coincide, the synapse is
   depressed; where dopamine falls below baseline, it recovers.
   ([`src/brain.js`](src/brain.js))

The verdict is the compartment whose synapses have been depressed most for this
particular mark — in the animal, the MBON that has gone *quiet* is the one that
releases the behaviour.

---

## Repository layout

```
index.html             the deliverable: one file, no dependencies, ~790 KB
src/
  index.html           page shell and styles
  sensor.js            the 56 fixed input filters
  brain.js             the connectome brain: PN → KC → MBON, and the learning rule
  proposals.js         blob finder
  app.js               the page itself
tools/
  fetch.sh             download the public inputs
  prepare_pages.py     decode SignverOD into page rasters
  export_connectome.py FlyWire tables → connectome JSON
  pick_skeletons.py    choose neurons for the anatomical drawing
  features.py          reference implementation of sensor.js
  brain.py             reference implementation of brain.js (NumPy)
  make_dataset.py      cut and label training crops
  export_assets.py     pack the browser assets
  export_bench.py      flatten the full crop set for the benchmark
  benchmark.mjs        the honest numbers
  build.py             inline everything into index.html
test/
  test_sensor.py       sensor.js vs features.py on real crops
  test_brain.py        brain.js vs brain.py: KC codes, drives, post-learning state
  test_page.mjs        load the built page in Chromium, train it, check it learns
```

The JavaScript is not a loose re-implementation of the Python. `test_brain.py`
asserts the two agree to 6×10⁻⁶ on the Kenyon-cell code, on every compartment
drive, and on the evidence after 36 conditioning trials; `test_sensor.py` asserts
the feature extractors agree to 1.2×10⁻³ (float32 rounding on one near-zero
cosine).

## Rebuilding it

```bash
bash tools/fetch.sh data/                      # ~800 MB of public data
python3 tools/prepare_pages.py data
python3 tools/export_connectome.py data ds/connectome.json
python3 tools/make_dataset.py data ds          # -> ds/marks.npz
python3 tools/features.py ds                   # 56 channels -> ds/feat.npz
python3 tools/export_assets.py data ds assets
python3 tools/build.py assets index.html

python3 test/test_sensor.py ds assets          # all three should print OK
python3 test/test_brain.py ds assets
node     test/test_page.mjs index.html

python3 tools/export_bench.py ds /tmp/bench.bin
node     tools/benchmark.mjs assets /tmp/bench.bin 5
```

Requires Python 3 with numpy, pandas, pyarrow and Pillow; Node 18+; and
Playwright only for `test_page.mjs`.

---

## Limits — please read before using this for anything

* It separates **kinds of mark**. It does **not** identify *whose* signature a
  mark is, and it cannot tell a genuine signature from a forgery. Those are
  different problems and this circuit is not doing them.
* It was trained on one public collection of American documents — tobacco
  litigation, GSA leases, NIST forms, bank cheques — scanned decades ago, mostly
  in English. Nothing here has been checked against documents of any other kind.
* The blob finder, not the brain, decides what gets looked at. On a dense page it
  merges nearby marks and misses faint ones. Marks it never proposes are marks
  the brain never sees.
* 81 % balanced accuracy on five classes means roughly one mark in five is called
  wrong, and the two classes a document reviewer would care most about —
  signature versus initials — are exactly the pair it confuses most.
* **This is a demonstration of a learning circuit, not a document-control tool.**
  Do not put it in a process where a wrong answer matters.

## Provenance and licences

* **Connectome** — FlyWire FAFB v783. Dorkenwald et al., *Neuron-level
  connectomics of an adult fly brain*, Nature 634 (2024); Schlegel et al.,
  *Whole-brain annotation and multi-connectome cell typing*, Nature 634 (2024).
  Data CC BY 4.0, from the public Codex dumps.
* **Documents** — SignverOD (Dibia, 2022), Apache-2.0, built from Tobacco800,
  NIST Special Database 2, GSA lease documents and a bank-cheque set.
* **Physiology** — Olsen & Wilson, *Divisive normalization in olfactory
  population codes*, Neuron 66 (2010). Dopamine-gated compartment-specific
  depression: Hige et al., Neuron 88 (2015); Cohn et al., Cell 163 (2015); Aso &
  Rubin, eLife 5 (2016).

Code in this repository: MIT. The data it is built from keeps its own licence;
none of it is redistributed here.

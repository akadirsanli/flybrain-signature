# A fly brain learns to spot a signature

A real *Drosophila melanogaster* mushroom body — 2 439 Kenyon cells, 53 output
neurons and 144 909 measured synapses between them (31 197 connections), taken from the FlyWire electron-microscope
connectome — is trained **in your browser, live**, to tell a **signature** from
**initials**, a **date**, a **redaction**, or ordinary **printed text** on
scanned documents.

**[Open it in your browser](https://akadirsanli.github.io/flybrain-signature/)**
— or download [`index.html`](index.html) and double-click it. Press *Train the
fly*.

There is no server, no build step, no install and no network call. One 2.3 MB HTML file holds the connectome, the documents and the whole learning rule, and
it works offline. No TensorFlow, no PyTorch, no gradient descent: the only thing
that changes during training is the strength of individual Kenyon-cell→output
synapses, under a local, dopamine-gated rule modelled on the animal's.

![the circuit in 3-D while the fly examines a mark](docs/stage.jpg)

The large view is the circuit itself: 2 937 neurons, **each drawn from its own
traced skeleton** at its real position. Drag to turn it. For every mark you see,
in order:

1. **projection neurons** (blue) carry the input from the antennal lobe,
2. the few percent of **Kenyon cells** (pink) that fired light up, along their
   own axons,
3. the **output neurons**, one colour per compartment, light by how much drive
   their compartment has left. Learning weakens synapses, so the answer is the
   compartment that goes *darkest*,
4. **dopamine neurons** light by the size of the prediction error: amber above
   baseline, violet below. Only while the fly is learning.

**Show memory** colours every Kenyon cell by the class whose synapses it has
weakened most. It starts blank and fills in as you train.

![what the Kenyon cells have learned](docs/memory.jpg)

**Sound** (off until you press it) is made from the same numbers: a note for
each Kenyon cell that fired, five held voices for the five compartments, of which
the one that drops out is the answer, and a falling bass note as heavy as the
prediction error, so it fades as the fly learns.

What is staged: the fly at the desk is a drawing, the pulses are slowed so that
they can be seen, and the notes are fitted to a scale and a beat. The shapes, the
brightness, the loudness and the answers are not. While training is off the desk
tests the fly on documents it never trained on, and nothing is learned.

---

## Does the fly actually understand signatures?

No. And the distinction matters, so here it is plainly.

**What it really does:** it learns a statistical association between a sparse
pattern of firing neurons and a compartment of output neurons. Show it enough
marks labelled *signature*, and the synapses carrying "signature-ish" patterns
into the signature compartment get weaker, so that compartment goes quiet when a
signature appears. That is learning in the full sense — the brain had never seen
these documents, and the controls below show accuracy stays near chance without it — but it
is association, not comprehension.

**What it does not do:** it has no concept of a person, of consent, of a name,
or of what a signature is *for*. It cannot read. Shown a signature upside down
on a page type it never trained on, it has no idea it should still count.

The honest summary: **this is a real brain doing real learning on a task it
never evolved for.** It is not a document-understanding system, and it is not
intelligent in the way the word suggests.

---

## The numbers

Trained for 16 000 conditioning trials on marks from 70 % of the documents, then
scored on marks from the other 30 % — **no page is in both halves**. Five seeds,
mean ± sd, produced by [`tools/benchmark.mjs`](tools/benchmark.mjs) running the
exact code the page runs:

| condition | balanced accuracy | signature | initials | date | redaction | print |
|---|---|---|---|---|---|---|
| **the fly, as wired** | **81.4 % ± 0.4** | 71.3 | 78.1 | 74.6 | 95.1 | 87.7 |
| dopamine switched off | 17.7 % ± 0.0 | 23.6 | 18.9 | 12.2 | 19.8 | 13.8 |
| labels shuffled | 23.7 % ± 9.7 | 18.4 | 30.6 | 15.1 | 38.0 | 16.7 |
| KC→MBON wiring shuffled | 81.2 % ± 0.5 | 71.0 | 78.2 | 74.4 | 95.2 | 87.2 |

Chance is 20 %. For reference, an ordinary linear classifier fitted to the same 56 input channels reaches 88.5 %.

All four controls are in the page itself; you can run them yourself.

### The result that is least flattering, and most interesting

**Shuffling the wiring costs almost nothing.** Take every Kenyon
cell→output-neuron synapse, keep the counts, and deal them to the wrong
partners: 81.2 % instead of 81.4 %.

So the fly's *particular* wiring diagram is not what makes this work. What makes
it work is the shape of the circuit — 56 input channels expanded into 2 439
sparsely firing cells (7 % active on an average mark), read out through a
plastic layer with a local teaching signal. That is exactly what the theory of this
circuit has long predicted, and it fits the finding that projection
neuron→Kenyon cell connections are close to random in the animal itself. It
would have been convenient to leave this control out. It is in the page, with
its own paragraph.

What the two rows above it show is the part that *is* load-bearing: with the
synapses frozen, or with the teaching signal scrambled, accuracy stays around chance.

---

## What is real here, and what is not

| | |
|---|---|
| **The wiring** | Real. Every neuron, connection and synapse count comes from FlyWire FAFB v783 (an adult female fly), with cell types from Schlegel et al. (2024). Nothing was invented. Two selections were made: Kenyon cells with input from uniglomerular projection neurons, and output neurons receiving at least 100 synapses from them. |
| **The learning rule** | Real in form. A synapse weakens only when *its own* Kenyon cell is active *and* the dopaminergic neuron of *its own* compartment fires; it recovers when that neuron falls below baseline. One update touches only the connections of the ~170 cells that just fired, roughly 2 000 of 31 197. |
| **The input** | **Not real.** A fly has no retina for documents and cannot read. Ink marks are turned into 56 numbers by fixed image filters, and those numbers are fed in where the 56 olfactory glomeruli would be. |
| **The read-out** | **A simplification.** The 53 output neurons are grouped into 5 compartments, one per class. The animal's real compartments do not map onto document categories. |
| **The task** | Real data. 2 299 scanned documents with 7 103 hand-drawn boxes (SignverOD). Scored on documents never trained on. |

If you remember one line: **the connectome is real, the plasticity is real, the
eyes are fake.**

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

2. **56 channels.** Each mark is letterboxed to 96×32 and summarised by oriented
   edge energy, ink density by zone, an orientation histogram, stroke thickness
   from successive erosions, neighbour-count topology, connected-component
   statistics, column-run and gap regularity, and baseline sharpness. These
   filters are identical for every class and never see a label.
   ([`src/sensor.js`](src/sensor.js))

3. **Antennal lobe.** The 56 channels pass through the divisive normalisation
   measured by Olsen & Wilson (2010), `R·x^1.5 / (σ^1.5 + x^1.5 + (m·x̄)^1.5)`,
   which keeps a faint pencil mark and a heavy signature in the same working
   range.

   The positions used to draw the brain come from the same annotation table:
   one measured point per neuron, in voxels, which times (4, 4, 40) is
   nanometres and lands within about 100 nm of that neuron's own traced
   skeleton. The dots are where the cells are, not a layout.

4. **Kenyon cells.** Each KC sums its own real claws — the actual projection
   neuron→KC synapses from the connectome, signed by transmitter so GABAergic
   input subtracts. The APL neuron then imposes a global threshold, set at the
   97th percentile of the drive (`SPARSITY = 0.03`) but scaled per cell by
   *that cell's own* measured APL→KC synapse count — so weakly inhibited cells
   survive a little past it. The result is **7 % of Kenyon cells firing on an
   average mark** (5th–95th percentile: 3.7–10.7 %), which is the sparse,
   high-dimensional code everything else depends on. The live figure is shown
   on the page as you train.

5. **Output neurons and dopamine.** Each MBON's drive is the sum of its real
   KC→MBON synapse counts times the current plastic weights, divided by what
   that sum would be before any learning — so every compartment starts at
   exactly 1.0 and no neuron wins by being large. Dopamine is *what the teaching
   signal says minus what the circuit already predicts*: a Rescorla–Wagner
   prediction error, which the model computes directly. In the animal it is thought to reach the dopaminergic neurons through MBON→DAN feedback; 864 such connections exist in this data, but they are not simulated. Where
   KC activity and dopamine coincide the synapse is depressed; where dopamine
   falls below baseline it recovers. ([`src/brain.js`](src/brain.js))

The verdict is the compartment whose synapses have been depressed most for this
mark — in the animal, the MBON that has gone *quiet* is the one that releases
the behaviour.

---

## Where to take this next

Ranked by what the measurements say is actually worth doing. One line to keep in mind: the brain gets 81.4 % and a linear classifier on the *same* 56 channels gets 88.5 %, so about 7 points are known to be available without touching the front end. Going well beyond that probably means better senses, or better data.

### 1. More documents, especially the rare classes — biggest lever

The whole corpus has 3 962 signature boxes but only **511 initials** and **272
dates**, and dates are what the brain mixes up most, with both signatures and initials. A
few hundred well-chosen pages would move this more than any change to the
circuit.

[`tools/import_documents.py`](tools/import_documents.py) exists for this — see
*Add your own documents* below. The pipeline splits train and test **by
document**, so new pages never leak into the test set by accident.

### 2. Better senses — raises the limit itself

The 56 channels limit everything downstream. They currently describe ink statistics;
they say little about *stroke dynamics*, which is what actually separates a
signature from initials: loop count, curvature, how often the pen reverses,
how many separate strokes there are, the long horizontal sweep a signature
usually has. Add those and the 88.5 % should move.

Where: [`tools/features.py`](tools/features.py) is the reference
implementation, [`src/sensor.js`](src/sensor.js) is its port, and
[`test/test_sensor.py`](test/test_sensor.py) fails loudly if they drift apart.
Keep channels at 56 if you want to stay anatomically honest (one per glomerulus)
— which means **replacing** weak channels, not appending.

### 3. Better blob finding — biggest lever for whole-page use

On a real page the brain only ever sees what the blob finder proposes. On the
four demo documents it proposes 9–13 blobs where the annotators drew 2–5, and it
merges marks that sit close together. Improving
[`src/proposals.js`](src/proposals.js) / [`tools/proposals.py`](tools/proposals.py)
would raise end-to-end page performance more than any classifier tweak. Measure
it with recall of the annotated boxes at IoU ≥ 0.45, not with accuracy.

### 4. Both hemispheres

The export currently ships the right mushroom body only.
Using both would give 4 824 Kenyon cells. Measured on the current channels this was worth **nothing**
(82.3 % vs 82.2 %) and doubles the asset size, which is why it is off. With
richer channels (item 2) the extra capacity may start to pay; it needs a change in [`tools/export_connectome.py`](tools/export_connectome.py) and a benchmark run.

### 5. The learning schedule

Not retuned since the task changed. Worth a sweep:

| knob | where | now | note |
|---|---|---|---|
| `SPARSITY` | `tools/brain.py`, `DEFAULTS` in `src/brain.js` | 0.03 | APL threshold quantile (gives ~7 % firing) |
| `W_MAX` | same | 2.5 | above 1 because KC→MBON plasticity is bidirectional |
| `V_SCALE` | same | 0.35 | depression that counts as a fully learned association |
| `ETA0`, `ETA_DECAY` | `src/app.js`, `tools/benchmark.mjs` | 0.3, 0.15 | learning rate and its decay over the run |
| `PLAN` | same | 16 000 | conditioning trials; the curve is flat well before this |

`tools/benchmark.mjs` takes about 12 s per condition, so a sweep is cheap.

### 6. Things that would make it genuinely useful, and are not done

* **An "I don't know" answer.** Right now every mark gets one of five labels.
  A rejection threshold on the winning compartment's margin would let it say
  nothing, which is what you want on a page full of unfamiliar marks.
* **Calibration.** The compartment drives are not probabilities and should not
  be read as confidence.
* **Documents that are not American office paper from the 1990s.** Nothing here
  has been checked against any other kind of document.

---

## Add your own documents

Put page images in a folder, write one CSV row per mark, and run the importer.
Boxes are in pixels of the original image, origin top-left:

```csv
file,class,x,y,w,h
invoice_01.png,signature,812,1455,430,120
invoice_01.png,date,1180,1460,210,60
form_7.jpg,initials,96,300,70,58
```

`class` is one of `signature`, `initials`, `date`, `redaction`. Pages with no
rows are still useful — every mark on them becomes a *print* example.

```bash
python3 tools/import_documents.py my_pages/ my_labels.csv data/
python3 tools/make_dataset.py data ds        # recut the crops
python3 tools/features.py ds                 # 56 channels
python3 tools/export_assets.py data ds assets
python3 tools/build.py assets index.html     # rebuild the page
```

The importer appends and skips pages it has already taken, so you can run it
again whenever new documents arrive. Bad rows (box outside the image, unknown
class, missing file) are reported and skipped, never guessed at.
[`test/test_import.py`](test/test_import.py) draws synthetic pages, imports them
and reads them back through the real pipeline.

**Before importing anything**: these documents end up embedded, in readable
form, in an HTML file that anyone you send it to can open. Do not import
anything you would not publish.

---

## Repository layout

```
index.html             the deliverable: one file, no dependencies, 2.3 MB
src/
  index.html           page shell and styles
  sensor.js            the 56 fixed input filters
  brain.js             the connectome brain: PN → KC → MBON, and the learning rule
  proposals.js         blob finder
  desk.js              the fly at its desk
  brain3d.js           the 3-D view of the circuit (plain WebGL 2)
  sound.js             the trial as sound (Web Audio)
  app.js               the page itself
tools/
  fetch.sh             download the public inputs
  prepare_pages.py     decode SignverOD into page rasters
  import_documents.py  add your own labelled documents
  export_connectome.py FlyWire tables → connectome JSON
  export_brain3d.py    every neuron's skeleton → the 3-D view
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
  test_import.py       import documents and read them back through the pipeline
  test_page.mjs        load the built page in Chromium, train it, check it learns
```

The JavaScript is not a loose re-implementation of the Python. `test_brain.py`
asserts the two agree to 6×10⁻⁶ on the Kenyon-cell code, on every compartment
drive, and on the state after 36 conditioning trials; `test_sensor.py` asserts
the feature extractors agree to 1.2×10⁻³ (float32 rounding on one near-zero
cosine). **If you change one side, change the other and run the test** — this is
the only thing in the project that is easy to get subtly wrong.

## Rebuilding it from scratch

```bash
bash tools/fetch.sh data/                      # ~800 MB of public data
python3 tools/prepare_pages.py data
python3 tools/export_connectome.py data ds/connectome.json
python3 tools/make_dataset.py data ds          # -> ds/marks.npz
python3 tools/features.py ds                   # 56 channels -> ds/feat.npz
python3 tools/export_assets.py data ds assets
python3 tools/export_brain3d.py data ds/connectome.json assets   # downloads 2 937 skeletons
python3 tools/build.py assets index.html

python3 test/test_sensor.py ds/feat.npz        # all four should print OK
python3 test/test_brain.py assets ds/feat.npz
python3 test/test_import.py
node     test/test_page.mjs index.html

python3 tools/export_bench.py ds /tmp/bench.bin
node     tools/benchmark.mjs assets /tmp/bench.bin 5
```

Requires Python 3 with numpy, pandas, pyarrow and Pillow; Node 18+; and
Playwright only for `test_page.mjs`. The full rebuild takes roughly half an hour,
most of it downloading and decoding page images.

---

## Limits — please read before using this for anything

* It separates **kinds of mark**. It does **not** identify *whose* signature a
  mark is, and it cannot tell a genuine signature from a forgery. Those are
  different problems and this circuit is not doing them.
* It was trained on one public collection of American documents — tobacco
  litigation, GSA leases, NIST forms, bank cheques — scanned decades ago, mostly
  in English. Nothing here has been checked against documents of any other kind.
* The blob finder, not the brain, decides what gets looked at. Marks it never
  proposes are marks the brain never sees.
* 81 % balanced accuracy on five classes means roughly one mark in five is
  called wrong, and the two classes a document reviewer would care most about —
  signature versus initials — are among those it mixes up.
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
  depression: Hige et al., Neuron 88 (2015); Cohn et al., Cell 163 (2015);
  Aso & Rubin, eLife 5 (2016).

Code in this repository: MIT. The data it is built from keeps its own licence;
`index.html` embeds a small part of it: the wiring and simplified skeletons of this circuit, the cut-out marks, and four sample pages.

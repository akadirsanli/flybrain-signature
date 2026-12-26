"""The mushroom body, wired from the FlyWire connectome, as a reference model.

Reference implementation in NumPy. src/brain.js is a port of this file and
test/test_brain.py checks that the two give the same answers on the same input.

Nothing in the wiring is fitted. The only numbers that ever change are the
KC->MBON synaptic weights, and they change only by the dopamine-gated rule in
`learn`: a synapse is depressed when its Kenyon cell is active while the
dopaminergic neuron of its compartment fires, and recovers when that compartment's
dopaminergic neuron is below baseline. There is no gradient and no backward pass.
"""
import json

import numpy as np

# Olsen & Wilson 2010, divisive normalisation at the antennal lobe
R_MAX, SIGMA, M_INH = 165.0, 12.0, 10.63
SPARSITY = 0.03          # sets the APL threshold at this quantile of the KC drive;
#                          per-cell APL weighting then lets ~7% through, not 3%
W_MIN, W_MAX = 0.02, 2.5  # KC->MBON plasticity is bidirectional, so W_MAX > 1
V_SCALE = 0.35           # depression that counts as a fully learned association


class Brain:
    def __init__(self, conn, n_classes=5, gain=None):
        self.gloms = conn["glomeruli"]
        self.nG = len(self.gloms)
        self.nC = n_classes
        self.gain = np.ones(self.nG, np.float32) if gain is None else np.asarray(gain, np.float32)
        kc0 = 0
        rows, cols, vals = [], [], []
        km_k, km_m, km_s, comp, self.mbons = [], [], [], [], []
        k2a, a2k = [], []
        for h in conn["halves"]:
            n = len(h["kc"])
            rows += [k + kc0 for k in h["pk"][0]]
            cols += h["pk"][1]
            vals += h["pk"][2]
            m0 = len(self.mbons)
            for m in h["mbon"]:
                self.mbons.append(dict(m, side=h["side"]))
            km_k += [k + kc0 for k in h["km"][0]]
            km_m += [m + m0 for m in h["km"][1]]
            km_s += h["km"][2]
            k2a += h["k2a"]
            a2k += h["a2k"]
            kc0 += n
        self.nK, self.nM = kc0, len(self.mbons)
        self.W = np.zeros((self.nG, self.nK), np.float32)      # PN -> KC claws
        self.W[cols, rows] = vals
        self.claw = np.maximum(np.abs(self.W).sum(0), 1.0)
        self.aplOut = np.asarray(a2k, np.float32)
        self.aplOut /= self.aplOut.mean()                      # APL -> KC, relative strength
        self.M = np.zeros((self.nK, self.nM), np.float32)      # KC -> MBON synapse counts
        np.add.at(self.M, (np.array(km_k), np.array(km_m)), np.array(km_s, np.float32))
        self.M /= np.maximum(self.M.sum(0, keepdims=True), 1.0)

        # one compartment group per class: MBON types dealt out by KC input, so the
        # groups get a comparable share of the lobes. Both hemispheres follow the same map.
        types = sorted({m["type"] for m in self.mbons},
                       key=lambda t: -sum(m["kc"] for m in self.mbons if m["type"] == t))
        self.typeGroup = {t: i % n_classes for i, t in enumerate(types)}
        self.group = np.array([self.typeGroup[m["type"]] for m in self.mbons])
        self.G = np.stack([(self.group == c).astype(np.float32) for c in range(n_classes)])
        self.base = self.M @ self.G.T                          # KC -> group, unlearned
        self.reset()

    def reset(self):
        self.w = np.ones((self.nK, self.nM), np.float32)

    # ---- sensory path -------------------------------------------------
    def pn(self, x):
        """56 sensory channels -> projection-neuron rates (divisive normalisation)."""
        x = np.maximum(np.asarray(x, np.float32) * self.gain, 0)
        s = x.sum(-1, keepdims=True) / self.nG
        return R_MAX * x ** 1.5 / (SIGMA ** 1.5 + x ** 1.5 + (M_INH * s) ** 1.5)

    def kc(self, pn):
        """Projection-neuron rates -> sparse Kenyon-cell code, normalised by the APL."""
        u = (pn @ self.W) / np.sqrt(self.claw)
        k = max(1, int(SPARSITY * self.nK))
        th = np.partition(u, -k, axis=-1)[..., [-k]]
        r = np.maximum(u - th * self.aplOut, 0)
        s = r.sum(-1, keepdims=True)
        return r / np.where(s > 0, s, 1) * k

    def code(self, x):
        return self.kc(self.pn(x))

    # ---- readout ------------------------------------------------------
    def drive(self, k):
        """Output of each compartment group, 1.0 when nothing has been learned."""
        cur = k @ ((self.M * self.w) @ self.G.T)
        return cur / np.maximum(k @ self.base, 1e-9)

    def evidence(self, k):
        """How strongly this input is associated with each class."""
        return np.clip((1.0 - self.drive(k)) / V_SCALE, -2, 2)

    def predict(self, x):
        return int(np.argmax(self.evidence(self.code(x))))

    # ---- the learning rule --------------------------------------------
    def learn(self, k, label, eta=0.25):
        """One conditioning trial: the dopaminergic neuron of the true class fires.

        dopamine = (what the unconditioned stimulus says) - (what this input already
        predicts). Positive dopamine depresses the active synapses in that
        compartment; negative dopamine, which is what the other compartments get
        when their expected teaching signal fails to arrive, lets them recover.
        """
        v = self.evidence(k)
        us = np.zeros(self.nC, np.float32)
        us[label] = 1.0
        dan = us - v                                    # dopamine, per compartment group
        act = np.flatnonzero(k > 0)
        if len(act) == 0:
            return dan
        step = np.outer(k[act], dan) @ self.G           # KC x MBON, by compartment
        self.w[act] = np.clip(self.w[act] * np.clip(1.0 - eta * step, 0.1, 2.0), W_MIN, W_MAX)
        return dan


def load(path, **kw):
    return Brain(json.load(open(path)), **kw)

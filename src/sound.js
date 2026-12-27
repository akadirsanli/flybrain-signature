// The trial, as sound. Flies' neurons do not sound like this: the timbres and
// the scale are chosen, but what plays, how loud, and where, is read from the
// model.
//
//   Kenyon cells   one short note per cell that fired: louder = fired harder,
//                  pitch = cell type, left/right = where its cell body sits
//   outputs        one held voice per compartment, as loud as its drive.
//                  Learning depresses it, so the answer is the voice that drops
//   dopamine       a falling bass note, as loud as the prediction error, so it
//                  is heavy at first and fades as the fly learns
const HZ = n => 440 * Math.pow(2, (n - 69) / 12);
const SCALE = [0, 3, 5, 7, 10];                       // D minor pentatonic
const VOICES = [38, 45, 50, 53, 57];                  // one per class

export class Sound {
  constructor() { this.on = false; this.played = { notes: 0, bass: 0 }; }

  async toggle() {
    if (!this.ctx) this.build();
    this.on = !this.on;
    if (this.on) await this.ctx.resume();
    this.master.gain.setTargetAtTime(this.on ? 1.9 : 0, this.ctx.currentTime, 0.08);
    return this.on;
  }

  build() {
    const c = this.ctx = new (window.AudioContext || window.webkitAudioContext)();
    const limit = this.out = c.createDynamicsCompressor();
    this.master = c.createGain(); this.master.gain.value = 0;
    this.master.connect(limit).connect(c.destination);
    const len = c.sampleRate * 3, ir = c.createBuffer(2, len, c.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const d = ir.getChannelData(ch);
      for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / len, 3.2);
    }
    const hall = c.createConvolver(); hall.buffer = ir;
    this.wet = c.createGain(); this.wet.gain.value = 0.55;
    this.wet.connect(hall).connect(this.master);
    this.voice = VOICES.map((n, i) => {
      const g = c.createGain(), f = c.createBiquadFilter(), p = c.createStereoPanner();
      g.gain.value = 0; f.type = 'lowpass'; f.frequency.value = 620; f.Q.value = 2.5; p.pan.value = (i - 2) * 0.32;
      for (const cents of [-7, 6]) {
        const o = c.createOscillator(); o.type = 'sawtooth'; o.frequency.value = HZ(n); o.detune.value = cents;
        o.connect(f); o.start();
      }
      f.connect(g).connect(p); p.connect(this.master); p.connect(this.wet);
      return g.gain;
    });
  }

  tone(type, hz, at, dur, gain, pan, wet) {
    const c = this.ctx, o = c.createOscillator(), g = c.createGain(), p = c.createStereoPanner();
    o.type = type; o.frequency.value = hz; p.pan.value = pan;
    g.gain.setValueAtTime(0, at); g.gain.linearRampToValueAtTime(gain, at + 0.004);
    g.gain.exponentialRampToValueAtTime(1e-4, at + dur);
    o.connect(g).connect(p); p.connect(this.master); if (wet) p.connect(this.wet);
    o.start(at); o.stop(at + dur + 0.02);
    return o;
  }

  /** cells: [{level 0..1, type, pan -1..1}], spread over `span` seconds, hardest first */
  volley(cells, span) {
    if (!this.on) return;
    const t = this.ctx.currentTime + 0.02, s = cells.slice().sort((a, b) => b.level - a.level);
    s.forEach((k, i) => {
      const oct = k.type.startsWith('KCg') ? 62 : k.type.startsWith('KCab') && !k.type.startsWith('KCabp') ? 86 : 74;
      const slot = Math.floor(i / s.length * 12) / 12 * span;       // twelve steps, so it has a pulse
      this.tone('sine', HZ(oct + SCALE[k.id % 5]), t + slot + (k.id % 7) * 0.003, 0.1 + 0.25 * k.level,
        0.012 + 0.035 * k.level, k.pan * 0.9, true);
    });
    this.played.notes += s.length;
  }

  /** level of each compartment's voice, 0..1 */
  outputs(level, dur) {
    if (!this.on) return;
    const t = this.ctx.currentTime;
    this.voice.forEach((g, i) => {
      g.cancelScheduledValues(t);
      g.setTargetAtTime(0.085 * level[i], t, 0.09); g.setTargetAtTime(0, t + dur, 0.35);
    });
  }

  dopamine(error) {
    if (!this.on) return;
    const t = this.ctx.currentTime, a = Math.min(1, Math.abs(error));
    if (a < 0.03) return;
    const o = this.tone('sine', 110, t, 1.1, 0.42 * a, 0, false);
    o.frequency.exponentialRampToValueAtTime(36.7, t + 0.22);
    this.played.bass++;
  }

  stamp() { if (this.on) this.tone('triangle', 82, this.ctx.currentTime, 0.09, 0.25, -0.1, true); }

  /** Plays once, when a full training run ends: a choir-like chord. */
  finish() {
    if (!this.on) return;
    const c = this.ctx, t = c.currentTime;
    for (const n of [50, 57, 62, 65, 69, 74]) {
      const o = c.createOscillator(), g = c.createGain();
      o.type = 'sawtooth'; o.frequency.value = HZ(n); o.detune.value = Math.random() * 14 - 7;
      g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(0.16, t + 1.4); g.gain.setTargetAtTime(0, t + 3, 0.9);
      for (const [hz, q] of [[700, 7], [1150, 9], [2700, 10]]) {     // the vowel "ah"
        const f = c.createBiquadFilter(); f.type = 'bandpass'; f.frequency.value = hz; f.Q.value = q;
        o.connect(f).connect(g);
      }
      g.connect(this.master); g.connect(this.wet);
      o.start(t); o.stop(t + 8);
    }
  }
}

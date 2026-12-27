// The circuit in 3-D: every neuron the model uses, drawn from its traced
// skeleton, lit by the numbers the model computed for the current mark.
//
// What is measured: every shape and position. What is computed: how brightly
// each neuron lights. What is only presentation: the speed at which a pulse
// runs along a neuron, slowed down so that it can be seen.

export const KIND = { PN: 0, KC: 1, MBON: 2, DAN: 3, APL: 4 };

export function parseBrain3d(buf) {
  const dv = new DataView(buf);
  if (dv.getUint32(0, true) !== 0x44334246) throw new Error('bad brain3d file');
  const nN = dv.getUint32(4, true), nL = dv.getUint32(8, true), nP = dv.getUint32(12, true);
  let o = 16;
  const u8 = n => { const a = new Uint8Array(buf.slice(o, o + n)); o += n; return a; };
  const u16 = n => { const a = new Uint16Array(buf.slice(o, o + n * 2)); o += n * 2; return a; };
  const kind = u8(nN), index = u16(nN), soma = u16(nN * 3), lineNeuron = u16(nL), lineLen = u16(nL);
  const xyz = new Float32Array(nP * 3);
  for (let a = 0; a < 3; a++) {
    const low = u8(nP), high = u8(nP);
    for (let l = 0, p = 0; l < nL; l++)
      for (let i = 0, v = 0; i < lineLen[l]; i++, p++) {
        const z = low[p] | (high[p] << 8);
        v += z & 1 ? -((z + 1) >> 1) : z >> 1;
        xyz[p * 3 + a] = v;
      }
  }
  return { nN, nL, nP, kind, index, soma, lineNeuron, lineLen, xyz, path: u8(nP) };
}

const VERT = `#version 300 es
precision highp float;
layout(location=0) in vec3 pos;
layout(location=1) in float path;
layout(location=2) in vec2 who;            // neuron id, kind
uniform mat4 mvp;
uniform sampler2D state;                   // per neuron: colour, activity
uniform float front[5], hold[5], dim[5];
uniform vec3 base[5];
uniform float point, scale, gain;
out vec3 col;
void main() {
  int id = int(who.x), k = int(who.y);
  vec4 st = texelFetch(state, ivec2(id & 1023, id >> 10), 0);
  gl_Position = mvp * vec4(pos, 1.0);
  float near = clamp(1.7 - gl_Position.w * 0.45, 0.3, 1.25);
  float d = (path - front[k]) / 0.07;
  float glow = st.a * (exp(-d * d) * 1.5 + smoothstep(0.04, -0.04, path - front[k]) * hold[k]);
  col = (base[k] * dim[k] + st.rgb * glow * (point > 0.5 ? 2.2 : gain)) * near;
  if (point > 0.5) gl_PointSize = scale * (1.6 + 5.0 * min(glow, 1.0));
}`;
const FRAG = `#version 300 es
precision highp float;
in vec3 col; uniform float point; out vec4 o;
void main() {
  float a = 1.0;
  if (point > 0.5) a = smoothstep(0.5, 0.1, length(gl_PointCoord - 0.5));
  o = vec4(col * a, 1.0);
}`;
const QUAD = `#version 300 es
out vec2 uv; void main() { uv = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(uv * 2.0 - 1.0, 0, 1); }`;
const BLUR = `#version 300 es
precision highp float; in vec2 uv; uniform sampler2D src; uniform vec2 dir; out vec4 o;
void main() {
  vec3 c = texture(src, uv).rgb * 0.227;
  c += (texture(src, uv + dir * 1.385).rgb + texture(src, uv - dir * 1.385).rgb) * 0.316;
  c += (texture(src, uv + dir * 3.231).rgb + texture(src, uv - dir * 3.231).rgb) * 0.070;
  o = vec4(c, 1);
}`;
const MIX = `#version 300 es
precision highp float; in vec2 uv; uniform sampler2D a, b; out vec4 o;
void main() {
  vec3 c = texture(a, uv).rgb + texture(b, uv).rgb * 0.9;
  vec2 q = uv - 0.5;
  c = 1.0 - exp(-c * 1.5);
  o = vec4(c + vec3(0.024, 0.027, 0.038) * (1.0 - dot(q, q) * 1.6), 1);
}`;

const BASE = [[0.16, 0.36, 1.0], [0.95, 0.16, 0.48], [0.10, 0.85, 0.75], [1.0, 0.58, 0.12], [0.6, 0.6, 0.65]];

export class Brain3D {
  constructor(canvas, geo, meta) {
    this.cv = canvas; this.geo = geo; this.meta = meta;
    const gl = this.gl = canvas.getContext('webgl2', { antialias: false, alpha: false, powerPreference: 'high-performance' });
    if (!gl) throw new Error('this browser has no WebGL 2');
    this.hdr = !!gl.getExtension('EXT_color_buffer_float') || !!gl.getExtension('EXT_color_buffer_half_float');
    this.maxDpr = 1.75; this.gain = 0.2; this.yaw = 0.35; this.pitch = 0.12; this.dist = 2.5; this.spin = 0; this.auto = true;
    this.front = new Float32Array(5).fill(-1);
    this.hold = new Float32Array(5).fill(0.5);
    this.dim = new Float32Array([0.05, 0.016, 0.07, 0.022, 0.06]);
    this.shown = [true, true, true, true, true];
    const program = (v, f) => {
      const p = gl.createProgram();
      for (const [t, s] of [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]]) {
        const sh = gl.createShader(t); gl.shaderSource(sh, s); gl.compileShader(sh);
        if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
        gl.attachShader(p, sh);
      }
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
      return { p, u: n => gl.getUniformLocation(p, n) };
    };
    this.pLine = program(VERT, FRAG); this.pBlur = program(QUAD, BLUR); this.pMix = program(QUAD, MIX);
    this.upload();
    this.state = new Float32Array(1024 * Math.ceil(geo.nN / 1024) * 4);
    this.tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    this.pointer();
    this.resize();
  }

  // model units: the frame is centred on this mushroom body, 1 unit = 100 um
  place(x, y, z) { const c = this.centre; return [(x - c[0]) / 1000, -(y - c[1]) / 1000, -(z - c[2]) / 1000]; }

  upload() {
    const gl = this.gl, G = this.geo, M = this.meta;
    this.centre = [0, 1, 2].map(a => (M.calyx[a] + M.lobes[a] + M.pnSoma[a]) / 3);
    this.centre[0] -= 330;                    // leave room for the fibres that cross the midline
    const n = G.nP + G.nN, f = new Float32Array(n * 6), idx = [];
    const put = (i, x, y, z, s, id) => {
      const q = this.place(x, y, z), k = i * 6;
      f[k] = q[0]; f[k + 1] = q[1]; f[k + 2] = q[2]; f[k + 3] = s; f[k + 4] = id; f[k + 5] = G.kind[id];
    };
    const perKind = [[], [], [], [], []];
    for (let l = 0, p = 0; l < G.nL; l++) {
      const id = G.lineNeuron[l], out = perKind[G.kind[id]];
      for (let i = 0; i < G.lineLen[l]; i++, p++) {
        put(p, G.xyz[p * 3], G.xyz[p * 3 + 1], G.xyz[p * 3 + 2], G.path[p] / 255, id);
        if (i) out.push(p - 1, p);
      }
    }
    for (let i = 0; i < G.nN; i++) put(G.nP + i, G.soma[i * 3], G.soma[i * 3 + 1], G.soma[i * 3 + 2], 0.1, i);
    this.range = perKind.map(a => { const r = [idx.length, a.length]; for (const v of a) idx.push(v); return r; });
    this.vao = gl.createVertexArray(); gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, f, gl.STATIC_DRAW);
    [[3, 0], [1, 12], [2, 16]].forEach(([size, off], i) => {
      gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, size, gl.FLOAT, false, 24, off);
    });
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(idx), gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    this.somaRange = [];                      // neurons are stored kind by kind
    for (let k = 0; k < 5; k++) this.somaRange.push([G.kind.indexOf(k), G.kind.filter(v => v === k).length]);
  }

  pointer() {
    const cv = this.cv; let at = null;
    cv.addEventListener('pointerdown', e => { at = [e.clientX, e.clientY]; this.auto = false; cv.setPointerCapture(e.pointerId); });
    cv.addEventListener('pointermove', e => {
      if (!at) return;
      this.yaw += (e.clientX - at[0]) * 0.007;
      this.pitch = Math.max(-1.4, Math.min(1.4, this.pitch + (e.clientY - at[1]) * 0.007));
      at = [e.clientX, e.clientY];
    });
    for (const t of ['pointerup', 'pointercancel']) cv.addEventListener(t, () => { at = null; });
    cv.addEventListener('keydown', e => {
      const d = { ArrowLeft: [-.12, 0], ArrowRight: [.12, 0], ArrowUp: [0, -.12], ArrowDown: [0, .12] }[e.key];
      if (!d) return;
      e.preventDefault(); this.auto = false; this.yaw += d[0];
      this.pitch = Math.max(-1.4, Math.min(1.4, this.pitch + d[1]));
    });
  }

  resize() {
    const gl = this.gl, dpr = Math.min(this.maxDpr, devicePixelRatio || 1);
    const w = Math.max(2, Math.round(this.cv.clientWidth * dpr)), h = Math.max(2, Math.round(this.cv.clientHeight * dpr));
    if (this.w === w && this.h === h) return;
    this.cv.width = this.w = w; this.cv.height = this.h = h; this.dpr = dpr;
    for (const t of this.targets || []) { gl.deleteTexture(t.tex); gl.deleteFramebuffer(t.fb); }
    const target = (w, h) => {
      const tex = gl.createTexture(), fb = gl.createFramebuffer();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      if (this.hdr) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
      else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, p, gl.CLAMP_TO_EDGE);
      for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.LINEAR);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      return { tex, fb, w, h };
    };
    const q = v => Math.max(1, v >> 2);
    this.targets = [target(w, h), target(q(w), q(h)), target(q(w), q(h))];
  }

  /** fn(kind, index) -> [r, g, b, activity 0..1] */
  setState(fn) {
    const G = this.geo, s = this.state;
    for (let i = 0; i < G.nN; i++) s.set(fn(G.kind[i], G.index[i]), i * 4);
    this.dirty = true;
  }

  matrix() {
    const cy = Math.cos(this.yaw + this.spin), sy = Math.sin(this.yaw + this.spin);
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const asp = this.w / this.h, f = 1.9 * Math.min(1, asp / 1.15), n = 0.05, r = 20;
    const R = [[cy, 0, sy], [sp * sy, cp, -sp * cy], [-cp * sy, sp, cp * cy]];
    const A = (r + n) / (n - r), B = 2 * r * n / (n - r), m = new Float32Array(16);
    for (let c = 0; c < 3; c++) {
      m[c * 4] = R[0][c] * f / asp; m[c * 4 + 1] = R[1][c] * f; m[c * 4 + 2] = R[2][c] * A; m[c * 4 + 3] = -R[2][c];
    }
    m[14] = -this.dist * A + B; m[15] = this.dist;
    return m;
  }

  /** where a landmark falls on the canvas, in CSS pixels */
  project(p) {
    const m = this.m, q = this.place(...p);
    const v = [0, 1, 3].map(i => m[i] * q[0] + m[i + 4] * q[1] + m[i + 8] * q[2] + m[i + 12]);
    return [(v[0] / v[2] + 1) / 2 * this.cv.clientWidth, (1 - v[1] / v[2]) / 2 * this.cv.clientHeight];
  }

  draw(dt) {
    const gl = this.gl, T = this.targets;
    if (this.auto) { this.clock = (this.clock || 0) + dt; this.spin = 0.75 * Math.sin(this.clock * 0.16); }
    this.m = this.matrix();
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    if (this.dirty) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 1024, this.state.length / 4096, 0, gl.RGBA, gl.FLOAT, this.state);
      this.dirty = false;
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, T[0].fb);
    gl.viewport(0, 0, T[0].w, T[0].h);
    gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
    const L = this.pLine;
    gl.useProgram(L.p); gl.bindVertexArray(this.vao);
    gl.uniformMatrix4fv(L.u('mvp'), false, this.m);
    gl.uniform1i(L.u('state'), 0);
    gl.uniform1fv(L.u('front'), this.front); gl.uniform1fv(L.u('hold'), this.hold); gl.uniform1fv(L.u('dim'), this.dim);
    gl.uniform3fv(L.u('base'), BASE.flat()); gl.uniform1f(L.u('scale'), this.dpr); gl.uniform1f(L.u('gain'), this.gain);
    for (const pt of [0, 1]) {
      gl.uniform1f(L.u('point'), pt);
      for (let k = 0; k < 5; k++) {
        if (!this.shown[k]) continue;
        if (pt) gl.drawArrays(gl.POINTS, this.geo.nP + this.somaRange[k][0], this.somaRange[k][1]);
        else gl.drawElements(gl.LINES, this.range[k][1], gl.UNSIGNED_INT, this.range[k][0] * 4);
      }
    }
    gl.disable(gl.BLEND);
    const pass = (P, dst, src, dir) => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, dst ? dst.fb : null);
      gl.viewport(0, 0, dst ? dst.w : this.w, dst ? dst.h : this.h);
      gl.useProgram(P.p); gl.bindTexture(gl.TEXTURE_2D, src.tex);
      if (dir) gl.uniform2f(P.u('dir'), dir[0], dir[1]);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    };
    const b = T[1];
    pass(this.pBlur, T[1], T[0], [1 / b.w, 0]); pass(this.pBlur, T[2], T[1], [0, 1 / b.h]);
    pass(this.pBlur, T[1], T[2], [2.2 / b.w, 0]); pass(this.pBlur, T[2], T[1], [0, 2.2 / b.h]);
    gl.useProgram(this.pMix.p);
    gl.uniform1i(this.pMix.u('a'), 0); gl.uniform1i(this.pMix.u('b'), 1);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, T[2].tex); gl.activeTexture(gl.TEXTURE0);
    pass(this.pMix, null, T[0]);
    gl.bindVertexArray(null);
  }
}

/* Tiny letter brain - a character level transformer written from scratch.
 * No libraries. Runs in a Web Worker or on the main thread.
 * Works in four places: main page, worker, node (for tests).
 */
(function (root) {
  'use strict';

  var DEFAULTS = {
    ctx: 32,
    d: 64,
    layers: 2,
    heads: 4,
    mlp: 192,
    batch: 6,
    lr: 3e-3,
    clip: 1.0,
    warmup: 30
  };

  // If WebGPU is this many times slower than the CPU, use the CPU.
  // Every matrix multiply has to hand its result back to this program.
  var GPU_SPEED_RATIO = 1.5;

  // ---------------------------------------------------------------- helpers

  function gauss() {
    var u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  // -------------------------------------------------------------- tokenizer

  function makeTokenizer(text) {
    var chars = Array.from(text);
    var seen = new Set();
    for (var i = 0; i < chars.length; i++) seen.add(chars[i]);
    var vocab = Array.from(seen).sort();
    var stoi = new Map();
    for (var j = 0; j < vocab.length; j++) stoi.set(vocab[j], j);
    var ids = new Int32Array(chars.length);
    for (var k = 0; k < chars.length; k++) ids[k] = stoi.get(chars[k]);
    return {
      chars: vocab,
      stoi: stoi,
      ids: ids,
      V: vocab.length,
      len: ids.length,
      text: text
    };
  }

  // ------------------------------------------------------------------ model

  function createModel(V, cfgIn) {
    V = Math.max(1, V | 0);
    var cfg = Object.assign({}, DEFAULTS, cfgIn || {});
    var d = cfg.d, nl = cfg.layers, H = cfg.heads, hd = d / H, ctx = cfg.ctx, mlp = cfg.mlp;
    var m = {
      cfg: cfg, V: V, d: d, ctx: ctx, layers: nl, heads: H, hd: hd, mlp: mlp,
      params: []
    };

    function param(name, size, std) {
      var a = new Float32Array(size);
      if (std > 0) for (var i = 0; i < size; i++) a[i] = gauss() * std;
      a.name = name;
      a.g = new Float32Array(size);
      a.m = new Float32Array(size);
      a.v = new Float32Array(size);
      m.params.push(a);
      return a;
    }

    m.wte = param('wte', V * d, 0.02);
    m.wpe = param('wpe', ctx * d, 0.02);
    var resid = 0.02 / Math.sqrt(2 * nl);
    m.L = [];
    for (var i = 0; i < nl; i++) {
      var tag = 'L' + i + '.';
      m.L.push({
        g1: param(tag + 'g1', d, 0), b1: param(tag + 'b1', d, 0),
        wq: param(tag + 'wq', d * d, 0.02),
        wk: param(tag + 'wk', d * d, 0.02),
        wv: param(tag + 'wv', d * d, 0.02),
        wo: param(tag + 'wo', d * d, resid),
        g2: param(tag + 'g2', d, 0), b2: param(tag + 'b2', d, 0),
        w1: param(tag + 'w1', d * mlp, 0.02),
        w2: param(tag + 'w2', mlp * d, resid)
      });
    }
    m.gf = param('gf', d, 0);
    m.bf = param('bf', d, 0);
    m.whead = param('whead', d * V, 0.02);

    // Layer norm scale starts at one.
    for (var p = 0; p < m.params.length; p++) {
      var nm = m.params[p].name;
      if (nm === 'gf' || nm === 'bf' || /\.(g1|b1|g2|b2)$/.test(nm)) m.params[p].fill(1);
      if (/\.(b1|b2)$/.test(nm) || nm === 'bf') m.params[p].fill(0);
    }
    m.count = countParams(m);
    return m;
  }

  function countParams(model) {
    var n = 0;
    for (var i = 0; i < model.params.length; i++) n += model.params[i].length;
    return n;
  }

  function serialize(model) {
    var n = model.count, out = new Float32Array(n), at = 0;
    for (var i = 0; i < model.params.length; i++) {
      out.set(model.params[i], at);
      at += model.params[i].length;
    }
    return out;
  }

  function deserialize(model, data) {
    if (!data || data.length !== model.count) return false;
    var at = 0;
    for (var i = 0; i < model.params.length; i++) {
      model.params[i].set(data.subarray(at, at + model.params[i].length));
      at += model.params[i].length;
    }
    return true;
  }

  // ------------------------------------------------------------ cpu matrix

  // C (M x N) = op(A) (M x K) * op(B) (K x N), per group.
  function gemmCPU(A, ao, B, bo, C, co, M, K, N, ta, tb, acc) {
    if (!acc) {
      for (var z = 0; z < M * N; z++) C[co + z] = 0;
    }
    var m, k, n, s;
    if (!ta && !tb) {
      for (m = 0; m < M; m++) {
        var cr = co + m * N, ar = ao + m * K;
        for (k = 0; k < K; k++) {
          var a = A[ar + k];
          var br = bo + k * N;
          for (n = 0; n < N; n++) C[cr + n] += a * B[br + n];
        }
      }
    } else if (!ta && tb) {
      for (m = 0; m < M; m++) {
        var ar2 = ao + m * K, cr2 = co + m * N;
        for (n = 0; n < N; n++) {
          var br2 = bo + n * K;
          s = 0;
          for (k = 0; k < K; k++) s += A[ar2 + k] * B[br2 + k];
          C[cr2 + n] += s;
        }
      }
    } else if (ta && !tb) {
      for (k = 0; k < K; k++) {
        var br3 = bo + k * N, arow = ao + k * M;
        for (m = 0; m < M; m++) {
          var av = A[arow + m];
          var cr3 = co + m * N;
          for (n = 0; n < N; n++) C[cr3 + n] += av * B[br3 + n];
        }
      }
    } else {
      for (m = 0; m < M; m++) {
        for (n = 0; n < N; n++) {
          s = 0;
          var ap0 = ao + m, bp0 = bo + n * K;
          for (k = 0; k < K; k++) s += A[ap0 + k * M] * B[bp0 + k];
          C[co + m * N + n] += s;
        }
      }
    }
  }

  var cpuEngine = {
    kind: 'cpu',
    gemm: function (A, ao, B, bo, C, co, M, K, N, ta, tb, acc, groups) {
      groups = groups || 1;
      if (M <= 0 || N <= 0 || K <= 0) return Promise.resolve();
      for (var g = 0; g < groups; g++) {
        gemmCPU(A, ao + g * M * K, B, bo + g * K * N, C, co + g * M * N,
          M, K, N, ta, tb, acc);
      }
      return Promise.resolve();
    }
  };

  // ------------------------------------------------------------ webgpu path

  var WGSL = [
    'struct Params { a: vec4<u32>, b: vec4<u32> };',
    '@group(0) @binding(0) var<storage, read> Ab: array<f32>;',
    '@group(0) @binding(1) var<storage, read> Bb: array<f32>;',
    '@group(0) @binding(2) var<storage, read_write> Cb: array<f32>;',
    '@group(0) @binding(3) var<uniform> P: Params;',
    '',
    '@compute @workgroup_size(8, 8, 1)',
    'fn main(@builtin(global_invocation_id) gid: vec3<u32>) {',
    '  let K = P.a.x;',
    '  let M = P.a.y;',
    '  let N = P.a.z;',
    '  let G = P.a.w;',
    '  let ta = P.b.x;',
    '  let tb = P.b.y;',
    '  let acc0 = P.b.z;',
    '  let n = gid.x;',
    '  let m = gid.y;',
    '  let g = gid.z;',
    '  if (m >= M || n >= N || g >= G) { return; }',
    '  let aBase = g * M * K;',
    '  let bBase = g * K * N;',
    '  var sum: f32 = 0.0;',
    '  for (var k: u32 = 0u; k < K; k = k + 1u) {',
    '    var av: f32;',
    '    var bv: f32;',
    '    if (ta == 1u) { av = Ab[aBase + k * M + m]; } else { av = Ab[aBase + m * K + k]; }',
    '    if (tb == 1u) { bv = Bb[bBase + n * K + k]; } else { bv = Bb[bBase + k * N + n]; }',
    '    sum = sum + av * bv;',
    '  }',
    '  let ci = g * M * N + m * N + n;',
    '  if (acc0 == 1u) { Cb[ci] = Cb[ci] + sum; } else { Cb[ci] = sum; }',
    '}'
  ].join('\n');

  function makeGPUEngine(device) {
    var module = device.createShaderModule({ code: WGSL });
    var pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: module, entryPoint: 'main' }
    });
    var layout = pipeline.getBindGroupLayout(0);
    var uniformBuf = device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    });
    var storageCache = new Map();
    var mapCache = new Map();
    var uniforms = new Uint32Array(8);

    // One buffer per role, so two inputs of the same size never share memory.
    function storage(role, size) {
      var key = role + ':' + size;
      var b = storageCache.get(key);
      if (!b) {
        b = device.createBuffer({
          size: size,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
        });
        storageCache.set(key, b);
      }
      return b;
    }
    function mappable(size) {
      var b = mapCache.get(size);
      if (!b) {
        b = device.createBuffer({
          size: size,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
        });
        mapCache.set(size, b);
      }
      return b;
    }

    return {
      kind: 'webgpu',
      gemm: async function (A, ao, B, bo, C, co, M, K, N, ta, tb, acc, groups) {
        groups = groups || 1;
        if (M <= 0 || N <= 0 || K <= 0) return;
        var aLen = groups * M * K, bLen = groups * K * N, cLen = groups * M * N;
        var ab = storage('a', aLen * 4), bb = storage('b', bLen * 4), cb = storage('c', cLen * 4);
        var rb = mappable(cLen * 4);
        device.queue.writeBuffer(ab, 0, A, ao, aLen);
        device.queue.writeBuffer(bb, 0, B, bo, bLen);
        uniforms[0] = K; uniforms[1] = M; uniforms[2] = N; uniforms[3] = groups;
        uniforms[4] = ta ? 1 : 0; uniforms[5] = tb ? 1 : 0; uniforms[6] = acc ? 1 : 0;
        device.queue.writeBuffer(uniformBuf, 0, uniforms);

        var enc = device.createCommandEncoder();
        var pass = enc.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, device.createBindGroup({
          layout: layout,
          entries: [
            { binding: 0, resource: { buffer: ab } },
            { binding: 1, resource: { buffer: bb } },
            { binding: 2, resource: { buffer: cb } },
            { binding: 3, resource: { buffer: uniformBuf } }
          ]
        }));
        pass.dispatchWorkgroups(Math.ceil(N / 8), Math.ceil(M / 8), groups);
        pass.end();
        enc.copyBufferToBuffer(cb, 0, rb, 0, cLen * 4);
        device.queue.submit([enc.finish()]);

        await rb.mapAsync(GPUMapMode.READ);
        var view = new Float32Array(rb.getMappedRange()).slice(0);
        rb.unmap();
        C.set(view, co);
      }
    };
  }

  function nowMs() {
    if (typeof performance !== 'undefined' && performance.now) return performance.now();
    return Date.now();
  }

  // Time a few matrix multiplies of a realistic size on one engine.
  async function benchEngine(eng) {
    var R = 192, K = 64, N = 64;
    var A = new Float32Array(R * K), B = new Float32Array(K * N), C = new Float32Array(R * N);
    var i;
    for (i = 0; i < A.length; i++) A[i] = (i % 7) * 0.05;
    for (i = 0; i < B.length; i++) B[i] = (i % 5) * 0.04;
    await eng.gemm(A, 0, B, 0, C, 0, R, K, N, false, false, false);
    var t0 = nowMs();
    for (i = 0; i < 6; i++) await eng.gemm(A, 0, B, 0, C, 0, R, K, N, false, false, false);
    return (nowMs() - t0) / 6;
  }

  async function detectEngine(verbose) {
    var nav = root.navigator;
    if (!nav || !nav.gpu) {
      return { engine: cpuEngine, kind: 'cpu', gpu: false, reason: 'This browser has no WebGPU' };
    }
    var device;
    try {
      var adapter = await nav.gpu.requestAdapter();
      if (!adapter) return { engine: cpuEngine, kind: 'cpu', gpu: false, reason: 'WebGPU found no graphics adapter' };
      device = await adapter.requestDevice();
      var gpu = makeGPUEngine(device);

      // Self test against the CPU path, so a broken driver falls back safely.
      var A = new Float32Array([0.5, -1, 2, 0.25, 3, -0.5, 1.5, 0.75, -2, 1, 0.3, 0.9]);
      var B = new Float32Array([1, 0.5, -1, 0.25, 2, -0.5, 0.75, 1.5, 0.1, -2, 1, 3]);
      for (var t = 0; t < 2; t++) {
        var expect = new Float32Array(12);
        gemmCPU(A, 0, B, 0, expect, 0, 3, 4, 3, t === 1, false, false);
        var got = new Float32Array(12);
        await gpu.gemm(A, 0, B, 0, got, 0, 3, 4, 3, t === 1, false, false);
        var worst = 0;
        for (var i = 0; i < 12; i++) worst = Math.max(worst, Math.abs(expect[i] - got[i]));
        if (!isFinite(worst) || worst > 1e-3) {
          return { engine: cpuEngine, kind: 'cpu', gpu: false, reason: 'WebGPU gave wrong numbers, so the page uses the CPU' };
        }
      }
      device.lost.then(function (info) {
        if (verbose) console.warn('WebGPU device lost: ' + (info && info.reason));
      });

      // WebGPU is real, but a tiny model can be slower there: every matrix
      // multiply has to hand its result back to this program. Measure both.
      var gpuMs = await benchEngine(gpu);
      var cpuMs = await benchEngine(cpuEngine);
      if (gpuMs > cpuMs * GPU_SPEED_RATIO) {
        if (verbose) console.info('WebGPU: ' + gpuMs.toFixed(1) + ' ms per multiply, CPU: ' + cpuMs.toFixed(1));
        return {
          engine: cpuEngine, kind: 'cpu', gpu: true,
          reason: 'WebGPU is here, but the CPU is faster for a model this small'
        };
      }
      return { engine: gpu, kind: 'webgpu', gpu: true, reason: 'WebGPU is on' };
    } catch (e) {
      if (device && device.destroy) { try { device.destroy(); } catch (e2) { /* ignore */ } }
      return { engine: cpuEngine, kind: 'cpu', gpu: false, reason: 'WebGPU did not start, so the page uses the CPU' };
    }
  }

  // -------------------------------------------------------- small kernels

  function lnFwd(x, g, b, R, D, out, mean, rstd) {
    for (var r = 0; r < R; r++) {
      var o = r * D, i, mu = 0;
      for (i = 0; i < D; i++) mu += x[o + i];
      mu /= D;
      var vs = 0;
      for (i = 0; i < D; i++) { var t = x[o + i] - mu; vs += t * t; }
      vs /= D;
      var rs = 1 / Math.sqrt(vs + 1e-5);
      mean[r] = mu; rstd[r] = rs;
      for (i = 0; i < D; i++) out[o + i] = (x[o + i] - mu) * rs * g[i] + b[i];
    }
  }

  function lnBwd(dy, x, g, mean, rstd, R, D, dx, dg, db) {
    for (var r = 0; r < R; r++) {
      var o = r * D, i, mu1 = 0, mu2 = 0, rs = rstd[r], mu = mean[r];
      for (i = 0; i < D; i++) {
        var xh = (x[o + i] - mu) * rs;
        var dyg = dy[o + i] * g[i];
        mu1 += dyg;
        mu2 += dyg * xh;
      }
      mu1 /= D; mu2 /= D;
      for (i = 0; i < D; i++) {
        var xh2 = (x[o + i] - mu) * rs;
        dx[o + i] += rs * (dy[o + i] * g[i] - mu1 - xh2 * mu2);
        dg[i] += dy[o + i] * xh2;
        db[i] += dy[o + i];
      }
    }
  }

  var GELU_C = Math.sqrt(2 / Math.PI);

  function gelu(x) {
    return 0.5 * x * (1 + Math.tanh(GELU_C * (x + 0.044715 * x * x * x)));
  }

  function geluBwd(dy, pre, out) {
    for (var i = 0; i < pre.length; i++) {
      var x = pre[i];
      var t = Math.tanh(GELU_C * (x + 0.044715 * x * x * x));
      var du = 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * GELU_C * (1 + 3 * 0.044715 * x * x);
      out[i] = dy[i] * du;
    }
  }

  function arrange(src, dst, B, T, H, hd, d) {
    for (var b = 0; b < B; b++) {
      for (var t = 0; t < T; t++) {
        for (var h = 0; h < H; h++) {
          var so = (b * T + t) * d + h * hd;
          var dd = ((b * H + h) * T + t) * hd;
          for (var i = 0; i < hd; i++) dst[dd + i] = src[so + i];
        }
      }
    }
  }

  function derange(src, dst, B, T, H, hd, d) {
    for (var b = 0; b < B; b++) {
      for (var t = 0; t < T; t++) {
        for (var h = 0; h < H; h++) {
          var so = ((b * H + h) * T + t) * hd;
          var dd = (b * T + t) * d + h * hd;
          for (var i = 0; i < hd; i++) dst[dd + i] = src[so + i];
        }
      }
    }
  }

  // ---------------------------------------------------------------- forward

  async function forward(model, eng, idx, B, T, store) {
    var d = model.d, V = model.V, H = model.heads, hd = model.hd, mlp = model.mlp;
    var R = B * T, G = B * H;
    var x = new Float32Array(R * d);
    var b, t, i, h;
    for (b = 0; b < B; b++) {
      for (t = 0; t < T; t++) {
        var row = b * T + t, to = idx[row] * d, po = t * d, o = row * d;
        for (i = 0; i < d; i++) x[o + i] = model.wte[to + i] + model.wpe[po + i];
      }
    }

    store.layers = [];
    for (var li = 0; li < model.layers; li++) {
      var p = model.L[li];
      var S = { x: x };

      var n1 = new Float32Array(R * d), mu1 = new Float32Array(R), rs1 = new Float32Array(R);
      lnFwd(x, p.g1, p.b1, R, d, n1, mu1, rs1);
      S.n1 = n1; S.mu1 = mu1; S.rs1 = rs1;

      var q = new Float32Array(R * d), k = new Float32Array(R * d), v = new Float32Array(R * d);
      await eng.gemm(n1, 0, p.wq, 0, q, 0, R, d, d, false, false, false);
      await eng.gemm(n1, 0, p.wk, 0, k, 0, R, d, d, false, false, false);
      await eng.gemm(n1, 0, p.wv, 0, v, 0, R, d, d, false, false, false);

      var qa = new Float32Array(G * T * hd), ka = new Float32Array(G * T * hd), va = new Float32Array(G * T * hd);
      arrange(q, qa, B, T, H, hd, d);
      arrange(k, ka, B, T, H, hd, d);
      arrange(v, va, B, T, H, hd, d);
      S.qa = qa; S.ka = ka; S.va = va;

      var probs = new Float32Array(G * T * T);
      await eng.gemm(qa, 0, ka, 0, probs, 0, T, hd, T, false, true, false, G);

      var scale = 1 / Math.sqrt(hd);
      for (var g = 0; g < G; g++) {
        for (var r = 0; r < T; r++) {
          var off = (g * T + r) * T, mx = -1e30, j;
          for (j = 0; j <= r; j++) {
            var sv = probs[off + j] * scale;
            probs[off + j] = sv;
            if (sv > mx) mx = sv;
          }
          var sum = 0;
          for (j = 0; j <= r; j++) {
            var e = Math.exp(probs[off + j] - mx);
            probs[off + j] = e;
            sum += e;
          }
          var inv = 1 / sum;
          for (j = 0; j <= r; j++) probs[off + j] *= inv;
          for (j = r + 1; j < T; j++) probs[off + j] = 0;
        }
      }
      S.probs = probs;
      S.scale = scale;

      var oa = new Float32Array(G * T * hd);
      await eng.gemm(probs, 0, va, 0, oa, 0, T, T, hd, false, false, false, G);

      var o = new Float32Array(R * d);
      derange(oa, o, B, T, H, hd, d);
      S.o = o;

      var op = new Float32Array(R * d);
      await eng.gemm(o, 0, p.wo, 0, op, 0, R, d, d, false, false, false);

      var x2 = new Float32Array(R * d);
      for (i = 0; i < R * d; i++) x2[i] = x[i] + op[i];

      var n2 = new Float32Array(R * d), mu2 = new Float32Array(R), rs2 = new Float32Array(R);
      lnFwd(x2, p.g2, p.b2, R, d, n2, mu2, rs2);

      var hp = new Float32Array(R * mlp);
      await eng.gemm(n2, 0, p.w1, 0, hp, 0, R, d, mlp, false, false, false);

      var hh = new Float32Array(R * mlp);
      for (i = 0; i < R * mlp; i++) hh[i] = gelu(hp[i]);

      var mp = new Float32Array(R * d);
      await eng.gemm(hh, 0, p.w2, 0, mp, 0, R, mlp, d, false, false, false);

      var x3 = new Float32Array(R * d);
      for (i = 0; i < R * d; i++) x3[i] = x2[i] + mp[i];

      S.x2 = x2; S.mu2 = mu2; S.rs2 = rs2;
      S.n2 = n2; S.hp = hp; S.hh = hh; S.p = p;
      store.layers.push(S);
      x = x3;
    }

    var nf = new Float32Array(R * d), muf = new Float32Array(R), rsf = new Float32Array(R);
    lnFwd(x, model.gf, model.bf, R, d, nf, muf, rsf);

    var logits = new Float32Array(R * V);
    await eng.gemm(nf, 0, model.whead, 0, logits, 0, R, d, V, false, false, false);

    store.x = x; store.nf = nf; store.muf = muf; store.rsf = rsf;
    store.logits = logits; store.R = R; store.B = B; store.T = T; store.G = G;
    return store;
  }

  // ------------------------------------------------------- train step

  async function trainStep(model, eng, idx, tgt) {
    var d = model.d, V = model.V, H = model.heads, hd = model.hd, mlp = model.mlp;
    var T = model.cfg.ctx, B = idx.length / T, R = idx.length, G = B * H;
    var i, r;

    for (i = 0; i < model.params.length; i++) model.params[i].g.fill(0);

    var store = await forward(model, eng, idx, B, T, {});
    var probs = new Float32Array(R * V);
    var loss = 0;
    for (r = 0; r < R; r++) {
      var off = r * V, mx = -1e30, j;
      for (j = 0; j < V; j++) { var lv = store.logits[off + j]; if (lv > mx) mx = lv; }
      var sum = 0;
      for (j = 0; j < V; j++) {
        var e = Math.exp(store.logits[off + j] - mx);
        probs[off + j] = e;
        sum += e;
      }
      var inv = 1 / sum;
      for (j = 0; j < V; j++) probs[off + j] *= inv;
      loss -= Math.log(Math.max(probs[off + tgt[r]], 1e-9));
    }
    loss /= R;

    var dl = new Float32Array(R * V);
    for (r = 0; r < R; r++) {
      var o2 = r * V;
      for (var vj = 0; vj < V; vj++) dl[o2 + vj] = probs[o2 + vj] / R;
      dl[o2 + tgt[r]] -= 1 / R;
    }

    // head and final layer norm
    await eng.gemm(store.nf, 0, dl, 0, model.whead.g, 0, d, R, V, true, false, false);
    var dnf = new Float32Array(R * d);
    await eng.gemm(dl, 0, model.whead, 0, dnf, 0, R, V, d, false, true, false);
    var dxOut = new Float32Array(R * d);
    lnBwd(dnf, store.x, model.gf, store.muf, store.rsf, R, d, dxOut, model.gf.g, model.bf.g);

    var dxNext = dxOut;
    for (var li = model.layers - 1; li >= 0; li--) {
      var S = store.layers[li], p = S.p;

      // x3 = x2 + mlp(x2)
      var dx2 = dxNext.slice(), dmp = dxNext;
      var dh = new Float32Array(R * mlp);
      await eng.gemm(dmp, 0, p.w2, 0, dh, 0, R, d, mlp, false, true, false);
      await eng.gemm(S.hh, 0, dmp, 0, p.w2.g, 0, mlp, R, d, true, false, false);

      var dhp = new Float32Array(R * mlp);
      geluBwd(dh, S.hp, dhp);

      var dn2 = new Float32Array(R * d);
      await eng.gemm(dhp, 0, p.w1, 0, dn2, 0, R, mlp, d, false, true, false);
      await eng.gemm(S.n2, 0, dhp, 0, p.w1.g, 0, d, R, mlp, true, false, false);

      var dx2b = new Float32Array(R * d);
      lnBwd(dn2, S.x2, p.g2, S.mu2, S.rs2, R, d, dx2b, p.g2.g, p.b2.g);
      for (i = 0; i < R * d; i++) dx2[i] += dx2b[i];

      // x2 = x + attn(x)
      var dxIn = dx2.slice(), dop = dx2;
      await eng.gemm(S.o, 0, dop, 0, p.wo.g, 0, d, R, d, true, false, false);
      var dov = new Float32Array(R * d);
      await eng.gemm(dop, 0, p.wo, 0, dov, 0, R, d, d, false, true, false);

      var doa = new Float32Array(G * T * hd);
      arrange(dov, doa, B, T, H, hd, d);

      var dattn = new Float32Array(G * T * T);
      await eng.gemm(doa, 0, S.va, 0, dattn, 0, T, hd, T, false, true, false, G);

      var dva = new Float32Array(G * T * hd);
      await eng.gemm(S.probs, 0, doa, 0, dva, 0, T, T, hd, true, false, false, G);

      // softmax backward (with the attention scale folded in)
      for (var g2 = 0; g2 < G; g2++) {
        for (var rr = 0; rr < T; rr++) {
          var oo = (g2 * T + rr) * T, ss = 0, jj;
          for (jj = 0; jj <= rr; jj++) ss += S.probs[oo + jj] * dattn[oo + jj];
          for (jj = 0; jj <= rr; jj++) dattn[oo + jj] = S.scale * S.probs[oo + jj] * (dattn[oo + jj] - ss);
          for (jj = rr + 1; jj < T; jj++) dattn[oo + jj] = 0;
        }
      }

      var dqa = new Float32Array(G * T * hd), dka = new Float32Array(G * T * hd);
      await eng.gemm(dattn, 0, S.ka, 0, dqa, 0, T, T, hd, false, false, false, G);
      await eng.gemm(dattn, 0, S.qa, 0, dka, 0, T, T, hd, true, false, false, G);

      var dq = new Float32Array(R * d), dk = new Float32Array(R * d), dv = new Float32Array(R * d);
      derange(dqa, dq, B, T, H, hd, d);
      derange(dka, dk, B, T, H, hd, d);
      derange(dva, dv, B, T, H, hd, d);

      await eng.gemm(S.n1, 0, dq, 0, p.wq.g, 0, d, R, d, true, false, false);
      await eng.gemm(S.n1, 0, dk, 0, p.wk.g, 0, d, R, d, true, false, false);
      await eng.gemm(S.n1, 0, dv, 0, p.wv.g, 0, d, R, d, true, false, false);

      var dn1 = new Float32Array(R * d);
      await eng.gemm(dq, 0, p.wq, 0, dn1, 0, R, d, d, false, true, false);
      await eng.gemm(dk, 0, p.wk, 0, dn1, 0, R, d, d, false, true, true);
      await eng.gemm(dv, 0, p.wv, 0, dn1, 0, R, d, d, false, true, true);

      var dxn = new Float32Array(R * d);
      lnBwd(dn1, S.x, p.g1, S.mu1, S.rs1, R, d, dxn, p.g1.g, p.b1.g);
      for (i = 0; i < R * d; i++) dxIn[i] += dxn[i];

      dxNext = dxIn;
    }

    // embeddings
    for (var bb = 0; bb < B; bb++) {
      for (var tt = 0; tt < T; tt++) {
        var row = bb * T + tt, oo2 = row * d, tok = idx[row], po = tt * d;
        for (i = 0; i < d; i++) {
          var gv = dxNext[oo2 + i];
          model.wte.g[tok * d + i] += gv;
          model.wpe.g[po + i] += gv;
        }
      }
    }

    // gradient clipping
    var norm = 0;
    for (i = 0; i < model.params.length; i++) {
      var gg = model.params[i].g;
      for (var z = 0; z < gg.length; z++) norm += gg[z] * gg[z];
    }
    norm = Math.sqrt(norm);
    var lim = model.cfg.clip;
    if (norm > lim) {
      var f = lim / (norm + 1e-6);
      for (i = 0; i < model.params.length; i++) {
        var gz = model.params[i].g;
        for (var y = 0; y < gz.length; y++) gz[y] *= f;
      }
    }
    return loss;
  }

  function adam(model, lr, step) {
    var b1 = 0.9, b2 = 0.99, eps = 1e-8;
    var c1 = 1 - Math.pow(b1, step), c2 = 1 - Math.pow(b2, step);
    for (var pi = 0; pi < model.params.length; pi++) {
      var p = model.params[pi], g = p.g, mm = p.m, vv = p.v;
      for (var i = 0; i < p.length; i++) {
        var gi = g[i];
        mm[i] = b1 * mm[i] + (1 - b1) * gi;
        vv[i] = b2 * vv[i] + (1 - b2) * gi * gi;
        p[i] -= lr * (mm[i] / c1) / (Math.sqrt(vv[i] / c2) + eps);
      }
    }
  }

  function lrAt(model, step) {
    var base = model.cfg.lr;
    var warm = model.cfg.warmup;
    if (step < warm) return base * (step + 1) / warm;
    return base;
  }

  // ------------------------------------------------------------- generate

  async function generate(model, tok, eng, prompt, temp, len) {
    if (!tok || tok.V === 0) return '';
    var chars = Array.from(prompt || '');
    var ids = [];
    for (var i = 0; i < chars.length; i++) {
      var id = tok.stoi.get(chars[i]);
      if (id === undefined) continue;
      ids.push(id);
    }
    if (ids.length === 0) ids.push(0);
    var ctx = model.ctx;
    var out = [];
    for (var s = 0; s < len; s++) {
      var win = ids.slice(Math.max(0, ids.length - ctx));
      var T = win.length;
      var store = {};
      await forward(model, eng, Int32Array.from(win), 1, T, store);
      var off = (T - 1) * model.V;
      // sample from the last position
      var mx = -1e30, j;
      for (j = 0; j < model.V; j++) if (store.logits[off + j] > mx) mx = store.logits[off + j];
      var t = Math.max(0.05, temp);
      var sum = 0;
      var pr = new Float32Array(model.V);
      for (j = 0; j < model.V; j++) {
        var e = Math.exp((store.logits[off + j] - mx) / t);
        pr[j] = e;
        sum += e;
      }
      var r = Math.random() * sum, pick = model.V - 1, acc = 0;
      for (j = 0; j < model.V; j++) {
        acc += pr[j];
        if (acc >= r) { pick = j; break; }
      }
      ids.push(pick);
      out.push(tok.chars[pick]);
    }
    return out.join('');
  }

  // -------------------------------------------------------------- trainer

  function createTrainer(opts) {
    opts = opts || {};
    var cfg = Object.assign({}, DEFAULTS, opts.cfg || {});
    var yieldFn = opts.yieldFn || function () { return Promise.resolve(); };
    var onEvent = opts.onEvent || function () {};

    var tok = null, model = null, engine = null, engineKind = 'cpu', engineNote = '', engineGpu = false;
    var step = 0, lastLoss = 0, ema = 0, running = false, elapsed = 0;
    var seeds = ['the ', 'one day, ', 'pip ', 'and then, '];
    var seedAt = 0;
    var batchIdx = new Int32Array(cfg.ctx * cfg.batch);
    var batchTgt = new Int32Array(cfg.ctx * cfg.batch);

    async function ready() {
      if (!engine) {
        var r = await detectEngine(false);
        engine = r.engine;
        engineKind = r.kind;
        engineGpu = !!r.gpu;
        engineNote = r.reason;
      }
      return engineKind;
    }

    function makeBatches() {
      var n = tok.len, T = cfg.ctx, B = cfg.batch;
      for (var b = 0; b < B; b++) {
        var start = Math.floor(Math.random() * (n - T - 1));
        for (var t = 0; t < T; t++) {
          batchIdx[b * T + t] = tok.ids[start + t];
          batchTgt[b * T + t] = tok.ids[start + t + 1];
        }
      }
    }

    function info() {
      return {
        kind: engineKind,
        gpu: engineGpu,
        note: engineNote,
        V: tok ? tok.V : 0,
        params: model ? model.count : 0,
        step: step,
        loss: lastLoss,
        elapsed: elapsed
      };
    }

    async function setText(text, keepWeights) {
      stop();
      tok = makeTokenizer(text);
      var prev = model;
      model = createModel(tok.V, cfg);
      step = 0; lastLoss = 0; ema = 0; elapsed = 0;
      if (keepWeights && prev && prev.count === model.count && prev.V === model.V) {
        model = prev;
      }
      await ready();
      return info();
    }

    function stop() {
      running = false;
    }

    async function sampleNow(n, temp) {
      if (!model || tok.len < 8) return '';
      seedAt = (seedAt + 1) % seeds.length;
      return await generate(model, tok, engine, seeds[seedAt], temp || 0.85, n || 64);
    }

    async function start() {
      if (running) return;
      if (!tok || tok.len < cfg.ctx + 2) {
        onEvent({ type: 'error', text: 'Add more text first. The model needs at least ' + (cfg.ctx + 2) + ' characters.' });
        return;
      }
      await ready();
      running = true;
      onEvent({ type: 'started', info: info() });
      var lastPost = 0;

      if (step === 0) {
        var first = await sampleNow(64, 0.9);
        onEvent({ type: 'sample', text: first, step: 0, loss: 0 });
      }
      var sampleClock = performance.now();

      while (running) {
        var t0 = performance.now();
        makeBatches();
        var loss = await trainStep(model, engine, batchIdx, batchTgt);
        adam(model, lrAt(model, step), step + 1);
        step++;
        elapsed += performance.now() - t0;
        lastLoss = loss;
        ema = ema === 0 ? loss : ema * 0.9 + loss * 0.1;

        var now = performance.now();
        if (now - lastPost > 140) {
          onEvent({ type: 'progress', step: step, loss: loss, ema: ema, elapsed: elapsed });
          lastPost = now;
        }
        if (now - sampleClock > 3500) {
          sampleClock = now;
          onEvent({ type: 'progress', step: step, loss: loss, ema: ema, elapsed: elapsed });
          var txt = await sampleNow(64, 0.85);
          onEvent({ type: 'sample', text: txt, step: step, loss: ema });
        }
        await yieldFn();
      }
      onEvent({ type: 'progress', step: step, loss: lastLoss, ema: ema, elapsed: elapsed });
      onEvent({ type: 'stopped', step: step, loss: lastLoss, ema: ema, elapsed: elapsed });
    }

    return {
      ready: ready,
      setText: setText,
      start: start,
      stop: stop,
      sampleNow: sampleNow,
      info: info,
      async gen(prompt, temp, len) {
        await ready();
        if (!model || !tok) return '';
        return await generate(model, tok, engine, prompt, temp, len);
      },
      weights() {
        return model ? serialize(model) : new Float32Array(0);
      },
      async loadWeights(data, newStep, newLoss) {
        await ready();
        if (!model) return false;
        var ok = deserialize(model, data);
        if (ok) {
          step = newStep || 0;
          lastLoss = newLoss || 0;
          ema = lastLoss;
        }
        return ok;
      },
      stats() {
        return {
          step: step, loss: lastLoss, ema: ema, elapsed: elapsed,
          params: model ? model.count : 0, V: tok ? tok.V : 0,
          kind: engineKind, gpu: engineGpu, note: engineNote, running: running
        };
      }
    };
  }

  root.TINYLM = {
    DEFAULTS: DEFAULTS,
    cpuEngine: cpuEngine,
    makeTokenizer: makeTokenizer,
    createModel: createModel,
    countParams: countParams,
    serialize: serialize,
    deserialize: deserialize,
    detectEngine: detectEngine,
    trainStep: trainStep,
    forward: forward,
    adam: adam,
    lrAt: lrAt,
    generate: generate,
    createTrainer: createTrainer
  };
})(typeof globalThis !== 'undefined' ? globalThis : this);

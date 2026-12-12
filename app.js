/* Page logic: controls, chart, samples, saving. */
(function () {
  'use strict';

  var $ = function (id) { return document.getElementById(id); };
  var SAVE_KEY = 'tiny-letter-brain-v1';

  var st = { step: 0, loss: 0, ema: 0, elapsed: 0, params: 0, V: 0, kind: '', gpu: false, note: '' };
  var running = false;
  var inited = false;
  var lastInitText = '';
  var pendingTrain = false;
  var pendingLoad = null;
  var points = [];
  var samples = [];
  var genId = 0;
  var lastGenPrompt = '';
  var client = null;
  var mode = 'worker';

  // ------------------------------------------------------------ storage

  function readSave() {
    try {
      var raw = localStorage.getItem(SAVE_KEY);
      if (!raw) return null;
      var o = JSON.parse(raw);
      if (!o || typeof o.w !== 'string' || !o.w) return null;
      return o;
    } catch (e) {
      return null;
    }
  }

  function b64encode(f32) {
    var u8 = new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength);
    var s = '', chunk = 0x8000;
    for (var i = 0; i < u8.length; i += chunk) {
      s += String.fromCharCode.apply(null, u8.subarray(i, i + chunk));
    }
    return btoa(s);
  }

  function b64decode(str) {
    var bin = atob(str);
    var u8 = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return new Float32Array(u8.buffer, 0, Math.floor(u8.length / 4));
  }

  // ------------------------------------------------------------ formatting

  function fmt(n) { return (n || 0).toLocaleString('en-US'); }

  function fmtTime(ms) {
    var s = Math.floor((ms || 0) / 1000);
    var m = Math.floor(s / 60);
    s = s % 60;
    return m + ':' + (s < 10 ? '0' : '') + s;
  }

  function setHint(text, good) {
    var el = $('hint');
    el.textContent = text;
    if (good) el.classList.add('good'); else el.classList.remove('good');
  }

  function autoHint() {
    if (!inited) { setHint('Getting the model ready…'); return; }
    var l = st.ema || st.loss || 0;
    if (running) {
      var base = 'Step ' + fmt(st.step) + ', loss ' + l.toFixed(2) + ' — ';
      if (l > 3.0) setHint(base + 'guessing letters at random.');
      else if (l > 2.4) setHint(base + 'learning which letters follow which.');
      else if (l > 1.8) setHint(base + 'word shapes are showing up.', true);
      else if (l > 1.3) setHint(base + 'it is copying words from the story.', true);
      else setHint(base + 'it knows this text quite well now.', true);
      return;
    }
    if (st.step > 0) {
      var t = 'Paused at step ' + fmt(st.step) + ', loss ' + l.toFixed(2) + '. ';
      if (l > 2.4) setHint(t + 'Loss is still high, so let it train more.');
      else setHint(t + 'Press TRAIN to keep going.', true);
      return;
    }
    setHint('Press TRAIN to start.');
  }

  // ------------------------------------------------------------ chart

  function drawChart() {
    var cv = $('chart');
    var w = cv.clientWidth, h = cv.clientHeight;
    if (!w || !h) return;
    var dpr = Math.min(2, window.devicePixelRatio || 1);
    var W = Math.round(w * dpr), H = Math.round(h * dpr);
    if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
    var g = cv.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);

    var padL = 24, padR = 8, padT = 8, padB = 15;
    var pw = w - padL - padR, ph = h - padT - padB;
    var yMax = 4;
    var maxStep = Math.max(40, st.step);

    g.font = '10px ui-monospace, Menlo, monospace';
    g.textBaseline = 'middle';
    for (var y = 0; y <= 4; y++) {
      var py = padT + ph * (1 - y / yMax);
      g.strokeStyle = y === 0 ? '#d6dcea' : '#eff2f8';
      g.beginPath();
      g.moveTo(padL, py);
      g.lineTo(w - padR, py);
      g.stroke();
      g.fillStyle = '#9aa3b7';
      g.fillText(String(y), 5, py);
    }
    if (!points.length) {
      g.fillStyle = '#b6bdcc';
      g.fillText('the loss line appears here as it trains', padL + 8, padT + ph / 2);
      return;
    }

    var toX = function (s) { return padL + pw * (s / maxStep); };
    var toY = function (v) { return padT + ph * (1 - Math.min(yMax, Math.max(0, v)) / yMax); };

    g.fillStyle = 'rgba(47,109,246,0.20)';
    for (var i = 0; i < points.length; i++) {
      g.fillRect(toX(points[i].s) - 0.5, toY(points[i].r) - 0.5, 1.4, 1.4);
    }

    g.strokeStyle = '#2f6df6';
    g.lineWidth = 1.8;
    g.lineJoin = 'round';
    g.beginPath();
    for (var j = 0; j < points.length; j++) {
      var x = toX(points[j].s), yy = toY(points[j].e);
      if (j === 0) g.moveTo(x, yy); else g.lineTo(x, yy);
    }
    g.stroke();

    g.fillStyle = '#9aa3b7';
    g.textAlign = 'right';
    g.fillText('step ' + fmt(st.step), w - padR, h - 5);
    g.textAlign = 'left';
  }

  // ------------------------------------------------------------ samples

  function renderSamples() {
    var box = $('samples');
    box.textContent = '';
    if (!samples.length) {
      var p = document.createElement('p');
      p.className = 'empty';
      p.textContent = 'No samples yet. Press TRAIN and watch this box.';
      box.appendChild(p);
      return;
    }
    samples.forEach(function (s, i) {
      var wrap = document.createElement('div');
      wrap.className = 'samp' + (i === 0 ? ' new' : '');
      var meta = document.createElement('div');
      meta.className = 'meta';
      meta.textContent = 'step ' + fmt(s.step) + ' · loss ' + (s.loss || 0).toFixed(2);
      var txt = document.createElement('div');
      txt.className = 'txt';
      txt.textContent = s.text;
      wrap.appendChild(meta);
      wrap.appendChild(txt);
      box.appendChild(wrap);
    });
  }

  // ------------------------------------------------------------ engine state

  function syncButtons() {
    $('trainBtn').disabled = running;
    $('stopBtn').disabled = !running;
    $('runState').textContent = running ? 'training…' : (st.step > 0 ? 'paused' : 'not training');
    $('trainBtn').textContent = st.step > 0 ? 'TRAIN MORE' : 'TRAIN';
  }

  function updateNumbers() {
    $('lossNum').textContent = st.ema || st.loss ? (st.ema || st.loss).toFixed(2) : '—';
    $('stepNum').textContent = fmt(st.step);
    $('timeNum').textContent = fmtTime(st.elapsed);
  }

  function updateDataInfo() {
    var text = $('data').value;
    var uniq = new Set(text.split('')).size;
    $('dataInfo').textContent = fmt(text.length) + ' characters · ' + fmt(uniq) + ' different letters';
  }

  function engineLine() {
    if (st.kind === 'webgpu') {
      $('engineLine').innerHTML = 'Training on <b>WebGPU</b> — your graphics chip does the numbers.';
    } else if (st.gpu) {
      $('engineLine').innerHTML = 'Training on the <b>CPU</b> — WebGPU is here, but the CPU is faster for this tiny model.';
    } else {
      $('engineLine').innerHTML = 'Training on the <b>CPU</b> — this browser has no WebGPU.';
    }
  }

  // ------------------------------------------------------------ events

  function onEvent(m) {
    switch (m.event) {
      case 'ready': onReady(m.info); break;
      case 'started': running = true; syncButtons(); autoHint(); break;
      case 'progress': onProgress(m); break;
      case 'sample':
        samples.unshift({ text: m.text, step: m.step, loss: m.loss });
        if (samples.length > 8) samples.pop();
        renderSamples();
        break;
      case 'stopped':
        running = false;
        st.step = m.step; st.loss = m.loss; st.ema = m.ema || m.loss; st.elapsed = m.elapsed;
        updateNumbers(); syncButtons(); autoHint();
        break;
      case 'gen': onGen(m); break;
      case 'weights': onWeights(m); break;
      case 'loaded': onLoaded(m); break;
      case 'error':
        running = false; syncButtons();
        setHint(m.text || 'The training worker stopped.');
        break;
    }
  }

  function onReady(info) {
    inited = true;
    st.step = info.step || 0;
    st.loss = info.loss || 0;
    st.ema = 0;
    st.elapsed = info.elapsed || 0;
    st.params = info.params || 0;
    st.V = info.V || 0;
    st.kind = info.kind || 'cpu';
    st.gpu = !!info.gpu;
    st.note = info.note || '';
    engineLine();
    $('paramLine').textContent = 'Your model has ' + fmt(st.params) +
      ' parameters. A real language model has billions.';
    updateDataInfo();
    updateNumbers();
    syncButtons();
    if (st.step === 0) { points = []; samples = []; renderSamples(); drawChart(); }

    if (pendingLoad) {
      var s = pendingLoad;
      pendingLoad = null;
      client.send({ cmd: 'load', data: b64decode(s.w), step: s.step || 0, loss: s.loss || 0 });
      return;
    }
    if (pendingTrain) {
      pendingTrain = false;
      startTrain();
      return;
    }
    autoHint();
  }

  function onProgress(m) {
    if (!running) { running = true; syncButtons(); }
    st.step = m.step;
    st.loss = m.loss;
    st.ema = m.ema || m.loss;
    st.elapsed = m.elapsed;
    points.push({ s: m.step, r: m.loss, e: st.ema });
    if (points.length > 3000) {
      var keep = [];
      for (var i = 0; i < points.length; i++) if (i % 2 === 0) keep.push(points[i]);
      points = keep;
    }
    updateNumbers();
    drawChart();
    autoHint();
  }

  function onGen(m) {
    if (m.id !== genId) return;
    $('genBtn').disabled = false;
    var text = m.text || '';
    if (!text) {
      $('out').textContent = 'Nothing came back. Train the model first.';
      return;
    }
    $('out').textContent = lastGenPrompt + text;
  }

  function onWeights(m) {
    var data = m.data;
    if (!(data instanceof Float32Array)) data = new Float32Array(data);
    var obj = {
      v: 1,
      text: lastInitText,
      w: b64encode(data),
      step: m.step || 0,
      loss: m.loss || 0,
      when: Date.now()
    };
    var raw = JSON.stringify(obj);
    try {
      localStorage.setItem(SAVE_KEY, raw);
      var kb = Math.max(1, Math.round(raw.length / 1024));
      $('saveInfo').textContent = 'Saved ' + kb + ' KB in this browser at step ' + fmt(obj.step) + '.';
    } catch (e) {
      $('saveInfo').textContent = 'This browser refused the save. ' + e.message;
    }
  }

  function onLoaded(m) {
    if (!m.ok) {
      $('saveInfo').textContent = 'The saved model does not fit this model size, so it was not loaded.';
      setHint('That saved model does not fit. Press TRAIN to start a fresh one.');
      return;
    }
    st.step = m.step || 0;
    st.loss = m.loss || 0;
    st.ema = m.loss || 0;
    points = [];
    drawChart();
    updateNumbers();
    syncButtons();
    var kb = Math.max(1, Math.round((JSON.stringify(readSave() || {}).length) / 1024));
    $('saveInfo').textContent = 'Loaded a saved model from step ' + fmt(st.step) + ' (' + kb + ' KB).';
    setHint('Loaded your saved model from step ' + fmt(st.step) + ', loss ' + st.ema.toFixed(2) +
      '. Press TRAIN to keep learning.', true);
  }

  // ------------------------------------------------------------ controls

  function initModel(text) {
    lastInitText = text;
    inited = false;
    st.step = 0; st.loss = 0; st.ema = 0; st.elapsed = 0;
    points = [];
    samples = [];
    updateNumbers();
    renderSamples();
    drawChart();
    syncButtons();
    client.send({ cmd: 'init', text: text });
  }

  function startTrain() {
    if (running) return;
    var text = $('data').value;
    if (text.length < 80) {
      setHint('The text is too short. Use at least 80 characters, or press "Starter story".');
      return;
    }
    if (!inited || text !== lastInitText) {
      pendingTrain = true;
      initModel(text);
      return;
    }
    running = true;
    syncButtons();
    client.send({ cmd: 'train' });
  }

  function stopTrain() {
    client.send({ cmd: 'stop' });
    running = false;
    syncButtons();
    autoHint();
  }

  function doGenerate() {
    if (!inited) { setHint('Wait one moment, the model is still starting.'); return; }
    var prompt = $('prompt').value;
    lastGenPrompt = prompt;
    genId++;
    $('out').textContent = 'Thinking…';
    $('genBtn').disabled = true;
    client.send({
      cmd: 'gen',
      id: genId,
      prompt: prompt,
      temp: parseFloat($('temp').value),
      len: parseInt($('len').value, 10)
    });
  }

  function doSave() {
    if (!inited) { $('saveInfo').textContent = 'Wait for the model to start first.'; return; }
    client.send({ cmd: 'weights' });
  }

  function doLoad() {
    var s = readSave();
    if (!s) { $('saveInfo').textContent = 'Nothing is saved in this browser yet.'; return; }
    $('data').value = s.text || $('data').value;
    updateDataInfo();
    if (($('data').value === lastInitText) && inited) {
      client.send({ cmd: 'load', data: b64decode(s.w), step: s.step || 0, loss: s.loss || 0 });
    } else {
      pendingLoad = s;
      pendingTrain = false;
      initModel($('data').value);
    }
  }

  // ------------------------------------------------------------ clients

  function makeLocalClient() {
    var trainer = window.TINYLM.createTrainer({
      onEvent: function (m) {
        m.event = m.type || m.event;
        onEvent(m);
      },
      yieldFn: function () { return new Promise(function (r) { setTimeout(r, 0); }); }
    });
    return {
      send: function (m) {
        if (m.cmd === 'init') {
          trainer.setText(m.text).then(function (info) {
            onEvent({ event: 'ready', info: info });
          }).catch(function (e) {
            onEvent({ event: 'error', text: 'The model did not start: ' + e.message });
          });
        } else if (m.cmd === 'train') {
          trainer.start().catch(function (e) {
            onEvent({ event: 'error', text: 'Training stopped: ' + e.message });
          });
        } else if (m.cmd === 'stop') {
          trainer.stop();
        } else if (m.cmd === 'gen') {
          trainer.gen(m.prompt, m.temp, m.len).then(function (text) {
            onEvent({ event: 'gen', id: m.id, text: text });
          });
        } else if (m.cmd === 'weights') {
          var s = trainer.stats();
          onEvent({ event: 'weights', data: trainer.weights(), step: s.step, loss: s.loss });
        } else if (m.cmd === 'load') {
          trainer.loadWeights(m.data, m.step, m.loss).then(function (ok) {
            onEvent({ event: 'loaded', ok: ok, step: m.step, loss: m.loss });
          });
        }
      }
    };
  }

  function startClient() {
    if (location.protocol === 'file:') {
      mode = 'local';
      client = makeLocalClient();
      return;
    }
    try {
      var w = new Worker('worker.js');
      w.onmessage = function (e) { onEvent(e.data); };
      w.onerror = function () {
        if (mode === 'worker') {
          mode = 'local';
          client = makeLocalClient();
          client.send({ cmd: 'init', text: lastInitText || $('data').value });
        }
      };
      client = { send: function (m) { w.postMessage(m); } };
      mode = 'worker';
    } catch (e) {
      mode = 'local';
      client = makeLocalClient();
    }
  }

  // ------------------------------------------------------------ boot

  function boot() {
    $('data').value = window.STARTER_TEXT;
    var saved = readSave();
    if (saved && typeof saved.text === 'string' && saved.text.length > 80) {
      $('data').value = saved.text;
      pendingLoad = saved;
      $('saveInfo').textContent = 'A saved model from step ' + fmt(saved.step || 0) + ' is in this browser.';
    }
    updateDataInfo();
    renderSamples();
    startClient();
    initModel($('data').value);
    setHint('Press TRAIN to start.');

    $('trainBtn').addEventListener('click', startTrain);
    $('stopBtn').addEventListener('click', stopTrain);
    $('genBtn').addEventListener('click', doGenerate);
    $('saveBtn').addEventListener('click', doSave);
    $('loadBtn').addEventListener('click', doLoad);

    $('starterBtn').addEventListener('click', function () {
      $('data').value = window.STARTER_TEXT;
      updateDataInfo();
      pendingTrain = false;
      initModel($('data').value);
      setHint('Starter story loaded. Press TRAIN.');
    });

    $('pasteBtn').addEventListener('click', function () {
      if (!navigator.clipboard || !navigator.clipboard.readText) {
        setHint('This page cannot read the clipboard. Click the text box and press Ctrl+V.');
        $('data').focus();
        return;
      }
      navigator.clipboard.readText().then(function (t) {
        if (!t || !t.trim()) { setHint('The clipboard is empty.'); return; }
        $('data').value = t;
        updateDataInfo();
        pendingTrain = false;
        initModel(t);
        setHint('Your text is in. Press TRAIN.');
      }).catch(function () {
        setHint('The browser blocked the clipboard. Click the text box and press Ctrl+V.');
        $('data').focus();
      });
    });

    $('fileInput').addEventListener('change', function (e) {
      var f = e.target.files && e.target.files[0];
      if (!f) return;
      var reader = new FileReader();
      reader.onload = function () {
        var t = String(reader.result || '');
        if (!t.trim()) { setHint('That file is empty.'); return; }
        $('data').value = t;
        updateDataInfo();
        pendingTrain = false;
        initModel(t);
        setHint('Loaded ' + f.name + '. Press TRAIN.');
      };
      reader.onerror = function () { setHint('That file could not be read.'); };
      reader.readAsText(f);
    });

    var tId = null;
    $('data').addEventListener('input', function () {
      updateDataInfo();
      clearTimeout(tId);
      tId = setTimeout(function () {
        if ($('data').value === lastInitText) return;
        pendingTrain = false;
        initModel($('data').value);
        setHint('New text in the box. The model was reset, so press TRAIN.');
      }, 900);
    });

    $('temp').addEventListener('input', function () {
      $('tempVal').textContent = parseFloat($('temp').value).toFixed(2).replace(/0$/, '');
    });
    $('len').addEventListener('input', function () {
      $('lenVal').textContent = $('len').value;
    });
    $('prompt').addEventListener('keydown', function (e) {
      if (e.key === 'Enter') doGenerate();
    });
    window.addEventListener('resize', drawChart);
  }

  document.addEventListener('DOMContentLoaded', boot);
})();

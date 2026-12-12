/* Training worker. Keeps the page responsive while the model learns. */
'use strict';

importScripts('engine.js');

var trainer = TINYLM.createTrainer({
  onEvent: function (m) {
    m.event = m.type;
    self.postMessage(m);
  },
  yieldFn: function () { return new Promise(function (r) { setTimeout(r, 0); }); }
});

self.onmessage = function (e) {
  var m = e.data;
  if (!m || !m.cmd) return;

  if (m.cmd === 'init') {
    trainer.setText(m.text).then(function (info) {
      self.postMessage({ event: 'ready', info: info });
    }).catch(function (err) {
      self.postMessage({ event: 'error', text: 'The model did not start: ' + err.message });
    });
    return;
  }

  if (m.cmd === 'train') {
    trainer.start().catch(function (err) {
      self.postMessage({ event: 'error', text: 'Training stopped: ' + err.message });
    });
    return;
  }

  if (m.cmd === 'stop') {
    trainer.stop();
    return;
  }

  if (m.cmd === 'gen') {
    trainer.gen(m.prompt, m.temp, m.len).then(function (text) {
      self.postMessage({ event: 'gen', id: m.id, text: text });
    }).catch(function (err) {
      self.postMessage({ event: 'gen', id: m.id, text: '' });
      self.postMessage({ event: 'error', text: 'Writing failed: ' + err.message });
    });
    return;
  }

  if (m.cmd === 'weights') {
    var s = trainer.stats();
    var data = trainer.weights();
    self.postMessage({ event: 'weights', data: data, step: s.step, loss: s.loss }, [data.buffer]);
    return;
  }

  if (m.cmd === 'load') {
    trainer.loadWeights(m.data, m.step, m.loss).then(function (ok) {
      self.postMessage({ event: 'loaded', ok: ok, step: m.step, loss: m.loss });
    }).catch(function (err) {
      self.postMessage({ event: 'loaded', ok: false });
    });
    return;
  }
};

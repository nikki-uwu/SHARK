/* Classic scripts let local recordings open directly from disk. */
(() => {
  'use strict';
  const base = document.currentScript.src;
  const roots = new Map(), prepared = new Map();
  window.sharkMovement = window.sharkMovement || Object.create(null);
  function decodeF64(text) {
    if (Uint8Array.fromBase64) return new Float64Array(Uint8Array.fromBase64(text).buffer);
    const raw = atob(text), bytes = new Uint8Array(raw.length);
    for (let i = 0; i < bytes.length; i++) bytes[i] = raw.charCodeAt(i);
    return new Float64Array(bytes.buffer);
  }
  window.loadMovement = async id => {
    const store = window.sharkMovement;
    if (!store || !Object.hasOwn(store, id)) throw new Error('Unknown recording ' + id);
    const r = store[id];
    if (typeof r.t === 'string') {
      for (const key of Object.keys(r)) {
        if (typeof r[key] === 'string') r[key] = decodeF64(r[key]);
      }
      if (r.stand_anchor && typeof r.stand_anchor.anchor_score_ts === 'string') {
        r.stand_anchor.anchor_score_ts = decodeF64(r.stand_anchor.anchor_score_ts);
      }
      if (r.stand_anchor_clean && typeof r.stand_anchor_clean.anchor_score_ts === 'string') {
        r.stand_anchor_clean.anchor_score_ts = decodeF64(r.stand_anchor_clean.anchor_score_ts);
      }
    }
    return r;
  };
  window.sharkAsset = (id, name) => new URL(name, roots.get(id) || base).href;

  // Keep file:// entirely offline. On localhost, publish one snapshot for all tabs.
  window.sharkLibrary = location.protocol === 'file:' ? Promise.resolve([]) :
    fetch('/api/recordings').then(r => r.json()).then(data => data.recordings || [])
      .catch(() => []);
  function movementScript(id, name='movement.js') {
    return new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = window.sharkAsset(id, name);
      script.onload = () => { script.remove(); resolve(); };
      script.onerror = () => { script.remove(); reject(Error('Cannot read movement for ' + id)); };
      document.head.appendChild(script);
    });
  }
  window.prepareRecording = async id => {
    const library = await window.sharkLibrary;
    if (!library.length) {
      if (!Object.hasOwn(window.sharkMovement, id)) await movementScript(id, 'data/'+id+'.movement.js');
      return;
    }
    if (!prepared.has(id)) {
      const task = fetch('/api/load/' + id).then(async response => {
        const data = await response.json();
        if (!response.ok) throw Error(data.error);
        roots.set(id, new URL(data.base, base));
        await movementScript(id);
      }).catch(e => { prepared.delete(id); throw e; });
      prepared.set(id, task);
    }
    await prepared.get(id);
  };
  const cache = new Map();
  const waiting = new Map();
  const types = { t: Float64Array, f: Float32Array, b: Uint8Array };

  function decode(value) {
    if (typeof value === 'string' && value[1] === ':' && types[value[0]]) {
      const Constructor = types[value[0]];
      const text = value.slice(2);
      if (Uint8Array.fromBase64) return new Constructor(Uint8Array.fromBase64(text).buffer);
      const source = atob(text);
      const output = new Constructor(source.length / Constructor.BYTES_PER_ELEMENT);
      const bytes = new Uint8Array(output.buffer);
      for (let i = 0; i < bytes.length; i++) bytes[i] = source.charCodeAt(i);
      return output;
    }
    if (value && typeof value === 'object') {
      for (const key of Object.keys(value)) value[key] = decode(value[key]);
    }
    return value;
  }

  window.__sharkSamples = record => {
    const job = waiting.get(record.id);
    if (!job) return;
    try {
      const decoded = decode(record);
      for (const sensor of Object.values(decoded.sensors)) {
        const raw = sensor.native;
        if (raw.pos) raw.tp = raw.ts = raw.to = raw.tr;
      }
      waiting.delete(record.id);
      job.resolve(decoded);
    } catch (error) {
      job.reject(error);
    }
  };

  window.loadSignals = id => {
    if (cache.has(id)) return cache.get(id);
    const task = new Promise((resolve, reject) => {
      waiting.set(id, {resolve, reject});
      const script = document.createElement('script');
      script.src = window.sharkAsset(id, 'signals/' + id + '.js');
      script.onload = script.onerror = () => {
        script.remove();
        if (waiting.has(id)) reject(new Error('Cannot read signals/' + id + '.js'));
      };
      document.head.appendChild(script);
    }).catch(error => {
      waiting.delete(id);
      cache.delete(id);
      throw error;
    });
    cache.set(id, task);
    return task;
  };
})();

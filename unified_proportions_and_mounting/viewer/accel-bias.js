/* Accel bias histogram view: 9 IMUs x 3 axes (X, Y, Z), shared symmetric [-L, +L] X-axis with synced drag zoom. */
window.createAccelBiasView = function (repaint, focusSensor) {
  'use strict';
  const $ = s => document.querySelector(s);
  const panel = $('#accelBias');
  const tools = $('#accelBiasTools');
  const legend = $('#accelBiasLegend');
  const BODY_ORDER = ['CHEST', 'WAIST', 'HIP', 'L_TH', 'R_TH', 'L_SH', 'R_SH', 'L_UA', 'R_UA'];
  const SLOT_NAMES = {
    CHEST: 'Chest',
    WAIST: 'Waist',
    HIP: 'Hip',
    L_TH: 'Left upper leg',
    R_TH: 'Right upper leg',
    L_SH: 'Left ankle',
    R_SH: 'Right ankle',
    L_UA: 'Left upper arm',
    R_UA: 'Right upper arm'
  };
  const AXES = ['X', 'Y', 'Z'];
  const AXIS_HEADERS = {
    X: 'X (horizontal)',
    Y: 'Y (vertical - compensated)',
    Z: 'Z (horizontal)'
  };

  let rec = null;
  let recData = null;
  let cells = [];
  let hoveredCell = null;
  let hoveredBin = -1;
  let viewLo = -0.5;
  let viewHi = 0.5;
  let drag = null;

  function add(host, tag, cls, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    host.appendChild(n);
    return n;
  }

  // Sidebar tools
  add(tools, 'h2', '', 'Bias estimation');
  const dl = add(tools, 'dl', '');
  function addStat(label) {
    const row = add(dl, 'div', '');
    add(row, 'dt', '', label);
    return add(row, 'dd', '', '-');
  }
  const stLimit = addStat('Shared X view');
  const stRange = addStat('Global min / max');
  const stBins = addStat('Bins / width');
  const stClipped = addStat('Clipped (L/R)');
  const stDa = addStat('Quiet da gate');
  const stOm = addStat('Quiet omega gate');
  const note = add(tools, 'p', 'ab-note', '');
  note.append('Histograms show polarity-corrected 100 Hz quiet samples ');
  add(note, 'b', '', 'before');
  note.append(' bias subtraction. Each axis uses its own 1.5 * IQR Tukey fences (red dashed). Only ');
  add(note, 'b', '', 'Y');
  note.append(' is subtracted from 100 Hz and filtered traces. Drag any plot to zoom all subplots; double-click to reset.');

  // Legend bar
  function addLegendKey(cls, label) {
    const sp = add(legend, 'span', '');
    add(sp, 'i', cls);
    sp.append(label);
  }
  addLegendKey('ab-sw-in', 'Inliers');
  addLegendKey('ab-sw-out', 'Filtered outliers');
  addLegendKey('ab-sw-fence', '1.5 * IQR fences');
  addLegendKey('ab-sw-mean', 'Inlier mean');
  addLegendKey('ab-sw-zero', 'Center 0');
  const scaleTag = add(legend, 'span', '', '');
  scaleTag.id = 'accelBiasScale';
  add(legend, 'span', 'guide', 'Drag to zoom - Double-click to reset');

  const emptyState = add(panel, 'div', 'empty', 'No acceleration bias histogram data.');
  emptyState.hidden = true;
  const table = add(panel, 'div', 'ab-table');
  const colHead = add(table, 'div', 'ab-col-head');
  add(colHead, 'div', 'ab-ch-imu', 'IMU');
  for (const ax of AXES) {
    const h = add(colHead, 'div', 'ab-ch-axis' + (ax === 'Y' ? ' ab-ch-y' : ''), AXIS_HEADERS[ax]);
    if (ax === 'Y') h.title = 'Only vertical Y bias is subtracted in pipeline_r1_r4.py.';
  }
  const rowsHost = add(table, 'div', 'ab-rows');

  const tooltip = add(document.body, 'div', 'ab-tooltip');
  tooltip.hidden = true;
  panel.addEventListener('scroll', hideTooltip, { passive: true });

  function fmt(val, dp) {
    if (!Number.isFinite(val)) return '-';
    const s = val.toFixed(dp);
    return Math.abs(val) < Math.pow(10, -dp) * 0.5 ? (0).toFixed(dp) : s;
  }

  function fmtSigned(val, dp) {
    if (!Number.isFinite(val)) return '-';
    const r = Math.abs(val) < Math.pow(10, -dp) * 0.5 ? 0 : val;
    return (r >= 0 ? '+' : '') + r.toFixed(dp);
  }

  function fmtTick(val, span) {
    if (Math.abs(val) < 1e-9) return '0';
    const dp = span >= 0.4 ? 2 : span >= 0.08 ? 3 : 4;
    return (val > 0 ? '+' : '') + val.toFixed(dp);
  }

  function updateScaleLabels() {
    if (!recData) {
      stLimit.textContent = '-';
      scaleTag.textContent = '';
      return;
    }
    const span = viewHi - viewLo;
    const dp = span >= 0.4 ? 2 : 3;
    const rangeStr = '[' + fmtSigned(viewLo, dp) + ', ' + fmtSigned(viewHi, dp) + ']';
    const isZoomed = Math.abs(viewLo + recData.xLimit) > 1e-6 || Math.abs(viewHi - recData.xLimit) > 1e-6;
    stLimit.textContent = rangeStr + ' m/s^2';
    scaleTag.textContent = (isZoomed ? 'Zoom X: ' : 'Shared X: ') + rangeStr + ' m/s^2 | Y: 0 to 1';
  }

  function readColors() {
    const cs = getComputedStyle(document.documentElement);
    const get = name => cs.getPropertyValue('--' + name).trim();
    return {
      inlier: get('ab-inlier'),
      inlierEdge: get('ab-inlier-edge'),
      outlier: get('ab-outlier'),
      outlierEdge: get('ab-outlier-edge'),
      fence: get('ab-fence'),
      zero: get('ab-zero'),
      mean: get('ab-mean'),
      grid: get('grid'),
      label: get('label'),
      text: get('text'),
      hover: get('ab-hover'),
      card: get('card')
    };
  }

  function valFromEvent(e, entry) {
    const g = entry.geom;
    if (!g || !recData) return 0;
    const rect = entry.wrap.getBoundingClientRect();
    const x = Math.max(g.left, Math.min(g.right, e.clientX - rect.left));
    return viewLo + ((x - g.left) / g.plotW) * (viewHi - viewLo);
  }

  function showDragOverlays(a, b) {
    const lo = Math.min(a, b);
    const hi = Math.max(a, b);
    const span = viewHi - viewLo;
    for (const c of cells) {
      const sel = c.selection;
      const g = c.geom;
      if (!g || hi - lo < span * 0.004) {
        sel.hidden = true;
        continue;
      }
      const x0 = g.left + ((lo - viewLo) / span) * g.plotW;
      const x1 = g.left + ((hi - viewLo) / span) * g.plotW;
      sel.hidden = false;
      sel.style.left = x0 + 'px';
      sel.style.width = Math.max(1, x1 - x0) + 'px';
    }
  }

  function clearDragOverlays() {
    for (const c of cells) {
      c.selection.hidden = true;
    }
  }

  function resetZoom() {
    if (!recData) return;
    viewLo = -recData.xLimit;
    viewHi = recData.xLimit;
    clearDragOverlays();
    updateScaleLabels();
    draw();
  }

  function buildRows() {
    rowsHost.replaceChildren();
    cells = [];
    hoveredCell = null;
    hoveredBin = -1;
    drag = null;
    hideTooltip();

    if (!recData) {
      table.hidden = true;
      emptyState.hidden = false;
      updateScaleLabels();
      stRange.textContent = '-';
      stBins.textContent = '-';
      stClipped.textContent = '-';
      stDa.textContent = '-';
      stOm.textContent = '-';
      return;
    }

    emptyState.hidden = true;
    table.hidden = false;

    const L = recData.xLimit;
    const nBins = recData.nBins;
    const binW = (2 * L) / nBins;
    viewLo = -L;
    viewHi = L;
    updateScaleLabels();

    let totalClipL = 0;
    let totalClipR = 0;
    for (const slot of recData.slots || []) {
      for (const ax of AXES) {
        const d = recData.sensors[slot][ax];
        totalClipL += d.clippedLeft || 0;
        totalClipR += d.clippedRight || 0;
      }
    }

    stRange.textContent = fmt(recData.globalMin, 3) + ' .. ' + fmtSigned(recData.globalMax, 3);
    stBins.textContent = nBins + ' / ' + binW.toFixed(2) + ' m/s^2';
    stClipped.textContent = totalClipL + ' / ' + totalClipR;
    stClipped.title = 'Quiet samples outside [-' + L.toFixed(2) + ', +' + L.toFixed(2) + '] m/s^2 across all IMUs x 3 axes.';
    stDa.textContent = '<= ' + recData.daThresh.toFixed(2) + ' m/s^2';
    stOm.textContent = '<= ' + recData.omegaThresh.toFixed(1) + ' deg/s';

    const present = recData.slots || [];
    const ordered = BODY_ORDER.filter(s => present.includes(s));
    for (const s of present) {
      if (!ordered.includes(s)) ordered.push(s);
    }

    for (const slot of ordered) {
      const row = add(rowsHost, 'div', 'ab-row');
      row.dataset.slot = slot;
      row.onmouseenter = () => focusSensor?.(slot);

      const label = add(row, 'div', 'ab-row-label');
      add(label, 'b', '', slot);
      add(label, 'span', '', SLOT_NAMES[slot] || slot);
      const qCount = recData.sensors[slot]?.Y?.nQuiet ?? 0;
      add(label, 'small', '', qCount + ' quiet');

      for (const ax of AXES) {
        const d = recData.sensors[slot][ax];
        const clipL = d.clippedLeft || 0;
        const clipR = d.clippedRight || 0;
        const hasClip = clipL + clipR > 0;

        const cell = add(row, 'div', 'ab-cell' + (ax === 'Y' ? ' ab-cell-y' : ''));
        const meta = add(cell, 'div', 'ab-meta');
        const left = add(meta, 'div', 'ab-meta-left');
        const meanText = 'b_' + ax.toLowerCase() + ' ' + fmtSigned(d.mean, 4);
        const strong = add(left, 'strong', '', meanText);
        strong.title = 'Inlier mean bias on ' + ax + ' (' + slot + '): ' + d.mean.toFixed(6) + ' m/s^2';
        if (ax === 'Y') {
          if (d.applied) {
            add(left, 'span', 'ab-tag', 'compensated');
          } else {
            const t = add(left, 'span', 'ab-tag ab-tag-off', 'not applied');
            t.title = 'Reason: ' + d.reason;
          }
        }
        const right = add(meta, 'div', 'ab-meta-right',
          d.nInliers + '/' + d.nQuiet + ' | IQR ' + fmt(d.iqr, 3));
        if (hasClip) {
          add(right, 'span', 'ab-clip', 'clip ' + clipL + '/' + clipR);
        }
        right.title = 'Inliers: ' + d.nInliers + ' / ' + d.nQuiet +
          ' quiet (' + d.nOutliers + ' outliers) | Q1=' + fmtSigned(d.q1, 4) +
          ' Q3=' + fmtSigned(d.q3, 4) + ' IQR=' + fmt(d.iqr, 4) +
          ' | Fences: [' + fmtSigned(d.lo, 4) + ', ' + fmtSigned(d.hi, 4) + ']' +
          (hasClip ? ' | Clipped outside [-' + L.toFixed(2) + ', +' + L.toFixed(2) + ']: left ' + clipL + ', right ' + clipR : '');

        const wrap = add(cell, 'div', 'ab-plot-wrap');
        const canvas = add(wrap, 'canvas', '');
        canvas.setAttribute('role', 'img');
        canvas.setAttribute('aria-label', slot + ' ' + ax + ' quiet acceleration histogram');
        const selection = add(wrap, 'div', 'ab-selection');
        selection.hidden = true;

        const entry = { slot, ax, data: d, wrap, canvas, selection, geom: null };
        cells.push(entry);

        wrap.onpointerdown = e => {
          if (e.button !== 0 || !entry.geom || !recData) return;
          e.preventDefault();
          hideTooltip();
          wrap.setPointerCapture(e.pointerId);
          const v0 = valFromEvent(e, entry);
          drag = { entry, startX: e.clientX, v0, v1: v0 };
        };
        wrap.onpointermove = e => {
          if (drag) {
            if (drag.entry !== entry) return;
            drag.v1 = valFromEvent(e, entry);
            showDragOverlays(drag.v0, drag.v1);
            return;
          }
          onHover(e, entry);
        };
        wrap.onpointerup = e => {
          if (!drag || drag.entry !== entry) return;
          const a = drag.v0;
          const b = valFromEvent(e, entry);
          const moved = Math.abs(e.clientX - drag.startX) >= 4;
          drag = null;
          clearDragOverlays();
          const lo = Math.min(a, b);
          const hi = Math.max(a, b);
          if (moved && hi - lo >= 0.005) {
            viewLo = Math.max(-recData.xLimit, lo);
            viewHi = Math.min(recData.xLimit, hi);
            updateScaleLabels();
            draw();
          }
        };
        wrap.onpointercancel = () => {
          drag = null;
          clearDragOverlays();
        };
        wrap.ondblclick = e => {
          e.preventDefault();
          resetZoom();
        };
        wrap.onpointerleave = () => {
          if (hoveredCell === entry) {
            hoveredCell = null;
            hoveredBin = -1;
            hideTooltip();
            drawCell(entry, readColors());
          }
        };
      }
    }
  }

  function hideTooltip() {
    tooltip.hidden = true;
  }

  function onHover(e, entry) {
    if (!entry.geom || !recData || drag) return;
    const rect = entry.wrap.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const g = entry.geom;
    if (x < g.left || x > g.right || y < g.top || y > g.bottom) {
      if (hoveredCell === entry && hoveredBin !== -1) {
        hoveredBin = -1;
        hideTooltip();
        drawCell(entry, readColors());
      }
      return;
    }
    const L = recData.xLimit;
    const nBins = recData.nBins;
    const bwData = (2 * L) / nBins;
    const val = viewLo + ((x - g.left) / g.plotW) * (viewHi - viewLo);
    const binIdx = Math.max(0, Math.min(nBins - 1, Math.floor((val + L) / bwData)));
    const prevCell = hoveredCell;
    const prevBin = hoveredBin;
    hoveredCell = entry;
    hoveredBin = binIdx;
    if (prevCell && prevCell !== entry) {
      drawCell(prevCell, readColors());
    }
    if (prevCell !== entry || prevBin !== binIdx) {
      drawCell(entry, readColors());
    }

    const b0 = -L + binIdx * bwData;
    const b1 = b0 + bwData;
    const d = entry.data;
    const normVal = d.bins[binIdx] || 0;
    const rawCount = d.counts[binIdx] || 0;
    const clipL = d.clippedLeft || 0;
    const clipR = d.clippedRight || 0;

    let statusText = 'Empty bin';
    let statusCls = '';
    if (rawCount > 0) {
      const fullyIn = b0 >= d.lo && b1 <= d.hi;
      const fullyOut = b1 <= d.lo || b0 >= d.hi;
      if (fullyIn) {
        statusText = 'Inlier';
        statusCls = 'ab-tt-in';
      } else if (fullyOut) {
        statusText = 'Filtered outlier';
        statusCls = 'ab-tt-out';
      } else {
        statusText = 'Split by fence';
        statusCls = 'ab-tt-mix';
      }
    }

    tooltip.replaceChildren();
    add(tooltip, 'b', '', entry.slot + ' - ' + AXIS_HEADERS[entry.ax]);
    function ttRow(k, v, cls) {
      const r = add(tooltip, 'div', 'ab-tt-row');
      add(r, 'span', '', k);
      add(r, 'span', cls || '', v);
    }
    ttRow('Interval', '[' + fmtSigned(b0, 3) + ', ' + fmtSigned(b1, 3) + '] m/s^2');
    ttRow('Normalized', normVal.toFixed(4) + ' (0..1)');
    ttRow('Raw count', rawCount + ' / ' + d.peakCount + ' peak');
    ttRow('Status', statusText, statusCls);
    ttRow('Fences', '[' + fmtSigned(d.lo, 4) + ', ' + fmtSigned(d.hi, 4) + ']');
    if (clipL + clipR > 0) {
      ttRow('Clipped (L/R)', clipL + ' / ' + clipR, 'ab-tt-out');
    }
    tooltip.hidden = false;

    const pad = 14;
    const tw = tooltip.offsetWidth;
    const th = tooltip.offsetHeight;
    let tx = e.clientX + pad;
    let ty = e.clientY + pad;
    if (tx + tw > window.innerWidth - 8) tx = e.clientX - tw - pad;
    if (ty + th > window.innerHeight - 8) ty = e.clientY - th - pad;
    tooltip.style.left = Math.max(8, tx) + 'px';
    tooltip.style.top = Math.max(8, ty) + 'px';
  }

  function drawBars(ctx, d, nBins, bwData, L, toX, bottom, plotH, fill, stroke) {
    const pxPerBin = Math.abs(toX(-L + bwData) - toX(-L));
    const gap = pxPerBin > 4 ? 0.6 : 0;
    ctx.fillStyle = fill;
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 0.7;
    for (let i = 0; i < nBins; i++) {
      const count = d.counts[i];
      if (!count) continue;
      const b0 = -L + i * bwData;
      const b1 = b0 + bwData;
      if (b1 < viewLo || b0 > viewHi) continue;
      const norm = d.bins[i];
      const h = Math.max(1.5, norm * plotH);
      const x = toX(b0) + gap * 0.5;
      const w = Math.max(0.8, toX(b1) - toX(b0) - gap);
      ctx.fillRect(x, bottom - h, w, h);
    }
    ctx.beginPath();
    for (let i = 0; i < nBins; i++) {
      const count = d.counts[i];
      if (!count) continue;
      const b0 = -L + i * bwData;
      const b1 = b0 + bwData;
      if (b1 < viewLo || b0 > viewHi) continue;
      const norm = d.bins[i];
      const h = Math.max(1.5, norm * plotH);
      const x = toX(b0) + gap * 0.5;
      const w = Math.max(0.8, toX(b1) - toX(b0) - gap);
      const y = Math.round(bottom - h) + 0.5;
      ctx.moveTo(x, y);
      ctx.lineTo(x + w, y);
    }
    ctx.stroke();
  }

  function drawCell(entry, c) {
    if (!recData) return;
    const wrap = entry.wrap;
    const width = wrap.clientWidth;
    const height = wrap.clientHeight;
    if (width < 40 || height < 30) return;

    const dpr = window.devicePixelRatio || 1;
    const canvas = entry.canvas;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const left = 26;
    const right = width - 9;
    const top = 8;
    const bottom = height - 18;
    const plotW = right - left;
    const plotH = bottom - top;
    if (plotW <= 10 || plotH <= 10) return;

    entry.geom = { left, right, top, bottom, plotW, plotH };

    const L = recData.xLimit;
    const nBins = recData.nBins;
    const bwData = (2 * L) / nBins;
    const span = viewHi - viewLo;
    const d = entry.data;
    const toX = v => left + ((v - viewLo) / span) * plotW;

    // Grid lines
    ctx.font = '10px "Segoe UI",system-ui,sans-serif';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = c.label;
    ctx.strokeStyle = c.grid;
    ctx.lineWidth = 1;

    // Horizontal Y grid: 0, 0.5, 1.0
    const yTicks = [0, 0.5, 1];
    ctx.textAlign = 'right';
    for (const yt of yTicks) {
      const yy = Math.round(bottom - yt * plotH) + 0.5;
      ctx.beginPath();
      ctx.moveTo(left, yy);
      ctx.lineTo(right, yy);
      ctx.stroke();
      ctx.fillText(yt === 0 ? '0' : yt === 1 ? '1' : '0.5', left - 4, yy);
    }

    // Vertical X ticks across current view [viewLo, viewHi]
    const xTicks = [
      viewLo,
      viewLo + span * 0.25,
      viewLo + span * 0.5,
      viewLo + span * 0.75,
      viewHi
    ];
    for (let i = 0; i < xTicks.length; i++) {
      const xv = xTicks[i];
      const xx = Math.round(toX(xv)) + 0.5;
      if (Math.abs(xv) > 1e-9) {
        ctx.strokeStyle = c.grid;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(xx, top);
        ctx.lineTo(xx, bottom);
        ctx.stroke();
      }
      ctx.textAlign = i === 0 ? 'left' : i === xTicks.length - 1 ? 'right' : 'center';
      ctx.fillStyle = Math.abs(xv) < 1e-9 ? c.text : c.label;
      ctx.fillText(fmtTick(xv, span), xx, height - 8);
    }

    // Clip all bars and markers cleanly inside plot rect
    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top, plotW, plotH);
    ctx.clip();

    if (d.nQuiet > 0) {
      const xLo = Math.max(left, Math.min(right, toX(d.lo)));
      const xHi = Math.max(left, Math.min(right, toX(d.hi)));

      // Draw outliers outside [lo, hi]
      ctx.save();
      ctx.beginPath();
      if (xLo > left) ctx.rect(left, top, xLo - left, plotH);
      if (right > xHi) ctx.rect(xHi, top, right - xHi, plotH);
      ctx.clip();
      drawBars(ctx, d, nBins, bwData, L, toX, bottom, plotH, c.outlier, c.outlierEdge);
      ctx.restore();

      // Draw inliers inside [lo, hi]
      if (xHi > xLo) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(xLo, top, xHi - xLo, plotH);
        ctx.clip();
        drawBars(ctx, d, nBins, bwData, L, toX, bottom, plotH, c.inlier, c.inlierEdge);
        ctx.restore();
      }

      // Highlight hovered bin
      if (hoveredCell === entry && hoveredBin >= 0) {
        const b0 = -L + hoveredBin * bwData;
        const bx = toX(b0);
        const bw = toX(b0 + bwData) - bx;
        ctx.fillStyle = c.hover;
        ctx.fillRect(bx, top, bw, plotH);
        ctx.strokeStyle = c.text;
        ctx.lineWidth = 1;
        ctx.strokeRect(bx + 0.5, top + 0.5, Math.max(1, bw - 1), plotH - 1);
      }
    }

    // Center 0 line
    if (0 >= viewLo && 0 <= viewHi) {
      const x0 = Math.round(toX(0)) + 0.5;
      ctx.strokeStyle = c.zero;
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.moveTo(x0, top);
      ctx.lineTo(x0, bottom);
      ctx.stroke();
    }

    if (d.nQuiet > 0) {
      // Crisp red dashed Tukey IQR fences
      ctx.save();
      ctx.strokeStyle = c.fence;
      ctx.lineWidth = 1.4;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      for (const fv of [d.lo, d.hi]) {
        if (fv < viewLo || fv > viewHi) continue;
        const fx = Math.round(toX(fv)) + 0.5;
        ctx.moveTo(fx, top);
        ctx.lineTo(fx, bottom);
      }
      ctx.stroke();
      ctx.restore();

      // Solid accent vertical line for inlier mean (b_x, b_y, b_z)
      if (Number.isFinite(d.mean) && d.mean >= viewLo && d.mean <= viewHi) {
        const xm = toX(d.mean);
        ctx.strokeStyle = c.mean;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(xm, top);
        ctx.lineTo(xm, bottom);
        ctx.stroke();
      }
    }

    ctx.restore();

    if (d.nQuiet === 0) {
      ctx.fillStyle = c.label;
      ctx.textAlign = 'center';
      ctx.fillText('No quiet samples (' + d.reason + ')', left + plotW / 2, top + plotH / 2);
    }

    // Crisp bottom baseline
    ctx.strokeStyle = c.label;
    ctx.lineWidth = 0.8;
    ctx.beginPath();
    ctx.moveTo(left, Math.round(bottom) + 0.5);
    ctx.lineTo(right, Math.round(bottom) + 0.5);
    ctx.stroke();
  }

  function bind(record) {
    rec = record;
    recData = record ? (window.SHARK_ACCEL_BIAS_HIST?.[record.id] || null) : null;
    buildRows();
    if (!panel.hidden) {
      draw();
    }
  }

  function open() {
    if (rec && !cells.length && recData) {
      buildRows();
    }
    repaint();
  }

  function draw() {
    if (panel.hidden || !recData) {
      hideTooltip();
      return;
    }
    const colors = readColors();
    for (const entry of cells) {
      drawCell(entry, colors);
    }
  }

  function display() {
    // Whole-recording histogram view does not depend on playback cursor.
  }

  function summary() {
    if (!recData) return 'Accel bias histograms unavailable.';
    const lines = [
      'Accel bias histograms (100 Hz quiet samples before bias subtraction)',
      'Shared X: [-' + recData.xLimit.toFixed(2) + ', +' + recData.xLimit.toFixed(2) + '] m/s^2 | ' +
        recData.nBins + ' bins (width ' + ((2 * recData.xLimit) / recData.nBins).toFixed(2) + ') | Y normalized 0..1',
      'Current view: [' + fmtSigned(viewLo, 3) + ', ' + fmtSigned(viewHi, 3) + '] m/s^2',
      'Global range: [' + recData.globalMin.toFixed(4) + ', ' + recData.globalMax.toFixed(4) + '] m/s^2'
    ];
    for (const slot of recData.slots) {
      const s = recData.sensors[slot];
      lines.push(
        slot + ': X=' + fmtSigned(s.X.mean, 4) +
        ' Y=' + fmtSigned(s.Y.mean, 4) + (s.Y.applied ? ' (comp)' : '') +
        ' Z=' + fmtSigned(s.Z.mean, 4) +
        ' | Y inliers ' + s.Y.nInliers + '/' + s.Y.nQuiet +
        ' | Y clip ' + (s.Y.clippedLeft || 0) + '/' + (s.Y.clippedRight || 0)
      );
    }
    return lines.join('\n');
  }

  return { controls: [], bind, open, draw, display, summary };
};

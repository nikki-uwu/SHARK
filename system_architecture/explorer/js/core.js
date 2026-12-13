/* SHARK alpha/v2 Interactive Physics Explorer - Core Engine & Canvas Primitives
 * Pure classic script: no ES modules, no network requests, no external URLs.
 */
(function (global) {
  'use strict';

  var FONT_SANS = 'system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif';
  var FONT_MONO = 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace';

  var PALETTE = {
    bg: '#0d1424',
    panel: '#121b30',
    panelBorder: '#24324d',
    grid: '#1e2c45',
    axis: '#475569',
    text: '#e6edf7',
    muted: '#94a3b8',
    cyan: '#38bdf8',
    amber: '#f59e0b',
    emerald: '#34d399',
    coral: '#fb7185',
    violet: '#a78bfa',
    stock: '#94a3b8',
    white: '#ffffff'
  };

  var FALLBACK_SLOTS = [
    { id: 1, shortTitle: '1-Frame Signal Waterfall', badge: 'Architecture' },
    { id: 2, shortTitle: 'Front-End & Chaos Guards', badge: 'Safety' },
    { id: 3, shortTitle: 'SVF4 Wobble & OTPE Straps', badge: 'DSP & Straps' },
    { id: 4, shortTitle: 'Walking & Knee-Raise Heading', badge: 'Heading' },
    { id: 5, shortTitle: 'Neck Pivot & 3-DOF Wall', badge: 'Torso' },
    { id: 6, shortTitle: 'Seated / Lying Drift & HOLD', badge: 'Drift' },
    { id: 7, shortTitle: 'Elbow Channels & Lying', badge: 'Arms' },
    { id: 8, shortTitle: 'Background Hindsight', badge: 'BgRef' },
    { id: 9, shortTitle: 'Rigid 3D Smooth Spine', badge: 'Spine' },
    { id: 10, shortTitle: 'Unified Auto-Proportions', badge: 'Calib' },
    { id: 11, shortTitle: 'Auto-Mount & Blind Auto-ID', badge: 'Mount/ID' }
  ];

  /* ==================== Math Utilities ==================== */

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function lerp(a, b, u) {
    return a + (b - a) * u;
  }

  function smoothstep(e0, e1, x) {
    if (e1 === e0) {
      return x < e0 ? 0 : 1;
    }
    var u = clamp((x - e0) / (e1 - e0), 0, 1);
    return u * u * (3 - 2 * u);
  }

  function wrapDeg(a) {
    var d = ((a + 180) % 360 + 360) % 360 - 180;
    return d === -180 ? 180 : d;
  }

  function deg2rad(d) {
    return d * (Math.PI / 180);
  }

  function rad2deg(r) {
    return r * (180 / Math.PI);
  }

  function findIndex(xs, x) {
    if (!xs || xs.length === 0) {
      return -1;
    }
    var n = xs.length;
    if (x <= xs[0]) {
      return 0;
    }
    if (x >= xs[n - 1]) {
      return n - 1;
    }
    var lo = 0;
    var hi = n - 1;
    while (lo + 1 < hi) {
      var mid = (lo + hi) >> 1;
      if (xs[mid] <= x) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    return lo;
  }

  function sampleSeries(xs, ys, x) {
    if (!xs || !ys || xs.length === 0 || ys.length === 0) {
      return 0;
    }
    var n = Math.min(xs.length, ys.length);
    if (n === 1 || x <= xs[0]) {
      return ys[0];
    }
    if (x >= xs[n - 1]) {
      return ys[n - 1];
    }
    var idx = findIndex(xs, x);
    if (idx < 0) {
      return ys[0];
    }
    if (idx >= n - 1) {
      return ys[n - 1];
    }
    var x0 = xs[idx];
    var x1 = xs[idx + 1];
    var y0 = ys[idx];
    var y1 = ys[idx + 1];
    if (!isFinite(y0) || !isFinite(y1)) {
      return isFinite(y0) ? y0 : (isFinite(y1) ? y1 : 0);
    }
    var span = x1 - x0;
    if (span <= 1e-12) {
      return y0;
    }
    return y0 + (y1 - y0) * ((x - x0) / span);
  }

  function stats(arr) {
    if (!arr || arr.length === 0) {
      return { n: 0, min: 0, max: 0, mean: 0, rms: 0, std: 0 };
    }
    var n = 0;
    var minV = Infinity;
    var maxV = -Infinity;
    var sum = 0;
    var sumSq = 0;
    var i;
    for (i = 0; i < arr.length; i++) {
      var v = arr[i];
      if (!isFinite(v)) {
        continue;
      }
      n++;
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
      sum += v;
      sumSq += v * v;
    }
    if (n === 0) {
      return { n: 0, min: 0, max: 0, mean: 0, rms: 0, std: 0 };
    }
    var mean = sum / n;
    var rms = Math.sqrt(sumSq / n);
    var variance = Math.max(0, sumSq / n - mean * mean);
    return {
      n: n,
      min: minV,
      max: maxV,
      mean: mean,
      rms: rms,
      std: Math.sqrt(variance)
    };
  }

  var MATH = {
    clamp: clamp,
    lerp: lerp,
    smoothstep: smoothstep,
    wrapDeg: wrapDeg,
    deg2rad: deg2rad,
    rad2deg: rad2deg,
    findIndex: findIndex,
    sampleSeries: sampleSeries,
    stats: stats
  };

  /* ==================== Canvas Draw Primitives ==================== */

  function alphaColor(hex, alpha) {
    var a = clamp(alpha, 0, 1);
    if (!hex || typeof hex !== 'string') {
      return 'rgba(56, 189, 248, ' + a.toFixed(3) + ')';
    }
    if (hex.indexOf('rgba(') === 0 || hex.indexOf('rgb(') === 0) {
      return hex;
    }
    var h = hex.charAt(0) === '#' ? hex.slice(1) : hex;
    if (h.length === 3) {
      h = h.charAt(0) + h.charAt(0) + h.charAt(1) + h.charAt(1) + h.charAt(2) + h.charAt(2);
    }
    if (h.length !== 6) {
      return 'rgba(56, 189, 248, ' + a.toFixed(3) + ')';
    }
    var r = parseInt(h.slice(0, 2), 16);
    var g = parseInt(h.slice(2, 4), 16);
    var b = parseInt(h.slice(4, 6), 16);
    return 'rgba(' + r + ',' + g + ',' + b + ',' + a.toFixed(3) + ')';
  }

  function ellipsize(ctx, text, maxW) {
    if (!text) return '';
    if (maxW <= 8) return '';
    if (ctx.measureText(text).width <= maxW) {
      return text;
    }
    var ellipsis = '...';
    var ellW = ctx.measureText(ellipsis).width;
    var lo = 0;
    var hi = text.length;
    while (lo < hi) {
      var mid = (lo + hi + 1) >> 1;
      if (ctx.measureText(text.slice(0, mid)).width + ellW <= maxW) {
        lo = mid;
      } else {
        hi = mid - 1;
      }
    }
    return lo > 0 ? text.slice(0, lo) + ellipsis : '';
  }

  function clear(ctx, w, h) {
    ctx.save();
    ctx.fillStyle = PALETTE.bg;
    ctx.fillRect(0, 0, w, h);
    ctx.restore();
  }

  function roundRect(ctx, x, y, w, h, r) {
    var rad = Math.max(0, Math.min(r || 0, Math.min(Math.abs(w), Math.abs(h)) * 0.5));
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.lineTo(x + w - rad, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
    ctx.lineTo(x + w, y + h - rad);
    ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
    ctx.lineTo(x + rad, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
    ctx.lineTo(x, y + rad);
    ctx.quadraticCurveTo(x, y, x + rad, y);
    ctx.closePath();
  }

  function panel(ctx, x, y, w, h, title, subtitle) {
    ctx.save();
    roundRect(ctx, x, y, w, h, 9);
    ctx.fillStyle = PALETTE.panel;
    ctx.fill();
    ctx.strokeStyle = PALETTE.panelBorder;
    ctx.lineWidth = 1;
    ctx.stroke();

    var padX = 10;
    var headerH = 0;

    if (title || subtitle) {
      headerH = 28;
      ctx.font = '600 12px ' + FONT_SANS;
      ctx.textBaseline = 'middle';

      var titleW = 0;
      var availW = Math.max(20, w - padX * 2);
      if (title) {
        ctx.fillStyle = PALETTE.text;
        ctx.textAlign = 'left';
        var maxTitleW = subtitle ? Math.max(80, availW * 0.62) : availW;
        var cleanTitle = ellipsize(ctx, String(title), maxTitleW);
        ctx.fillText(cleanTitle, x + padX, y + 14.5);
        titleW = ctx.measureText(cleanTitle).width;
      }

      if (subtitle) {
        ctx.font = '500 10.5px ' + FONT_MONO;
        ctx.fillStyle = PALETTE.muted;
        ctx.textAlign = 'right';
        var maxSubW = Math.max(24, availW - titleW - 10);
        var cleanSub = ellipsize(ctx, String(subtitle), maxSubW);
        if (cleanSub) {
          ctx.fillText(cleanSub, x + w - padX, y + 14.5);
        }
      }

      ctx.beginPath();
      ctx.moveTo(x + 1, y + headerH);
      ctx.lineTo(x + w - 1, y + headerH);
      ctx.strokeStyle = PALETTE.grid;
      ctx.lineWidth = 1;
      ctx.stroke();
    }

    ctx.restore();
    var padTop = headerH > 0 ? headerH + 6 : 8;
    var padBottom = 8;
    return {
      x: x + 8,
      y: y + padTop,
      w: Math.max(10, w - 16),
      h: Math.max(10, h - padTop - padBottom)
    };
  }

  function defaultFmtTick(v) {
    var av = Math.abs(v);
    if (av < 1e-9) return '0';
    if (av >= 100) return v.toFixed(0);
    if (av >= 10) return v.toFixed(1).replace(/\.0$/, '');
    if (av >= 1) return v.toFixed(1).replace(/\.0$/, '');
    return v.toFixed(2).replace(/0$/, '').replace(/\.0$/, '');
  }

  function axes(ctx, box, opts) {
    var o = opts || {};
    var xMin = isFinite(o.xMin) ? o.xMin : 0;
    var xMax = isFinite(o.xMax) ? o.xMax : 1;
    var yMin = isFinite(o.yMin) ? o.yMin : -1;
    var yMax = isFinite(o.yMax) ? o.yMax : 1;
    if (Math.abs(xMax - xMin) < 1e-9) xMax = xMin + 1;
    if (Math.abs(yMax - yMin) < 1e-9) yMax = yMin + 1;

    var xTicks = Math.max(2, o.xTicks || 5);
    var yTicks = Math.max(2, o.yTicks || 4);
    var fmtX = typeof o.fmtX === 'function' ? o.fmtX : defaultFmtTick;
    var fmtY = typeof o.fmtY === 'function' ? o.fmtY : defaultFmtTick;

    var padLeft = isFinite(o.padLeft) ? o.padLeft : (o.yLabel ? 52 : 42);
    var padRight = isFinite(o.padRight) ? o.padRight : 12;
    var padTop = isFinite(o.padTop) ? o.padTop : 10;
    var padBottom = isFinite(o.padBottom) ? o.padBottom : (o.xLabel ? 32 : 20);

    var px = box.x + padLeft;
    var py = box.y + padTop;
    var pw = Math.max(20, box.w - padLeft - padRight);
    var ph = Math.max(20, box.h - padTop - padBottom);

    function tx(xv) {
      return px + ((xv - xMin) / (xMax - xMin)) * pw;
    }

    function ty(yv) {
      return py + ph - ((yv - yMin) / (yMax - yMin)) * ph;
    }

    ctx.save();
    ctx.fillStyle = 'rgba(8, 13, 25, 0.55)';
    ctx.fillRect(px, py, pw, ph);

    ctx.font = '500 10px ' + FONT_MONO;
    var i;
    var lastLabelY = -Infinity;
    for (i = 0; i <= yTicks; i++) {
      var fracY = i / yTicks;
      var yv = yMin + (yMax - yMin) * fracY;
      var yy = ty(yv);

      ctx.beginPath();
      ctx.moveTo(px, yy);
      ctx.lineTo(px + pw, yy);
      ctx.strokeStyle = PALETTE.grid;
      ctx.lineWidth = 1;
      ctx.stroke();

      if (Math.abs(yy - lastLabelY) >= 12) {
        ctx.fillStyle = PALETTE.muted;
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        ctx.fillText(fmtY(yv), px - 6, yy);
        lastLabelY = yy;
      }
    }

    var lastLabelX = -Infinity;
    for (i = 0; i <= xTicks; i++) {
      var fracX = i / xTicks;
      var xv = xMin + (xMax - xMin) * fracX;
      var xx = tx(xv);

      ctx.beginPath();
      ctx.moveTo(xx, py);
      ctx.lineTo(xx, py + ph);
      ctx.strokeStyle = PALETTE.grid;
      ctx.lineWidth = 1;
      ctx.stroke();

      var labelStr = fmtX(xv);
      var labelW = ctx.measureText(labelStr).width;
      if (xx - lastLabelX >= Math.max(28, labelW + 8)) {
        ctx.fillStyle = PALETTE.muted;
        ctx.textAlign = i === 0 ? 'left' : (i === xTicks ? 'right' : 'center');
        ctx.textBaseline = 'top';
        ctx.fillText(labelStr, xx, py + ph + 4);
        lastLabelX = xx;
      }
    }

    if (o.yZeroLine && yMin < 0 && yMax > 0) {
      var y0 = ty(0);
      ctx.beginPath();
      ctx.moveTo(px, y0);
      ctx.lineTo(px + pw, y0);
      ctx.strokeStyle = PALETTE.axis;
      ctx.lineWidth = 1.25;
      ctx.stroke();
    }

    ctx.strokeStyle = PALETTE.panelBorder;
    ctx.lineWidth = 1;
    ctx.strokeRect(px, py, pw, ph);

    if (o.xLabel) {
      ctx.font = '600 10.5px ' + FONT_SANS;
      ctx.fillStyle = PALETTE.muted;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillText(String(o.xLabel), px + pw * 0.5, box.y + box.h);
    }

    if (o.yLabel) {
      ctx.save();
      ctx.translate(box.x + 11, py + ph * 0.5);
      ctx.rotate(-Math.PI * 0.5);
      ctx.font = '600 10.5px ' + FONT_SANS;
      ctx.fillStyle = PALETTE.muted;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(String(o.yLabel), 0, 0);
      ctx.restore();
    }

    ctx.restore();

    return {
      plot: { x: px, y: py, w: pw, h: ph },
      tx: tx,
      ty: ty,
      xMin: xMin,
      xMax: xMax,
      yMin: yMin,
      yMax: yMax
    };
  }

  function plotCurve(ctx, ax, xs, ys, opts) {
    if (!ax || !xs || !ys || xs.length === 0 || ys.length === 0) {
      return;
    }
    var o = opts || {};
    var n = Math.min(xs.length, ys.length);
    var color = o.color || PALETTE.cyan;
    var width = isFinite(o.width) ? o.width : 2;
    var dash = o.dash || null;
    var fillAlpha = isFinite(o.fillAlpha) ? o.fillAlpha : 0;
    var hasMaxX = isFinite(o.maxX);
    var maxX = hasMaxX ? o.maxX : Infinity;
    var hasMinX = isFinite(o.minX);
    var minX = hasMinX ? o.minX : -Infinity;
    var p = ax.plot;

    ctx.save();
    ctx.beginPath();
    ctx.rect(p.x, p.y, p.w, p.h);
    ctx.clip();

    var ptsX = [];
    var ptsY = [];
    var segments = [];
    var i;

    function flushSegment() {
      if (ptsX.length >= 2) {
        segments.push({ x: ptsX, y: ptsY });
      }
      ptsX = [];
      ptsY = [];
    }

    for (i = 0; i < n; i++) {
      var xv = xs[i];
      var yv = ys[i];
      if (!isFinite(xv) || !isFinite(yv)) {
        flushSegment();
        continue;
      }
      if (xv < minX) {
        continue;
      }
      if (xv > maxX) {
        if (i > 0 && isFinite(xs[i - 1]) && isFinite(ys[i - 1]) && xs[i - 1] < maxX && xv > xs[i - 1]) {
          var u = (maxX - xs[i - 1]) / (xv - xs[i - 1]);
          ptsX.push(ax.tx(maxX));
          ptsY.push(ax.ty(ys[i - 1] + (yv - ys[i - 1]) * u));
        }
        break;
      }
      ptsX.push(ax.tx(xv));
      ptsY.push(ax.ty(yv));
    }
    flushSegment();

    if (fillAlpha > 0 && segments.length > 0) {
      var baseY = isFinite(o.baselineY)
        ? ax.ty(o.baselineY)
        : (ax.yMin < 0 && ax.yMax > 0 ? ax.ty(0) : p.y + p.h);
      baseY = clamp(baseY, p.y, p.y + p.h);
      ctx.fillStyle = alphaColor(color, fillAlpha);
      for (i = 0; i < segments.length; i++) {
        var segF = segments[i];
        var mF = segF.x.length;
        ctx.beginPath();
        ctx.moveTo(segF.x[0], baseY);
        for (var j = 0; j < mF; j++) {
          ctx.lineTo(segF.x[j], segF.y[j]);
        }
        ctx.lineTo(segF.x[mF - 1], baseY);
        ctx.closePath();
        ctx.fill();
      }
    }

    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    if (dash && dash.length > 0) {
      ctx.setLineDash(dash);
    }

    for (i = 0; i < segments.length; i++) {
      var seg = segments[i];
      ctx.beginPath();
      ctx.moveTo(seg.x[0], seg.y[0]);
      for (var k = 1; k < seg.x.length; k++) {
        ctx.lineTo(seg.x[k], seg.y[k]);
      }
      ctx.stroke();
    }

    ctx.restore();
  }

  function drawBadge(ctx, x, y, text, color, align) {
    var col = color || PALETTE.cyan;
    var label = String(text || '');
    ctx.save();
    ctx.font = '600 10.5px ' + FONT_MONO;
    var tw = ctx.measureText(label).width;
    var padX = 7;
    var pw = tw + padX * 2;
    var ph = 18;
    var bx = x;
    if (align === 'center') {
      bx = x - pw * 0.5;
    } else if (align === 'right') {
      bx = x - pw;
    }

    roundRect(ctx, bx, y, pw, ph, 5);
    ctx.fillStyle = alphaColor(col, 0.16);
    ctx.fill();
    ctx.strokeStyle = alphaColor(col, 0.65);
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = PALETTE.text;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(label, bx + pw * 0.5, y + ph * 0.5 + 0.5);
    ctx.restore();
    return { x: bx, y: y, w: pw, h: ph };
  }

  function drawPlayhead(ctx, ax, xVal, label, color) {
    if (!ax || !isFinite(xVal)) return;
    var col = color || PALETTE.cyan;
    var p = ax.plot;
    var px = ax.tx(xVal);
    if (px < p.x - 1 || px > p.x + p.w + 1) return;
    var cx = clamp(px, p.x, p.x + p.w);

    ctx.save();
    ctx.beginPath();
    ctx.rect(p.x, p.y, p.w, p.h);
    ctx.clip();

    ctx.beginPath();
    ctx.moveTo(cx, p.y);
    ctx.lineTo(cx, p.y + p.h);
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 3]);
    ctx.stroke();
    ctx.setLineDash([]);

    if (label) {
      ctx.font = '600 10.5px ' + FONT_MONO;
      var tw = ctx.measureText(String(label)).width;
      var pw = tw + 14;
      var bx = clamp(cx - pw * 0.5, p.x + 3, p.x + p.w - pw - 3);
      drawBadge(ctx, bx, p.y + 4, String(label), col, 'left');
    }

    ctx.restore();
  }

  function drawMarkerV(ctx, ax, xVal, label, color, opts) {
    if (!ax || !isFinite(xVal)) return;
    var o = opts || {};
    var col = color || PALETTE.amber;
    var p = ax.plot;
    var px = ax.tx(xVal);
    if (px < p.x - 1 || px > p.x + p.w + 1) return;
    var cx = clamp(px, p.x, p.x + p.w);

    ctx.save();
    ctx.beginPath();
    ctx.rect(p.x, p.y, p.w, p.h);
    ctx.clip();

    ctx.beginPath();
    ctx.moveTo(cx, p.y);
    ctx.lineTo(cx, p.y + p.h);
    ctx.strokeStyle = alphaColor(col, 0.85);
    ctx.lineWidth = 1.25;
    if (o.dash !== false) {
      ctx.setLineDash(Array.isArray(o.dash) ? o.dash : [3, 3]);
    }
    ctx.stroke();
    ctx.setLineDash([]);

    if (label) {
      ctx.font = '600 10.5px ' + FONT_MONO;
      var tw = ctx.measureText(String(label)).width;
      var pw = tw + 14;
      var bx = clamp(cx - pw * 0.5, p.x + 3, p.x + p.w - pw - 3);
      var by = clamp(p.y + 5 + (o.yOffset || 0), p.y + 3, p.y + p.h - 21);
      drawBadge(ctx, bx, by, String(label), col, 'left');
    }

    ctx.restore();
  }

  function drawSpanV(ctx, ax, x0, x1, label, color, opts) {
    if (!ax || !isFinite(x0) || !isFinite(x1)) return;
    var o = opts || {};
    var col = color || PALETTE.violet;
    var p = ax.plot;
    var sx0 = clamp(ax.tx(Math.min(x0, x1)), p.x, p.x + p.w);
    var sx1 = clamp(ax.tx(Math.max(x0, x1)), p.x, p.x + p.w);
    if (sx1 <= sx0) return;

    ctx.save();
    ctx.beginPath();
    ctx.rect(p.x, p.y, p.w, p.h);
    ctx.clip();

    ctx.fillStyle = alphaColor(col, isFinite(o.alpha) ? o.alpha : 0.14);
    ctx.fillRect(sx0, p.y, sx1 - sx0, p.h);

    ctx.strokeStyle = alphaColor(col, 0.45);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(sx0, p.y);
    ctx.lineTo(sx0, p.y + p.h);
    ctx.moveTo(sx1, p.y);
    ctx.lineTo(sx1, p.y + p.h);
    ctx.stroke();

    if (label) {
      ctx.font = '600 10px ' + FONT_MONO;
      var midX = (sx0 + sx1) * 0.5;
      var tw = ctx.measureText(String(label)).width;
      var tx = clamp(midX, p.x + tw * 0.5 + 4, p.x + p.w - tw * 0.5 - 4);
      var ty = p.y + 12 + (o.yOffset || 0);
      ctx.fillStyle = col;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(String(label), tx, ty);
    }

    ctx.restore();
  }

  function drawArrow(ctx, x0, y0, x1, y1, color, width, headLen) {
    var col = color || PALETTE.cyan;
    var lw = isFinite(width) ? width : 2;
    var hl = isFinite(headLen) ? headLen : 8;
    var dx = x1 - x0;
    var dy = y1 - y0;
    var len = Math.hypot(dx, dy);
    if (len < 1e-3) return;

    var ux = dx / len;
    var uy = dy / len;
    var actualHead = Math.min(hl, len * 0.45);
    var tipBackX = x1 - ux * actualHead;
    var tipBackY = y1 - uy * actualHead;

    ctx.save();
    ctx.strokeStyle = col;
    ctx.fillStyle = col;
    ctx.lineWidth = lw;
    ctx.lineCap = 'round';

    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(len > 2 ? tipBackX : x1, len > 2 ? tipBackY : y1);
    ctx.stroke();

    if (len >= 2.5) {
      var halfW = actualHead * 0.48;
      var px = -uy * halfW;
      var py = ux * halfW;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(tipBackX + px, tipBackY + py);
      ctx.lineTo(tipBackX - px, tipBackY - py);
      ctx.closePath();
      ctx.fill();
    }

    ctx.restore();
  }

  function drawVector(ctx, ox, oy, dx, dy, color, label, opts) {
    var o = opts || {};
    var col = color || PALETTE.cyan;
    var x1 = ox + dx;
    var y1 = oy + dy;
    drawArrow(ctx, ox, oy, x1, y1, col, o.width || 2.2, o.headLen || 9);

    if (label) {
      var len = Math.hypot(dx, dy);
      var ux = len > 1e-3 ? dx / len : 1;
      var uy = len > 1e-3 ? dy / len : 0;
      var offset = isFinite(o.labelOffset) ? o.labelOffset : 12;
      var lx = x1 + ux * offset + (o.labelDx || 0);
      var ly = y1 + uy * offset + (o.labelDy || 0);
      ctx.save();
      ctx.font = '600 11px ' + FONT_MONO;
      ctx.fillStyle = col;
      ctx.textAlign = ux < -0.25 ? 'right' : (ux > 0.25 ? 'left' : 'center');
      ctx.textBaseline = 'middle';
      ctx.fillText(String(label), lx, ly);
      ctx.restore();
    }
  }

  function drawStickLimb(ctx, x0, y0, x1, y1, color, thickness, jointColor) {
    var col = color || PALETTE.cyan;
    var lw = isFinite(thickness) ? thickness : 5;
    var jCol = jointColor || PALETTE.white;
    var jr = Math.max(3.2, lw * 0.65);

    ctx.save();
    ctx.strokeStyle = col;
    ctx.lineWidth = lw;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.stroke();

    ctx.fillStyle = PALETTE.bg;
    ctx.strokeStyle = jCol;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(x0, y0, jr, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(x1, y1, jr, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  function drawLegend(ctx, x, y, items, opts) {
    if (!items || items.length === 0) {
      return { w: 0, h: 0, endY: y };
    }
    var o = opts || {};
    var vertical = Boolean(o.vertical);
    var maxW = isFinite(o.maxW) ? o.maxW : 500;
    var fontSize = o.fontSize || 10.5;
    var rowH = o.rowH || 16;
    var itemGap = o.itemGap || 12;
    var swatchW = 14;

    ctx.save();
    ctx.font = '600 ' + fontSize + 'px ' + FONT_MONO;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';

    var curX = x;
    var curY = y;
    var maxUsedW = 0;

    for (var i = 0; i < items.length; i++) {
      var it = items[i];
      var lbl = String(it.label || '');
      var tw = ctx.measureText(lbl).width;
      var itemW = swatchW + 5 + tw;

      if (!vertical && curX > x && curX + itemW > x + maxW) {
        curX = x;
        curY += rowH;
      }

      var cy = curY + rowH * 0.5;
      ctx.beginPath();
      ctx.moveTo(curX, cy);
      ctx.lineTo(curX + swatchW, cy);
      ctx.strokeStyle = it.color || PALETTE.cyan;
      ctx.lineWidth = it.width || 2.2;
      if (it.dash && it.dash.length > 0) {
        ctx.setLineDash(it.dash);
      } else {
        ctx.setLineDash([]);
      }
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = PALETTE.text;
      ctx.fillText(lbl, curX + swatchW + 5, cy);

      var rightEdge = curX + itemW - x;
      if (rightEdge > maxUsedW) maxUsedW = rightEdge;

      if (vertical) {
        curY += rowH;
      } else {
        curX += itemW + itemGap;
      }
    }

    ctx.restore();
    var endY = vertical ? curY : curY + rowH;
    return { w: maxUsedW, h: endY - y, endY: endY };
  }

  function wrapText(ctx, text, x, y, maxW, lineH, opts) {
    if (!text) return y;
    var o = opts || {};
    var lh = lineH || 15;
    var words = String(text).split(/\s+/);
    var line = '';
    var curY = y;

    ctx.save();
    if (o.font) ctx.font = o.font;
    if (o.color) ctx.fillStyle = o.color;
    ctx.textAlign = o.align || 'left';
    ctx.textBaseline = o.baseline || 'top';

    for (var i = 0; i < words.length; i++) {
      var test = line ? (line + ' ' + words[i]) : words[i];
      if (ctx.measureText(test).width > maxW && line) {
        ctx.fillText(line, x, curY);
        line = words[i];
        curY += lh;
      } else {
        line = test;
      }
    }
    if (line) {
      ctx.fillText(line, x, curY);
      curY += lh;
    }
    ctx.restore();
    return curY;
  }

  var DRAW = {
    alphaColor: alphaColor,
    clear: clear,
    roundRect: roundRect,
    panel: panel,
    axes: axes,
    plotCurve: plotCurve,
    drawPlayhead: drawPlayhead,
    drawMarkerV: drawMarkerV,
    drawSpanV: drawSpanV,
    drawArrow: drawArrow,
    drawVector: drawVector,
    drawStickLimb: drawStickLimb,
    drawBadge: drawBadge,
    drawLegend: drawLegend,
    wrapText: wrapText
  };

  /* ==================== Engine Runtime State ==================== */

  var demos = {};
  var demoStates = {};
  var demoControlValues = {};
  var activeId = 1;
  var activeMode = 'real';
  var playing = true;
  var speed = 1;
  var simTime = 0;
  var canvasW = 900;
  var canvasH = 480;
  var canvasDpr = 1;
  var booted = false;
  var rafId = 0;
  var lastFrameMs = 0;
  var lastUiSyncMs = 0;
  var dirtyFrame = true;
  var suppressHashEvent = false;
  var lastRenderErrorKey = '';

  var dom = {};

  function resolveDuration(demo, mode, state) {
    if (!demo) return 10;
    var d = demo.durationSec;
    if (typeof d === 'function') {
      var fnVal = d(mode, state, api);
      return isFinite(fnVal) && fnVal >= 0 ? fnVal : 10;
    }
    if (d && typeof d === 'object') {
      var mVal = d[mode];
      if (isFinite(mVal) && mVal >= 0) return mVal;
      var anyVal = d.real !== undefined ? d.real : d.sandbox;
      return isFinite(anyVal) && anyVal >= 0 ? anyVal : 10;
    }
    return isFinite(d) && d >= 0 ? d : 10;
  }

  function demoHasReal(demo) {
    if (!demo) return false;
    if (typeof demo.hasRealCapture === 'boolean') return demo.hasRealCapture;
    return demo.defaultMode !== 'sandbox';
  }

  function demoHasSandbox(demo) {
    if (!demo) return true;
    return demo.hasSandbox !== false;
  }

  function resolveDefaultMode(demo) {
    if (!demo) return 'sandbox';
    if (demo.defaultMode === 'sandbox' && demoHasSandbox(demo)) return 'sandbox';
    if (demo.defaultMode === 'real' && demoHasReal(demo)) return 'real';
    return demoHasReal(demo) ? 'real' : 'sandbox';
  }

  function initControlDefaults(demo) {
    var id = demo.id;
    var vals = {};
    var ctrls = demo.controls || [];
    for (var i = 0; i < ctrls.length; i++) {
      var c = ctrls[i];
      if (!c || !c.id || c.type === 'button') continue;
      if (c.default !== undefined) {
        vals[c.id] = c.default;
      } else if (c.type === 'toggle') {
        vals[c.id] = false;
      } else if (c.type === 'slider') {
        vals[c.id] = isFinite(c.min) ? c.min : 0;
      } else if (c.type === 'select' && c.options && c.options.length > 0) {
        var first = c.options[0];
        vals[c.id] = typeof first === 'object' ? first.value : first;
      }
    }
    demoControlValues[id] = vals;
  }

  function ensureDemoState(demo) {
    if (!demo) return {};
    if (!demoControlValues[demo.id]) {
      initControlDefaults(demo);
    }
    if (!demoStates[demo.id]) {
      var st = {};
      if (typeof demo.init === 'function') {
        try {
          var res = demo.init(api);
          if (res && typeof res === 'object') {
            st = res;
          }
        } catch (err) {
          console.error('[SHARK] init error in module ' + demo.id + ':', err);
        }
      }
      demoStates[demo.id] = st;
    }
    return demoStates[demo.id];
  }

  function getActiveDemo() {
    return demos[activeId] || null;
  }

  function getActiveState() {
    var d = getActiveDemo();
    return d ? ensureDemoState(d) : {};
  }

  /* ==================== Public Demo API ==================== */

  var api = {
    palette: PALETTE,
    math: MATH,
    draw: DRAW,
    get signals() {
      return global.SHARK_REAL_SIGNALS || {};
    },
    getMode: function () {
      return activeMode;
    },
    setMode: function (m) {
      setModeInternal(m);
    },
    getTime: function () {
      return simTime;
    },
    setTime: function (t) {
      var d = getActiveDemo();
      var st = getActiveState();
      var dur = resolveDuration(d, activeMode, st);
      if (dur > 0) {
        simTime = clamp(isFinite(t) ? t : 0, 0, dur);
      } else {
        simTime = Math.max(0, isFinite(t) ? t : 0);
      }
      syncTimelineDom();
      dirtyFrame = true;
    },
    isPlaying: function () {
      return playing;
    },
    setPlaying: function (b) {
      playing = Boolean(b);
      syncTransportDom();
      dirtyFrame = true;
    },
    getSpeed: function () {
      return speed;
    },
    goToModule: function (id) {
      goToModule(id);
    },
    getControl: function (ctrlId) {
      var vals = demoControlValues[activeId];
      return vals ? vals[ctrlId] : undefined;
    },
    setControl: function (ctrlId, val) {
      if (!demoControlValues[activeId]) {
        demoControlValues[activeId] = {};
      }
      demoControlValues[activeId][ctrlId] = val;
      syncControlWidgetDom(ctrlId, val);
      var d = getActiveDemo();
      var st = getActiveState();
      if (d && typeof d.onControlChange === 'function') {
        try {
          d.onControlChange(ctrlId, val, st, api);
        } catch (err) {
          console.error('[SHARK] onControlChange error:', err);
        }
      }
      refreshDynamicCard();
      refreshMetrics();
      dirtyFrame = true;
    },
    setCursor: function (cssCursor) {
      if (dom.canvas) {
        dom.canvas.style.cursor = cssCursor || 'default';
      }
    },
    refreshDynamicCard: function () {
      refreshDynamicCard();
    },
    refreshMetrics: function () {
      refreshMetrics();
    }
  };

  /* ==================== DOM Rendering Helpers ==================== */

  function clearEl(el) {
    while (el && el.firstChild) {
      el.removeChild(el.firstChild);
    }
  }

  function makeEl(tag, cls, text) {
    var el = document.createElement(tag);
    if (cls) el.className = cls;
    if (text !== undefined && text !== null) el.textContent = String(text);
    return el;
  }

  function pad2(n) {
    return n < 10 ? '0' + n : String(n);
  }

  function formatSliderVal(ctrl, val) {
    if (typeof ctrl.format === 'function') {
      return String(ctrl.format(val));
    }
    var num = Number(val);
    var step = isFinite(ctrl.step) ? ctrl.step : 1;
    var dec = 0;
    if (step < 1) {
      var s = String(step);
      var dot = s.indexOf('.');
      dec = dot >= 0 ? Math.min(3, s.length - dot - 1) : 1;
    }
    var txt = isFinite(num) ? num.toFixed(dec) : String(val);
    return ctrl.unit ? (txt + ' ' + ctrl.unit) : txt;
  }

  function renderSidebar() {
    if (!dom.nav) return;
    clearEl(dom.nav);

    var ids = [];
    var seen = {};
    var i;
    for (i = 0; i < FALLBACK_SLOTS.length; i++) {
      ids.push(FALLBACK_SLOTS[i].id);
      seen[FALLBACK_SLOTS[i].id] = true;
    }
    var regKeys = Object.keys(demos);
    for (i = 0; i < regKeys.length; i++) {
      var rk = Number(regKeys[i]);
      if (!seen[rk]) {
        ids.push(rk);
        seen[rk] = true;
      }
    }
    ids.sort(function (a, b) { return a - b; });

    for (i = 0; i < ids.length; i++) {
      (function (modId) {
        var demo = demos[modId];
        var fb = null;
        for (var j = 0; j < FALLBACK_SLOTS.length; j++) {
          if (FALLBACK_SLOTS[j].id === modId) {
            fb = FALLBACK_SLOTS[j];
            break;
          }
        }
        var title = demo ? (demo.shortTitle || demo.title || ('Module ' + modId)) : (fb ? fb.shortTitle : ('Module ' + modId));
        var badge = demo ? (demo.badge || 'Module') : (fb ? fb.badge : 'Pending');

        var btn = makeEl('button', 'nav-item' + (modId === activeId ? ' is-active' : '') + (demo ? '' : ' is-missing'));
        btn.type = 'button';
        btn.setAttribute('data-mod-id', String(modId));
        btn.appendChild(makeEl('span', 'nav-num', pad2(modId)));

        var textWrap = makeEl('span', 'nav-text');
        textWrap.appendChild(makeEl('span', 'nav-title', title));
        textWrap.appendChild(makeEl('span', 'nav-badge', demo ? badge : (badge + ' (unloaded)')));
        btn.appendChild(textWrap);

        btn.addEventListener('click', function () {
          goToModule(modId);
        });
        dom.nav.appendChild(btn);
      })(ids[i]);
    }
  }

  function syncSidebarActive() {
    if (!dom.nav) return;
    var items = dom.nav.querySelectorAll('.nav-item');
    for (var i = 0; i < items.length; i++) {
      var id = Number(items[i].getAttribute('data-mod-id'));
      items[i].classList.toggle('is-active', id === activeId);
    }
  }

  function syncHeaderDom() {
    var d = getActiveDemo();
    var fb = null;
    for (var i = 0; i < FALLBACK_SLOTS.length; i++) {
      if (FALLBACK_SLOTS[i].id === activeId) {
        fb = FALLBACK_SLOTS[i];
        break;
      }
    }
    if (dom.modNumPill) dom.modNumPill.textContent = 'MOD ' + pad2(activeId);
    if (dom.modBadge) dom.modBadge.textContent = d ? (d.badge || 'Physics') : (fb ? fb.badge : 'Pending');
    if (dom.modTitle) dom.modTitle.textContent = d ? (d.title || d.shortTitle || ('Module ' + activeId)) : (fb ? fb.shortTitle : ('Module ' + activeId));
    if (dom.modSubtitle) dom.modSubtitle.textContent = d ? (d.subtitle || '') : 'Module script not loaded yet. Other modules remain interactive.';
  }

  function syncModeDom() {
    var d = getActiveDemo();
    var hasR = demoHasReal(d);
    var hasS = demoHasSandbox(d);

    if (dom.modeBtns) {
      for (var i = 0; i < dom.modeBtns.length; i++) {
        var btn = dom.modeBtns[i];
        var m = btn.getAttribute('data-mode');
        btn.disabled = (m === 'real' && !hasR) || (m === 'sandbox' && !hasS);
        btn.classList.toggle('is-active', m === activeMode);
      }
    }

    if (dom.modeStatusPill) {
      dom.modeStatusPill.textContent = activeMode === 'real' ? 'REAL CAPTURE' : 'INTERACTIVE SANDBOX';
      dom.modeStatusPill.classList.toggle('is-real', activeMode === 'real');
      dom.modeStatusPill.classList.toggle('is-sandbox', activeMode === 'sandbox');
    }
  }

  function syncTransportDom() {
    if (dom.btnPlay) {
      dom.btnPlay.textContent = playing ? 'Pause' : 'Play';
    }
    if (dom.speedBtns) {
      for (var i = 0; i < dom.speedBtns.length; i++) {
        var sp = Number(dom.speedBtns[i].getAttribute('data-speed'));
        dom.speedBtns[i].classList.toggle('is-active', Math.abs(sp - speed) < 1e-6);
      }
    }
  }

  function syncTimelineDom() {
    var d = getActiveDemo();
    var st = getActiveState();
    var dur = resolveDuration(d, activeMode, st);

    if (dom.timeReadout) {
      if (dur > 0) {
        dom.timeReadout.textContent = simTime.toFixed(2) + ' s / ' + dur.toFixed(2) + ' s';
      } else {
        dom.timeReadout.textContent = simTime.toFixed(2) + ' s (live)';
      }
    }
    if (dom.scrubber && dom.scrubberFill) {
      if (dur > 0) {
        var pct = clamp(simTime / dur, 0, 1);
        dom.scrubber.disabled = false;
        dom.scrubber.value = String(Math.round(pct * 1000));
        dom.scrubberFill.style.width = (pct * 100).toFixed(2) + '%';
      } else {
        dom.scrubber.disabled = true;
        dom.scrubber.value = '0';
        dom.scrubberFill.style.width = '0%';
      }
    }
  }

  function controlVisibleInMode(ctrl, mode) {
    if (!ctrl || !ctrl.modes || ctrl.modes.length === 0) return true;
    return ctrl.modes.indexOf(mode) >= 0;
  }

  function renderControls() {
    if (!dom.controlsBar) return;
    clearEl(dom.controlsBar);

    var d = getActiveDemo();
    if (!d) {
      dom.controlsBar.appendChild(makeEl('div', 'controls-empty', 'No module loaded in this slot yet.'));
      return;
    }

    var ctrls = d.controls || [];
    var vals = demoControlValues[d.id] || {};
    var visibleCount = 0;

    for (var i = 0; i < ctrls.length; i++) {
      var c = ctrls[i];
      if (!controlVisibleInMode(c, activeMode)) continue;
      visibleCount++;

      if (c.type === 'slider') {
        buildSliderControl(c, vals[c.id]);
      } else if (c.type === 'toggle') {
        buildToggleControl(c, Boolean(vals[c.id]));
      } else if (c.type === 'select') {
        buildSelectControl(c, vals[c.id]);
      } else if (c.type === 'button') {
        buildButtonControl(c);
      }
    }

    if (visibleCount === 0) {
      var hint = activeMode === 'real' && demoHasSandbox(d)
        ? 'Real Capture playback active - use Play/Pause, Speed, or Timeline Scrubber above, or switch to Interactive Sandbox to adjust parameters.'
        : 'Use the toolbar transport controls or click directly on the canvas to interact with this module.';
      dom.controlsBar.appendChild(makeEl('div', 'controls-empty', hint));
    }
  }

  function buildSliderControl(c, curVal) {
    var card = makeEl('div', 'ctrl-card ctrl-card-slider');
    card.setAttribute('data-ctrl-id', c.id);

    var head = makeEl('div', 'ctrl-head');
    head.appendChild(makeEl('label', 'ctrl-label', c.label || c.id));
    var badge = makeEl('span', 'ctrl-val', formatSliderVal(c, curVal));
    head.appendChild(badge);
    card.appendChild(head);

    var input = document.createElement('input');
    input.type = 'range';
    input.className = 'ctrl-range';
    input.min = String(isFinite(c.min) ? c.min : 0);
    input.max = String(isFinite(c.max) ? c.max : 100);
    input.step = String(isFinite(c.step) ? c.step : 1);
    input.value = String(curVal !== undefined ? curVal : input.min);

    input.addEventListener('input', function () {
      var nv = Number(input.value);
      badge.textContent = formatSliderVal(c, nv);
      api.setControl(c.id, nv);
    });

    card.appendChild(input);
    dom.controlsBar.appendChild(card);
  }

  function buildToggleControl(c, curVal) {
    var card = makeEl('div', 'ctrl-card ctrl-card-toggle');
    card.setAttribute('data-ctrl-id', c.id);

    card.appendChild(makeEl('span', 'ctrl-label', c.label || c.id));

    var sw = makeEl('label', 'toggle-switch');
    var input = document.createElement('input');
    input.type = 'checkbox';
    input.checked = Boolean(curVal);
    var pill = makeEl('span', 'toggle-pill');
    var stateTxt = makeEl('span', 'toggle-state', input.checked ? (c.onLabel || 'ON') : (c.offLabel || 'OFF'));

    input.addEventListener('change', function () {
      var nv = Boolean(input.checked);
      stateTxt.textContent = nv ? (c.onLabel || 'ON') : (c.offLabel || 'OFF');
      api.setControl(c.id, nv);
    });

    sw.appendChild(input);
    sw.appendChild(pill);
    sw.appendChild(stateTxt);
    card.appendChild(sw);
    dom.controlsBar.appendChild(card);
  }

  function buildSelectControl(c, curVal) {
    var opts = (c.options || []).map(function (opt) {
      if (opt && typeof opt === 'object') {
        return { value: String(opt.value), rawValue: opt.value, label: String(opt.label !== undefined ? opt.label : opt.value) };
      }
      return { value: String(opt), rawValue: opt, label: String(opt) };
    });

    var card = makeEl('div', 'ctrl-card ctrl-card-select');
    card.setAttribute('data-ctrl-id', c.id);
    card.appendChild(makeEl('span', 'ctrl-label', c.label || c.id));

    if (opts.length <= 4) {
      var grp = makeEl('div', 'seg-group seg-compact');
      for (var i = 0; i < opts.length; i++) {
        (function (op) {
          var b = makeEl('button', 'seg-btn' + (String(curVal) === op.value ? ' is-active' : ''), op.label);
          b.type = 'button';
          b.setAttribute('data-opt-val', op.value);
          b.addEventListener('click', function () {
            api.setControl(c.id, op.rawValue);
          });
          grp.appendChild(b);
        })(opts[i]);
      }
      card.appendChild(grp);
    } else {
      var sel = makeEl('select', 'ctrl-select-native');
      for (var j = 0; j < opts.length; j++) {
        var oEl = document.createElement('option');
        oEl.value = opts[j].value;
        oEl.textContent = opts[j].label;
        if (String(curVal) === opts[j].value) oEl.selected = true;
        sel.appendChild(oEl);
      }
      sel.addEventListener('change', function () {
        var chosen = sel.value;
        for (var k = 0; k < opts.length; k++) {
          if (opts[k].value === chosen) {
            api.setControl(c.id, opts[k].rawValue);
            return;
          }
        }
        api.setControl(c.id, chosen);
      });
      card.appendChild(sel);
    }

    dom.controlsBar.appendChild(card);
  }

  function buildButtonControl(c) {
    var card = makeEl('div', 'ctrl-card ctrl-card-button');
    var cls = 'btn';
    if (c.accent === 'primary' || c.accent === 'cyan') cls += ' btn-primary';
    else if (c.accent === 'amber') cls += ' btn-amber';
    else if (c.accent === 'emerald') cls += ' btn-emerald';
    else if (c.accent === 'coral') cls += ' btn-coral';

    var btn = makeEl('button', cls, c.label || c.id);
    btn.type = 'button';
    btn.addEventListener('click', function () {
      var st = getActiveState();
      if (typeof c.onClick === 'function') {
        try {
          c.onClick(st, api);
        } catch (err) {
          console.error('[SHARK] button onClick error:', err);
        }
      }
      refreshDynamicCard();
      refreshMetrics();
      dirtyFrame = true;
    });
    card.appendChild(btn);
    dom.controlsBar.appendChild(card);
  }

  function syncControlWidgetDom(ctrlId, val) {
    if (!dom.controlsBar) return;
    var card = dom.controlsBar.querySelector('[data-ctrl-id="' + ctrlId + '"]');
    if (!card) return;
    var d = getActiveDemo();
    var ctrl = null;
    if (d && d.controls) {
      for (var i = 0; i < d.controls.length; i++) {
        if (d.controls[i].id === ctrlId) {
          ctrl = d.controls[i];
          break;
        }
      }
    }
    if (!ctrl) return;

    if (ctrl.type === 'slider') {
      var rng = card.querySelector('input[type="range"]');
      var badge = card.querySelector('.ctrl-val');
      if (rng) rng.value = String(val);
      if (badge) badge.textContent = formatSliderVal(ctrl, val);
    } else if (ctrl.type === 'toggle') {
      var cb = card.querySelector('input[type="checkbox"]');
      var stTxt = card.querySelector('.toggle-state');
      if (cb) cb.checked = Boolean(val);
      if (stTxt) stTxt.textContent = val ? (ctrl.onLabel || 'ON') : (ctrl.offLabel || 'OFF');
    } else if (ctrl.type === 'select') {
      var sel = card.querySelector('select');
      if (sel) {
        sel.value = String(val);
      } else {
        var btns = card.querySelectorAll('.seg-btn');
        for (var j = 0; j < btns.length; j++) {
          btns[j].classList.toggle('is-active', btns[j].getAttribute('data-opt-val') === String(val));
        }
      }
    }
  }

  function renderExplainerAndProvenance() {
    var d = getActiveDemo();
    var exp = (d && d.explainer) || {};

    if (dom.explainerPhysics) {
      clearEl(dom.explainerPhysics);
      var paras = exp.physics || exp.summary || [];
      if (typeof paras === 'string') paras = [paras];
      if (paras.length === 0) {
        paras = ['Interactive physics visualization grounded in SHARK alpha/v2 (ebd6b198b) and ref_v4_3 telemetry.'];
      }
      for (var i = 0; i < paras.length; i++) {
        dom.explainerPhysics.appendChild(makeEl('p', '', paras[i]));
      }
    }

    if (dom.explainerWatch) {
      clearEl(dom.explainerWatch);
      var watches = exp.whatToWatch || [];
      if (typeof watches === 'string') watches = [watches];
      if (watches.length === 0) {
        watches = ['Toggle between Real Capture and Interactive Sandbox to compare live telemetry against controlled perturbations.'];
      }
      for (var j = 0; j < watches.length; j++) {
        dom.explainerWatch.appendChild(makeEl('li', '', watches[j]));
      }
    }

    if (dom.codeRefs) {
      clearEl(dom.codeRefs);
      var refs = exp.codeRefs || exp.symbols || [];
      for (var k = 0; k < refs.length; k++) {
        dom.codeRefs.appendChild(makeEl('span', 'code-ref-pill', refs[k]));
      }
    }

    if (dom.docLinks) {
      clearEl(dom.docLinks);
      var links = exp.links && exp.links.length > 0 ? exp.links : [
        { label: 'Human Physics Guide', href: '../HUMAN_PHYSICS_GUIDE.md' },
        { label: 'Architecture Index', href: '../README.md' }
      ];
      for (var m = 0; m < links.length; m++) {
        var a = makeEl('a', 'doc-link', links[m].label + ' ->');
        a.href = links[m].href;
        dom.docLinks.appendChild(a);
      }
    }
  }

  function refreshDynamicCard() {
    if (!dom.dynamicCard) return;
    var d = getActiveDemo();
    if (!d || typeof d.getDynamicCard !== 'function') {
      dom.dynamicCard.classList.add('is-hidden');
      clearEl(dom.dynamicCard);
      return;
    }

    var card = null;
    try {
      card = d.getDynamicCard(getActiveState(), api);
    } catch (err) {
      console.error('[SHARK] getDynamicCard error:', err);
    }

    if (!card) {
      dom.dynamicCard.classList.add('is-hidden');
      clearEl(dom.dynamicCard);
      return;
    }

    clearEl(dom.dynamicCard);
    dom.dynamicCard.classList.remove('is-hidden');
    dom.dynamicCard.style.borderLeftColor = card.accent || card.color || PALETTE.cyan;

    var head = makeEl('div', 'dyn-head');
    var titleBox = makeEl('div', '');
    if (card.title) titleBox.appendChild(makeEl('h4', 'dyn-title', card.title));
    if (card.subtitle) titleBox.appendChild(makeEl('div', 'dyn-sub', card.subtitle));
    head.appendChild(titleBox);
    if (card.badge) {
      var bPill = makeEl('span', 'cat-badge', card.badge);
      if (card.accent || card.color) {
        bPill.style.color = card.accent || card.color;
        bPill.style.borderColor = alphaColor(card.accent || card.color, 0.45);
      }
      head.appendChild(bPill);
    }
    dom.dynamicCard.appendChild(head);

    if (card.summary) {
      dom.dynamicCard.appendChild(makeEl('p', 'dyn-summary', card.summary));
    }
    if (card.decision) {
      dom.dynamicCard.appendChild(makeEl('div', 'dyn-decision', card.decision));
    }

    if (card.kv && card.kv.length > 0) {
      var kvGrid = makeEl('div', 'dyn-kv');
      for (var i = 0; i < card.kv.length; i++) {
        var item = makeEl('div', 'dyn-kv-item');
        item.appendChild(makeEl('div', 'dyn-kv-k', card.kv[i].k || card.kv[i].label || ''));
        item.appendChild(makeEl('div', 'dyn-kv-v', card.kv[i].v || card.kv[i].value || ''));
        kvGrid.appendChild(item);
      }
      dom.dynamicCard.appendChild(kvGrid);
    }

    if (card.bullets && card.bullets.length > 0) {
      var ul = makeEl('ul', 'dyn-bullets');
      for (var j = 0; j < card.bullets.length; j++) {
        ul.appendChild(makeEl('li', '', card.bullets[j]));
      }
      dom.dynamicCard.appendChild(ul);
    }

    var actions = [];
    if (card.jumpToModule) {
      actions.push({
        label: card.jumpLabel || ('Jump to Module ' + card.jumpToModule + ' ->'),
        accent: 'primary',
        jumpToModule: card.jumpToModule
      });
    }
    if (card.actions && card.actions.length > 0) {
      for (var a = 0; a < card.actions.length; a++) {
        actions.push(card.actions[a]);
      }
    }

    if (actions.length > 0) {
      var actRow = makeEl('div', 'dyn-actions');
      for (var m = 0; m < actions.length; m++) {
        (function (act) {
          var cls = 'btn' + (act.accent === 'primary' ? ' btn-primary' : (act.accent ? ' btn-' + act.accent : ''));
          var btn = makeEl('button', cls, act.label || 'Open');
          btn.type = 'button';
          btn.addEventListener('click', function () {
            if (act.jumpToModule) {
              goToModule(act.jumpToModule);
            } else if (typeof act.onClick === 'function') {
              act.onClick(getActiveState(), api);
              refreshDynamicCard();
              refreshMetrics();
              dirtyFrame = true;
            }
          });
          actRow.appendChild(btn);
        })(actions[m]);
      }
      dom.dynamicCard.appendChild(actRow);
    }
  }

  function refreshMetrics() {
    if (!dom.metricsGrid) return;
    var d = getActiveDemo();
    var metrics = [];
    if (d && typeof d.getMetrics === 'function') {
      try {
        var res = d.getMetrics(getActiveState(), api);
        if (Array.isArray(res)) metrics = res;
      } catch (err) {
        console.error('[SHARK] getMetrics error:', err);
      }
    }

    clearEl(dom.metricsGrid);
    if (metrics.length === 0) {
      metrics = [
        { label: 'Engine Baseline', value: 'alpha/v2', note: 'ebd6b198b Java-only', color: PALETTE.cyan },
        { label: 'Offline Reference', value: 'ref_v4_3', note: '42/42 continuous corpus', color: PALETTE.emerald }
      ];
    }

    for (var i = 0; i < metrics.length; i++) {
      var m = metrics[i];
      var tile = makeEl('div', 'metric-tile');
      tile.style.borderLeftColor = m.color || PALETTE.cyan;
      tile.appendChild(makeEl('div', 'metric-label', m.label || ''));
      tile.appendChild(makeEl('div', 'metric-value', m.value !== undefined ? String(m.value) : '-'));
      if (m.note) {
        tile.appendChild(makeEl('div', 'metric-note', m.note));
      }
      dom.metricsGrid.appendChild(tile);
    }
  }

  /* ==================== Navigation & Mode Transitions ==================== */

  function setModeInternal(newMode) {
    var d = getActiveDemo();
    if (!d) return;
    if (newMode === 'real' && !demoHasReal(d)) return;
    if (newMode === 'sandbox' && !demoHasSandbox(d)) return;
    if (newMode !== 'real' && newMode !== 'sandbox') return;
    if (newMode === activeMode) return;

    activeMode = newMode;
    simTime = 0;
    var st = getActiveState();
    if (typeof d.onModeChange === 'function') {
      try {
        d.onModeChange(activeMode, st, api);
      } catch (err) {
        console.error('[SHARK] onModeChange error:', err);
      }
    }
    syncModeDom();
    renderControls();
    syncTimelineDom();
    refreshDynamicCard();
    refreshMetrics();
    dirtyFrame = true;
  }

  function resetActiveModule() {
    var d = getActiveDemo();
    simTime = 0;
    if (d) {
      initControlDefaults(d);
      var st = getActiveState();
      if (typeof d.onReset === 'function') {
        try {
          d.onReset(st, api);
        } catch (err) {
          console.error('[SHARK] onReset error:', err);
        }
      }
    }
    renderControls();
    syncTimelineDom();
    refreshDynamicCard();
    refreshMetrics();
    dirtyFrame = true;
  }

  function goToModule(id) {
    var numId = parseInt(id, 10);
    if (!isFinite(numId) || numId < 1) numId = 1;
    activeId = numId;

    var targetHash = '#mod-' + activeId;
    if (global.location.hash !== targetHash) {
      suppressHashEvent = true;
      try {
        global.location.hash = targetHash;
      } catch (e) {
        /* ignore restricted hash write */
      }
      setTimeout(function () { suppressHashEvent = false; }, 0);
    }

    var d = getActiveDemo();
    activeMode = resolveDefaultMode(d);
    simTime = 0;
    playing = d && d.autoPlay === false ? false : true;
    lastRenderErrorKey = '';

    if (d) {
      ensureDemoState(d);
      if (typeof d.onReset === 'function') {
        try {
          d.onReset(demoStates[d.id], api);
        } catch (err) {
          console.error('[SHARK] onReset error:', err);
        }
      }
    }

    api.setCursor('default');
    syncSidebarActive();
    syncHeaderDom();
    syncModeDom();
    syncTransportDom();
    renderControls();
    renderExplainerAndProvenance();
    syncTimelineDom();
    refreshDynamicCard();
    refreshMetrics();
    dirtyFrame = true;
    renderCurrentFrame(0);
  }

  /* ==================== Canvas Sizing & Frame Loop ==================== */

  function resizeCanvas() {
    if (!dom.canvas || !dom.stageWrap) return;
    var rect = dom.stageWrap.getBoundingClientRect();
    var w = Math.max(100, Math.floor(rect.width));
    var h = Math.max(100, Math.floor(rect.height));
    var dpr = Math.min(global.devicePixelRatio || 1, 2);

    if (w !== canvasW || h !== canvasH || dpr !== canvasDpr) {
      canvasW = w;
      canvasH = h;
      canvasDpr = dpr;
      dom.canvas.width = Math.round(w * dpr);
      dom.canvas.height = Math.round(h * dpr);
      dirtyFrame = true;
    }
  }

  function renderPlaceholder(ctx, w, h, modId) {
    clear(ctx, w, h);
    var box = panel(ctx, 20, 20, w - 40, h - 40, 'Module ' + pad2(modId) + ' - Pending Script', 'SHARK Explorer Shell Ready');
    ctx.save();
    ctx.font = '600 15px ' + FONT_SANS;
    ctx.fillStyle = PALETTE.text;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('Module ' + modId + ' demo script has not been registered yet.', box.x + box.w * 0.5, box.y + box.h * 0.44);
    ctx.font = '500 12px ' + FONT_MONO;
    ctx.fillStyle = PALETTE.muted;
    ctx.fillText('Expected window.SHARK_EXPLORER.registerDemo({ id: ' + modId + ', ... })', box.x + box.w * 0.5, box.y + box.h * 0.54);
    ctx.restore();
  }

  function renderErrorBanner(ctx, w, h, modId, err) {
    clear(ctx, w, h);
    var box = panel(ctx, 20, 20, w - 40, h - 40, 'Module ' + pad2(modId) + ' Render Notice', 'Safe Fallback');
    ctx.save();
    ctx.font = '600 14px ' + FONT_SANS;
    ctx.fillStyle = PALETTE.coral;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText('Render exception caught cleanly (other modules unaffected):', box.x + 12, box.y + 18);
    ctx.font = '500 12px ' + FONT_MONO;
    ctx.fillStyle = PALETTE.text;
    wrapText(ctx, String(err && err.message ? err.message : err), box.x + 12, box.y + 44, box.w - 24, 18);
    ctx.restore();
  }

  function renderCurrentFrame(dt) {
    if (!dom.ctx) return;
    var ctx = dom.ctx;
    ctx.setTransform(canvasDpr, 0, 0, canvasDpr, 0, 0);

    var d = getActiveDemo();
    if (!d || typeof d.render !== 'function') {
      renderPlaceholder(ctx, canvasW, canvasH, activeId);
      dirtyFrame = false;
      return;
    }

    try {
      d.render(ctx, canvasW, canvasH, simTime, dt, getActiveState(), api);
    } catch (err) {
      var errKey = activeId + ':' + activeMode + ':' + String(err && err.message ? err.message : err);
      if (errKey !== lastRenderErrorKey) {
        lastRenderErrorKey = errKey;
        console.error('[SHARK] render error in module ' + activeId + ':', err);
      }
      renderErrorBanner(ctx, canvasW, canvasH, activeId, err);
    }
    dirtyFrame = false;
  }

  function onAnimationFrame(nowMs) {
    rafId = global.requestAnimationFrame(onAnimationFrame);

    if (!lastFrameMs) {
      lastFrameMs = nowMs;
    }
    var rawDt = (nowMs - lastFrameMs) * 0.001;
    lastFrameMs = nowMs;

    var dt = 0;
    var shouldRender = dirtyFrame;

    if (playing && !document.hidden) {
      dt = clamp(rawDt, 0, 0.05) * speed;
      var d = getActiveDemo();
      var st = getActiveState();
      var dur = resolveDuration(d, activeMode, st);
      if (dur > 0) {
        simTime = (simTime + dt) % dur;
      } else {
        simTime += dt;
      }
      shouldRender = true;
    }

    if (shouldRender && !document.hidden) {
      renderCurrentFrame(dt);
    }

    if (playing && !document.hidden && (nowMs - lastUiSyncMs) >= 66) {
      lastUiSyncMs = nowMs;
      syncTimelineDom();
      var activeDemo = getActiveDemo();
      if (activeDemo && typeof activeDemo.getMetrics === 'function') {
        refreshMetrics();
      }
    }
  }

  /* ==================== Event Wiring & Boot ==================== */

  function parseHashModuleId() {
    var h = String(global.location.hash || '');
    var m = h.match(/^#mod-(\d+)$/i);
    if (m) {
      var n = parseInt(m[1], 10);
      if (isFinite(n) && n >= 1) return n;
    }
    return 1;
  }

  function canvasCoords(ev) {
    var rect = dom.canvas.getBoundingClientRect();
    return {
      x: ev.clientX - rect.left,
      y: ev.clientY - rect.top
    };
  }

  function wireEvents() {
    var i;
    for (i = 0; i < dom.modeBtns.length; i++) {
      dom.modeBtns[i].addEventListener('click', function (ev) {
        setModeInternal(ev.currentTarget.getAttribute('data-mode'));
      });
    }

    for (i = 0; i < dom.speedBtns.length; i++) {
      dom.speedBtns[i].addEventListener('click', function (ev) {
        var sp = Number(ev.currentTarget.getAttribute('data-speed'));
        if (isFinite(sp) && sp > 0) {
          speed = sp;
          syncTransportDom();
        }
      });
    }

    if (dom.btnPlay) {
      dom.btnPlay.addEventListener('click', function () {
        playing = !playing;
        syncTransportDom();
        dirtyFrame = true;
      });
    }

    if (dom.btnReset) {
      dom.btnReset.addEventListener('click', function () {
        resetActiveModule();
      });
    }

    if (dom.scrubber) {
      dom.scrubber.addEventListener('input', function () {
        var d = getActiveDemo();
        var st = getActiveState();
        var dur = resolveDuration(d, activeMode, st);
        if (dur > 0) {
          var frac = clamp(Number(dom.scrubber.value) / 1000, 0, 1);
          simTime = frac * dur;
          syncTimelineDom();
          refreshMetrics();
          dirtyFrame = true;
          renderCurrentFrame(0);
        }
      });
    }

    if (dom.canvas) {
      dom.canvas.addEventListener('pointerdown', function (ev) {
        var d = getActiveDemo();
        if (d && typeof d.onPointerDown === 'function') {
          var pt = canvasCoords(ev);
          try {
            d.onPointerDown(pt.x, pt.y, getActiveState(), api);
          } catch (err) {
            console.error('[SHARK] onPointerDown error:', err);
          }
          refreshDynamicCard();
          refreshMetrics();
          dirtyFrame = true;
          renderCurrentFrame(0);
        }
      });

      dom.canvas.addEventListener('pointermove', function (ev) {
        var d = getActiveDemo();
        if (d && typeof d.onPointerMove === 'function') {
          var pt = canvasCoords(ev);
          try {
            d.onPointerMove(pt.x, pt.y, getActiveState(), api);
          } catch (err) {
            console.error('[SHARK] onPointerMove error:', err);
          }
          dirtyFrame = true;
          if (!playing) {
            renderCurrentFrame(0);
          }
        }
      });

      dom.canvas.addEventListener('pointerup', function (ev) {
        var d = getActiveDemo();
        if (d && typeof d.onPointerUp === 'function') {
          var pt = canvasCoords(ev);
          try {
            d.onPointerUp(pt.x, pt.y, getActiveState(), api);
          } catch (err) {
            console.error('[SHARK] onPointerUp error:', err);
          }
          dirtyFrame = true;
        }
      });

      dom.canvas.addEventListener('pointerleave', function () {
        var d = getActiveDemo();
        if (d && typeof d.onPointerLeave === 'function') {
          try {
            d.onPointerLeave(getActiveState(), api);
          } catch (err) {
            console.error('[SHARK] onPointerLeave error:', err);
          }
          dirtyFrame = true;
          if (!playing) {
            renderCurrentFrame(0);
          }
        }
      });
    }

    global.addEventListener('hashchange', function () {
      if (suppressHashEvent) return;
      var target = parseHashModuleId();
      if (target !== activeId) {
        goToModule(target);
      }
    });

    document.addEventListener('visibilitychange', function () {
      if (!document.hidden) {
        lastFrameMs = 0;
        dirtyFrame = true;
      }
    });

    if (typeof global.ResizeObserver === 'function' && dom.stageWrap) {
      var ro = new global.ResizeObserver(function () {
        resizeCanvas();
        renderCurrentFrame(0);
      });
      ro.observe(dom.stageWrap);
    } else {
      global.addEventListener('resize', function () {
        resizeCanvas();
        renderCurrentFrame(0);
      });
    }
  }

  function registerDemo(def) {
    if (!def || !isFinite(Number(def.id))) {
      console.error('[SHARK] registerDemo requires numeric id');
      return;
    }
    var id = Number(def.id);
    def.id = id;
    demos[id] = def;
    if (booted) {
      renderSidebar();
      if (id === activeId) {
        goToModule(id);
      }
    }
  }

  function boot() {
    if (booted) return;
    booted = true;

    dom.nav = document.getElementById('module-nav');
    dom.modNumPill = document.getElementById('mod-num-pill');
    dom.modBadge = document.getElementById('mod-badge');
    dom.modTitle = document.getElementById('mod-title');
    dom.modSubtitle = document.getElementById('mod-subtitle');
    dom.modeBtns = document.querySelectorAll('#mode-toggle .seg-btn');
    dom.speedBtns = document.querySelectorAll('#speed-toggle .seg-btn');
    dom.btnPlay = document.getElementById('btn-play');
    dom.btnReset = document.getElementById('btn-reset');
    dom.timeReadout = document.getElementById('time-readout');
    dom.scrubber = document.getElementById('timeline-scrubber');
    dom.scrubberFill = document.getElementById('scrubber-fill');
    dom.modeStatusPill = document.getElementById('mode-status-pill');
    dom.stageWrap = document.getElementById('stage-wrap');
    dom.canvas = document.getElementById('stage-canvas');
    dom.ctx = dom.canvas ? dom.canvas.getContext('2d') : null;
    dom.controlsBar = document.getElementById('controls-bar');
    dom.dynamicCard = document.getElementById('dynamic-card');
    dom.explainerPhysics = document.getElementById('explainer-physics');
    dom.explainerWatch = document.getElementById('explainer-watch');
    dom.metricsGrid = document.getElementById('metrics-grid');
    dom.codeRefs = document.getElementById('code-refs');
    dom.docLinks = document.getElementById('doc-links');

    renderSidebar();
    wireEvents();
    resizeCanvas();

    var initialId = parseHashModuleId();
    goToModule(initialId);

    if (!rafId) {
      rafId = global.requestAnimationFrame(onAnimationFrame);
    }
  }

  global.SHARK_EXPLORER = {
    palette: PALETTE,
    demos: demos,
    math: MATH,
    draw: DRAW,
    registerDemo: registerDemo,
    goToModule: goToModule,
    boot: boot
  };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})(window);

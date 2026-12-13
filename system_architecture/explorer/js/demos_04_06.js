/* SHARK alpha/v2 Interactive Physics Explorer - Modules 4, 5, and 6
 * Code-verified against SlimeVR-Server alpha/v2 @ ebd6b198b and ref_v4_3.
 * Pure classic IIFE: 100% ASCII, zero ES modules, zero fetch, zero external URLs.
 */
(function () {
  'use strict';

  var E = window.SHARK_EXPLORER;
  if (!E || typeof E.registerDemo !== 'function') {
    return;
  }

  var P = E.palette;
  var M = E.math;
  var D = E.draw;

  var FONT_SANS = 'system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif';
  var FONT_MONO = 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace';

  /* ==================== Shared Drawing Helpers ==================== */

  function fmtSigned(v, dec) {
    if (!isFinite(v)) return '0.0';
    var d = isFinite(dec) ? dec : 1;
    var s = Math.abs(v) < Math.pow(10, -d) * 0.5 ? 0 : v;
    return (s >= 0 ? '+' : '') + s.toFixed(d);
  }

  function drawMeterBar(ctx, x, y, w, h, frac, color, bg) {
    var f = M.clamp(isFinite(frac) ? frac : 0, 0, 1);
    ctx.save();
    D.roundRect(ctx, x, y, w, h, Math.min(4, h * 0.5));
    ctx.fillStyle = bg || 'rgba(8, 13, 25, 0.78)';
    ctx.fill();
    ctx.strokeStyle = P.panelBorder;
    ctx.lineWidth = 1;
    ctx.stroke();

    if (f > 0.002) {
      var fw = Math.max(h * 0.5, (w - 2) * f);
      D.roundRect(ctx, x + 1, y + 1, Math.min(w - 2, fw), Math.max(1, h - 2), Math.min(3, (h - 2) * 0.5));
      ctx.fillStyle = color || P.cyan;
      ctx.fill();
    }
    ctx.restore();
  }

  function drawText(ctx, text, x, y, opts) {
    var o = opts || {};
    ctx.save();
    ctx.font = o.font || ('600 11px ' + FONT_MONO);
    ctx.fillStyle = o.color || P.text;
    ctx.textAlign = o.align || 'left';
    ctx.textBaseline = o.baseline || 'middle';
    ctx.fillText(String(text), x, y);
    ctx.restore();
  }

  function drawCompassGrid(ctx, cx, cy, rad, rings, maxVal, unitLabel) {
    ctx.save();
    ctx.fillStyle = 'rgba(8, 13, 25, 0.62)';
    ctx.beginPath();
    ctx.arc(cx, cy, rad, 0, Math.PI * 2);
    ctx.fill();

    var i;
    for (i = 1; i <= rings; i++) {
      var r = (rad * i) / rings;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.strokeStyle = i === rings ? P.panelBorder : P.grid;
      ctx.lineWidth = i === rings ? 1.2 : 1;
      if (i < rings) ctx.setLineDash([3, 3]);
      else ctx.setLineDash([]);
      ctx.stroke();
    }
    ctx.setLineDash([]);

    ctx.beginPath();
    ctx.moveTo(cx - rad, cy);
    ctx.lineTo(cx + rad, cy);
    ctx.moveTo(cx, cy - rad);
    ctx.lineTo(cx, cy + rad);
    ctx.strokeStyle = P.grid;
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.font = '500 9.5px ' + FONT_MONO;
    ctx.fillStyle = P.muted;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText('+Z fwd', cx, cy - rad - 3);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText('+X', cx + rad + 4, cy);

    if (maxVal && unitLabel) {
      ctx.textAlign = 'left';
      ctx.textBaseline = 'bottom';
      ctx.fillText('R=' + maxVal.toFixed(0) + ' ' + unitLabel, cx - rad - 4, cy + rad + 2);
    }
    ctx.restore();
  }

  function drawVectorPairLabels(ctx, box, cx, cy, vx1, vy1, lbl1, col1, vx2, vy2, lbl2, col2) {
    var tx1 = cx + vx1;
    var ty1 = cy + vy1;
    var tx2 = cx + vx2;
    var ty2 = cy + vy2;
    var len1 = Math.hypot(vx1, vy1) || 1;
    var len2 = Math.hypot(vx2, vy2) || 1;
    var lx1 = tx1 + (vx1 / len1) * 14;
    var ly1 = ty1 + (vy1 / len1) * 14;
    var lx2 = tx2 + (vx2 / len2) * 14;
    var ly2 = ty2 + (vy2 / len2) * 14;

    if (Math.hypot(lx1 - lx2, ly1 - ly2) < 34) {
      var mx = (vx1 + vx2) * 0.5;
      var my = (vy1 + vy2) * 0.5;
      var mLen = Math.hypot(mx, my) || 1;
      var px = -my / mLen;
      var py = mx / mLen;
      lx1 = tx1 + (mx / mLen) * 12 + px * 16;
      ly1 = ty1 + (my / mLen) * 12 + py * 14;
      lx2 = tx2 + (mx / mLen) * 12 - px * 16;
      ly2 = ty2 + (my / mLen) * 12 - py * 14;
      if (Math.abs(ly1 - ly2) < 13) {
        ly1 -= 8;
        ly2 += 8;
      }
    }

    var minX = box.x + 28;
    var maxX = box.x + box.w - 28;
    var minY = box.y + 22;
    var maxY = box.y + box.h - 14;
    lx1 = M.clamp(lx1, minX, maxX);
    ly1 = M.clamp(ly1, minY, maxY);
    lx2 = M.clamp(lx2, minX, maxX);
    ly2 = M.clamp(ly2, minY, maxY);
    if (Math.abs(lx1 - lx2) < 36 && Math.abs(ly1 - ly2) < 13) {
      if (ly1 <= ly2) {
        ly1 = Math.max(minY, ly2 - 14);
      } else {
        ly2 = Math.max(minY, ly1 - 14);
      }
    }

    drawText(ctx, lbl1, lx1, ly1, { font: '700 10px ' + FONT_MONO, color: col1, align: 'center' });
    drawText(ctx, lbl2, lx2, ly2, { font: '700 10px ' + FONT_MONO, color: col2, align: 'center' });
  }

  /* ==================== MODULE 4: Walking & Knee-Raise Heading ==================== */

  function buildMod4Cache(sig) {
    if (!sig || !sig.t_s || sig.t_s.length < 2) {
      return null;
    }
    var n = sig.t_s.length;
    var t0 = sig.t_s[0];
    var tRel = new Array(n);
    var resRaw = new Array(n);
    var resRef = new Array(n);
    var maxAx = 1;
    var maxRes = 0.5;
    var i;
    for (i = 0; i < n; i++) {
      tRel[i] = sig.t_s[i] - t0;
      var rx = sig.a_th_raw_x[i] - sig.a_sh_raw_x[i];
      var rz = sig.a_th_raw_z[i] - sig.a_sh_raw_z[i];
      var fx = sig.a_th_ref_x[i] - sig.a_sh_ref_x[i];
      var fz = sig.a_th_ref_z[i] - sig.a_sh_ref_z[i];
      resRaw[i] = Math.hypot(rx, rz);
      resRef[i] = Math.hypot(fx, fz);
      maxAx = Math.max(
        maxAx,
        Math.abs(sig.a_th_raw_x[i]),
        Math.abs(sig.a_sh_raw_x[i]),
        Math.abs(sig.a_th_ref_x[i]),
        Math.abs(sig.a_sh_ref_x[i])
      );
      maxRes = Math.max(maxRes, resRaw[i], resRef[i]);
    }
    return {
      sig: sig,
      t0: t0,
      dur: tRel[n - 1],
      tRel: tRel,
      resRaw: resRaw,
      resRef: resRef,
      maxAx: Math.ceil(maxAx * 1.1),
      maxRes: Math.ceil(maxRes * 1.15 * 2) * 0.5
    };
  }

  function evalMod4Sandbox(t, driftDeg, regime) {
    var phase;
    var hipAngle;
    var kneeBend;
    var aFwd;
    var aLat;
    var eFwd;
    if (regime === 'walk') {
      phase = t * 2.0 * Math.PI * 0.95;
      hipAngle = 0.44 * Math.sin(phase);
      kneeBend = 0.22 + 0.52 * Math.max(0, -Math.cos(phase + 0.35));
      aFwd = 3.2 * Math.cos(phase) + 0.7 * Math.sin(2 * phase);
      aLat = 0.62 * Math.sin(phase * 0.5 + 0.4);
      eFwd = 0.84;
    } else if (regime === 'knee_raise') {
      phase = t * 2.0 * Math.PI * 0.78;
      var lift = 0.5 - 0.5 * Math.cos(phase);
      hipAngle = 1.05 * lift;
      kneeBend = 1.25 * lift;
      aFwd = 2.65 * Math.sin(phase) + 0.55 * Math.cos(2 * phase);
      aLat = 0.58 * Math.sin(phase + 0.9);
      eFwd = 0.76;
    } else {
      phase = t * 2.0 * Math.PI * 0.42;
      hipAngle = 0.04 * Math.sin(phase);
      kneeBend = 0.05 + 0.03 * Math.sin(phase);
      aFwd = 0.16 * Math.sin(phase + 0.6);
      aLat = 0.92 * Math.cos(phase);
      eFwd = 0.048;
    }
    var sagittal = M.smoothstep(0.10, 0.26, eFwd);
    return {
      hipAngle: hipAngle,
      kneeBend: kneeBend,
      aThX: aLat,
      aThZ: aFwd,
      eFwd: eFwd,
      sagittal: sagittal
    };
  }

  function renderMod4Real(ctx, w, h, t, state, api) {
    var cache = state.cache;
    if (!cache) {
      cache = buildMod4Cache(api.signals.knee_heading);
      state.cache = cache;
    }
    if (!cache) {
      D.panel(ctx, 10, 10, w - 20, h - 20, 'Module 4 - Missing knee_heading Signal', 'Check real_signals.js');
      return;
    }

    var sig = cache.sig;
    var aligned = Boolean(api.getControl('apply_align'));
    var tClamped = M.clamp(t, 0, cache.dur);
    var tAbs = cache.t0 + tClamped;

    var thX = M.sampleSeries(cache.tRel, aligned ? sig.a_th_ref_x : sig.a_th_raw_x, tClamped);
    var thZ = M.sampleSeries(cache.tRel, aligned ? sig.a_th_ref_z : sig.a_th_raw_z, tClamped);
    var shX = M.sampleSeries(cache.tRel, aligned ? sig.a_sh_ref_x : sig.a_sh_raw_x, tClamped);
    var shZ = M.sampleSeries(cache.tRel, aligned ? sig.a_sh_ref_z : sig.a_sh_raw_z, tClamped);
    var instRes = Math.hypot(thX - shX, thZ - shZ);

    state.lastReal = {
      aligned: aligned,
      tAbs: tAbs,
      instRes: instRes,
      thMag: Math.hypot(thX, thZ),
      shMag: Math.hypot(shX, shZ)
    };

    var pad = 10;
    var gap = 10;
    var leftW = Math.round((w - pad * 2 - gap) * 0.45);
    var rightW = w - pad * 2 - gap - leftW;
    var panelH = h - pad * 2;

    var leftBox = D.panel(
      ctx,
      pad,
      pad,
      leftW,
      panelH,
      'Knee Accel Compass (L_TH vs L_SH)',
      aligned ? 'Aligned (r=0.9453)' : 'Raw (15.51 deg)'
    );

    var footerH = 66;
    var compassAreaH = leftBox.h - footerH;
    var rad = Math.max(56, Math.min(leftBox.w * 0.36, compassAreaH * 0.40));
    var cx = leftBox.x + leftBox.w * 0.5;
    var cy = leftBox.y + compassAreaH * 0.5 + 4;
    var scaleMax = 6.0;
    var pxPerUnit = rad / scaleMax;

    drawCompassGrid(ctx, cx, cy, rad, 3, scaleMax, 'm/s^2');

    // Subtle 0.65 s vector trail
    var trailSteps = 14;
    var k;
    ctx.save();
    for (k = 1; k <= trailSteps; k++) {
      var tt = Math.max(0, tClamped - (trailSteps - k) * 0.048);
      var alpha = (k / trailSteps) * 0.32;
      var ttx = M.sampleSeries(cache.tRel, aligned ? sig.a_th_ref_x : sig.a_th_raw_x, tt);
      var ttz = M.sampleSeries(cache.tRel, aligned ? sig.a_th_ref_z : sig.a_th_raw_z, tt);
      var tsx = M.sampleSeries(cache.tRel, aligned ? sig.a_sh_ref_x : sig.a_sh_raw_x, tt);
      var tsz = M.sampleSeries(cache.tRel, aligned ? sig.a_sh_ref_z : sig.a_sh_raw_z, tt);
      ctx.fillStyle = D.alphaColor(P.cyan, alpha);
      ctx.beginPath();
      ctx.arc(cx + ttx * pxPerUnit, cy - ttz * pxPerUnit, 2.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = D.alphaColor(aligned ? P.emerald : P.amber, alpha);
      ctx.beginPath();
      ctx.arc(cx + tsx * pxPerUnit, cy - tsz * pxPerUnit, 2.2, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();

    var thPxX = M.clamp(thX * pxPerUnit, -rad * 1.05, rad * 1.05);
    var thPxY = M.clamp(-thZ * pxPerUnit, -rad * 1.05, rad * 1.05);
    var shPxX = M.clamp(shX * pxPerUnit, -rad * 1.05, rad * 1.05);
    var shPxY = M.clamp(-shZ * pxPerUnit, -rad * 1.05, rad * 1.05);

    var shCol = aligned ? P.emerald : P.amber;
    D.drawVector(ctx, cx, cy, thPxX, thPxY, P.cyan, '', { width: 2.6 });
    D.drawVector(ctx, cx, cy, shPxX, shPxY, shCol, '', { width: 2.6 });
    drawVectorPairLabels(
      ctx,
      { x: leftBox.x, y: leftBox.y + 18, w: leftBox.w, h: compassAreaH - 18 },
      cx,
      cy,
      thPxX,
      thPxY,
      'L_TH',
      P.cyan,
      shPxX,
      shPxY,
      'L_SH',
      shCol
    );

    if (Math.hypot(shPxX - thPxX, shPxY - thPxY) >= 5) {
      D.drawArrow(ctx, cx + thPxX, cy + thPxY, cx + shPxX, cy + shPxY, P.coral, 2.0, 7);
    }

    // Top-left legend inside compass panel
    D.drawLegend(ctx, leftBox.x + 2, leftBox.y, [
      { label: 'L_TH', color: P.cyan },
      { label: 'L_SH', color: shCol },
      { label: 'Resid', color: P.coral }
    ], { itemGap: 10, fontSize: 10 });

    // Bottom summary strip inside left panel
    var fY = leftBox.y + leftBox.h - footerH;
    ctx.save();
    D.roundRect(ctx, leftBox.x, fY, leftBox.w, footerH, 7);
    ctx.fillStyle = 'rgba(8, 13, 25, 0.72)';
    ctx.fill();
    ctx.strokeStyle = P.grid;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.restore();

    D.drawBadge(
      ctx,
      leftBox.x + 8,
      fY + 8,
      aligned ? 'S^1 ALIGNED: +17.72 deg est | r = 0.9453' : 'RAW DRIFTED: 15.51 deg split | r = 0.9011',
      aligned ? P.emerald : P.amber,
      'left'
    );
    drawText(
      ctx,
      't=' + tAbs.toFixed(2) + 's  |a_th - a_sh|=' + instRes.toFixed(2) + ' m/s^2',
      leftBox.x + 10,
      fY + 38,
      { font: '500 10.5px ' + FONT_MONO, color: P.text }
    );
    drawText(
      ctx,
      'Window RMS: ' + (aligned ? '0.435 m/s^2 (post-align resid +2.21 deg)' : '0.585 m/s^2 (L_TH -16.77 vs L_SH -1.26 deg)'),
      leftBox.x + 10,
      fY + 54,
      { font: '500 10px ' + FONT_MONO, color: P.muted }
    );

    // Right Panel: Synchronized a_x waveform (top) + Residual magnitude (bottom)
    var rightBox = D.panel(
      ctx,
      pad + leftW + gap,
      pad,
      rightW,
      panelH,
      'Real Capture 023041 [886.0..897.5 s]',
      '3.0 Hz SVF4 | 15 Hz'
    );

    var splitGap = 10;
    var topH = Math.round((rightBox.h - splitGap) * 0.53);
    var botH = rightBox.h - splitGap - topH;

    // Top plot legend strip
    D.drawLegend(ctx, rightBox.x + 48, rightBox.y, [
      { label: 'a_x(L_TH)', color: P.cyan },
      { label: aligned ? 'a_x(L_SH) aligned' : 'a_x(L_SH) raw', color: shCol }
    ], { itemGap: 14, fontSize: 10 });

    var axTop = D.axes(ctx, { x: rightBox.x, y: rightBox.y + 16, w: rightBox.w, h: topH - 16 }, {
      xMin: 0,
      xMax: cache.dur,
      yMin: -cache.maxAx,
      yMax: cache.maxAx,
      xTicks: 5,
      yTicks: 4,
      yZeroLine: true,
      yLabel: 'a_x (m/s^2)',
      padTop: 8,
      padBottom: 18,
      fmtX: function (v) { return (cache.t0 + v).toFixed(0) + 's'; }
    });
    D.plotCurve(ctx, axTop, cache.tRel, aligned ? sig.a_th_ref_x : sig.a_th_raw_x, { color: P.cyan, width: 1.9 });
    D.plotCurve(ctx, axTop, cache.tRel, aligned ? sig.a_sh_ref_x : sig.a_sh_raw_x, { color: shCol, width: 1.9 });
    D.drawPlayhead(ctx, axTop, tClamped, tAbs.toFixed(1) + 's', P.cyan);

    // Bottom plot legend strip
    var botY = rightBox.y + topH + splitGap;
    D.drawLegend(ctx, rightBox.x + 48, botY, [
      { label: 'Raw resid (RMS 0.585)', color: P.coral, dash: aligned ? [4, 3] : null },
      { label: 'Aligned resid (RMS 0.435)', color: P.emerald, dash: aligned ? null : [4, 3] }
    ], { itemGap: 12, fontSize: 10 });

    var axBot = D.axes(ctx, { x: rightBox.x, y: botY + 16, w: rightBox.w, h: botH - 16 }, {
      xMin: 0,
      xMax: cache.dur,
      yMin: 0,
      yMax: cache.maxRes,
      xTicks: 5,
      yTicks: 4,
      xLabel: 'Capture Time (s)',
      yLabel: 'Resid (m/s^2)',
      padTop: 8,
      padBottom: 28,
      fmtX: function (v) { return (cache.t0 + v).toFixed(0) + 's'; }
    });
    D.plotCurve(ctx, axBot, cache.tRel, cache.resRaw, {
      color: P.coral,
      width: aligned ? 1.3 : 2.1,
      dash: aligned ? [4, 3] : null,
      fillAlpha: aligned ? 0 : 0.14
    });
    D.plotCurve(ctx, axBot, cache.tRel, cache.resRef, {
      color: P.emerald,
      width: aligned ? 2.1 : 1.3,
      dash: aligned ? null : [4, 3],
      fillAlpha: aligned ? 0.16 : 0
    });
    D.drawPlayhead(ctx, axBot, tClamped, instRes.toFixed(2) + ' m/s^2', aligned ? P.emerald : P.coral);
  }

  function renderMod4Sandbox(ctx, w, h, t, dt, state, api) {
    var driftDeg = Number(api.getControl('yaw_drift'));
    if (!isFinite(driftDeg)) driftDeg = 22;
    var regime = String(api.getControl('regime') || 'walk');
    var autoLock = Boolean(api.getControl('auto_lock'));

    var kin = evalMod4Sandbox(t, driftDeg, regime);
    var holding = !autoLock || kin.sagittal < 0.01;

    if (!isFinite(state.estYawDeg)) state.estYawDeg = 0;
    if (dt > 0 && autoLock && kin.sagittal > 0.01) {
      var rate = 1.8 * kin.sagittal;
      state.estYawDeg += (driftDeg - state.estYawDeg) * (1 - Math.exp(-rate * dt));
    }

    var netErrDeg = M.wrapDeg(driftDeg - state.estYawDeg);
    var errRad = M.deg2rad(netErrDeg);
    var cosE = Math.cos(errRad);
    var sinE = Math.sin(errRad);
    var aShX = cosE * kin.aThX + sinE * kin.aThZ;
    var aShZ = -sinE * kin.aThX + cosE * kin.aThZ;
    var resMag = Math.hypot(kin.aThX - aShX, kin.aThZ - aShZ);

    state.lastSandbox = {
      driftDeg: driftDeg,
      estYawDeg: state.estYawDeg,
      netErrDeg: netErrDeg,
      eFwd: kin.eFwd,
      sagittal: kin.sagittal,
      regime: regime,
      autoLock: autoLock,
      holding: holding,
      resMag: resMag
    };

    var pad = 10;
    var gap = 10;
    var leftW = Math.round((w - pad * 2 - gap) * 0.46);
    var rightW = w - pad * 2 - gap - leftW;
    var panelH = h - pad * 2;

    var leftBox = D.panel(
      ctx,
      pad,
      pad,
      leftW,
      panelH,
      'Leg Kinematics & Knee Vectors',
      regime === 'walk' ? 'Walking' : (regime === 'knee_raise' ? 'Knee Raise' : 'Standing Sway')
    );

    // Top half of left panel: Side-profile animated leg
    var legAreaH = Math.round(leftBox.h * 0.48);
    var floorY = leftBox.y + legAreaH - 18;
    var hipX = leftBox.x + leftBox.w * 0.44;
    var hipY = leftBox.y + 34;
    var L1 = Math.min(72, (floorY - hipY) * 0.50);
    var L2 = Math.min(70, (floorY - hipY) * 0.48);

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(leftBox.x + 8, floorY);
    ctx.lineTo(leftBox.x + leftBox.w - 8, floorY);
    ctx.strokeStyle = P.axis;
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.restore();

    var kneeX = hipX + Math.sin(kin.hipAngle) * L1;
    var kneeY = hipY + Math.cos(kin.hipAngle) * L1;
    var shinAngle = kin.hipAngle - kin.kneeBend;
    var ankleX = kneeX + Math.sin(shinAngle) * L2;
    var ankleY = Math.min(floorY, kneeY + Math.cos(shinAngle) * L2);

    // Subtle sway indicator on standing sway
    if (regime === 'sway') {
      var swayX = hipX + 14 * Math.cos(t * 2.0 * Math.PI * 0.42);
      hipX = swayX;
      kneeX = hipX * 0.65 + (leftBox.x + leftBox.w * 0.44) * 0.35;
      ankleX = leftBox.x + leftBox.w * 0.44;
      ankleY = floorY;
    }

    D.drawStickLimb(ctx, hipX, hipY - 18, hipX, hipY, P.muted, 5, P.text);
    D.drawStickLimb(ctx, hipX, hipY, kneeX, kneeY, P.cyan, 6, P.white);
    D.drawStickLimb(ctx, kneeX, kneeY, ankleX, ankleY, holding ? P.violet : P.emerald, 6, P.white);

    // Tracker tags on thigh & shin
    drawText(ctx, 'L_TH', (hipX + kneeX) * 0.5 + 14, (hipY + kneeY) * 0.5, { font: '600 10px ' + FONT_MONO, color: P.cyan });
    drawText(ctx, 'L_SH', (kneeX + ankleX) * 0.5 + 14, (kneeY + ankleY) * 0.5, { font: '600 10px ' + FONT_MONO, color: holding ? P.violet : P.emerald });
    drawText(ctx, 'Knee Joint', kneeX - 10, kneeY, { font: '500 10px ' + FONT_MONO, color: P.amber, align: 'right' });

    D.drawBadge(
      ctx,
      leftBox.x + leftBox.w - 4,
      leftBox.y + 4,
      regime === 'sway' ? 'Planted Foot: Lateral Sway' : (regime === 'walk' ? 'Sagittal Stride Swing' : 'Sagittal Knee Lift'),
      regime === 'sway' ? P.amber : P.cyan,
      'right'
    );

    // Bottom half of left panel: Top-down horizontal knee-accel vectors
    var compTop = leftBox.y + legAreaH + 4;
    var compH = leftBox.h - legAreaH - 4;
    var rad = Math.max(48, Math.min(leftBox.w * 0.30, compH * 0.38));
    var cx = leftBox.x + leftBox.w * 0.38;
    var cy = compTop + compH * 0.52;
    var pxPerUnit = rad / 4.2;

    drawCompassGrid(ctx, cx, cy, rad, 2, 4, 'm/s^2');
    var vThX = M.clamp(kin.aThX * pxPerUnit, -rad, rad);
    var vThY = M.clamp(-kin.aThZ * pxPerUnit, -rad, rad);
    var vShX = M.clamp(aShX * pxPerUnit, -rad, rad);
    var vShY = M.clamp(-aShZ * pxPerUnit, -rad, rad);

    var shVecCol = Math.abs(netErrDeg) < 2.0 ? P.emerald : P.amber;
    D.drawVector(ctx, cx, cy, vThX, vThY, P.cyan, '', { width: 2.4 });
    D.drawVector(ctx, cx, cy, vShX, vShY, shVecCol, '', { width: 2.4 });
    if (Math.hypot(vShX - vThX, vShY - vThY) >= 4) {
      D.drawArrow(ctx, cx + vThX, cy + vThY, cx + vShX, cy + vShY, P.coral, 2.0, 6);
    }
    drawVectorPairLabels(
      ctx,
      { x: leftBox.x, y: compTop, w: leftBox.w * 0.68, h: compH },
      cx,
      cy,
      vThX,
      vThY,
      'L_TH',
      P.cyan,
      vShX,
      vShY,
      'L_SH',
      shVecCol
    );

    // Live numeric readout column on right of compass
    var rx = leftBox.x + leftBox.w * 0.72;
    var ry = compTop + 26;
    drawText(ctx, 'True Drift', rx, ry, { font: '500 10px ' + FONT_SANS, color: P.muted });
    drawText(ctx, fmtSigned(driftDeg, 1) + ' deg', rx, ry + 15, { font: '700 12px ' + FONT_MONO, color: P.amber });
    drawText(ctx, 'S^1 Est Yaw', rx, ry + 38, { font: '500 10px ' + FONT_SANS, color: P.muted });
    drawText(ctx, fmtSigned(state.estYawDeg, 1) + ' deg', rx, ry + 53, { font: '700 12px ' + FONT_MONO, color: holding ? P.violet : P.emerald });
    drawText(ctx, 'Residual', rx, ry + 76, { font: '500 10px ' + FONT_SANS, color: P.muted });
    drawText(ctx, fmtSigned(netErrDeg, 1) + ' deg', rx, ry + 91, { font: '700 12px ' + FONT_MONO, color: Math.abs(netErrDeg) < 2 ? P.emerald : P.coral });
    drawText(ctx, '|da|=' + resMag.toFixed(2) + ' m/s^2', rx, ry + 109, { font: '500 10px ' + FONT_MONO, color: P.muted });

    // Right Panel: 7-Node Body Tree+Triangle Factor Graph (top) + eFwd Gauge (bottom)
    var rightBox = D.panel(
      ctx,
      pad + leftW + gap,
      pad,
      rightW,
      panelH,
      '7-Node BodyHeading Graph & eFwd Gate',
      '112 L | 0 TinyOri'
    );

    var graphH = Math.round(rightBox.h * 0.62);
    var gcx = rightBox.x + rightBox.w * 0.5;
    var gy0 = rightBox.y + 24;

    var nodes = {
      hmd: { x: gcx, y: gy0, label: 'HMD', sub: 'p_neck', col: P.white, isAnchor: true },
      chest: { x: gcx, y: gy0 + 48, label: 'CHEST', sub: 'slot 2', col: P.cyan },
      waist: { x: gcx - 56, y: gy0 + 96, label: 'WAIST', sub: 'slot 1', col: P.cyan },
      hip: { x: gcx + 56, y: gy0 + 96, label: 'HIP', sub: 'slot 0', col: P.cyan },
      lth: { x: gcx - 88, y: gy0 + 150, label: 'L_TH', sub: 'slot 3', col: P.cyan },
      rth: { x: gcx + 88, y: gy0 + 150, label: 'R_TH', sub: 'slot 4', col: P.cyan },
      lsh: { x: gcx - 88, y: gy0 + 206, label: 'L_SH', sub: 'slot 5', col: holding ? P.violet : (Math.abs(netErrDeg) < 2 ? P.emerald : P.amber) },
      rsh: { x: gcx + 88, y: gy0 + 206, label: 'R_SH', sub: 'slot 6', col: holding ? P.violet : P.emerald }
    };

    var edges = [
      ['hmd', 'chest', 'p_neck + CoM', P.cyan, false],
      ['chest', 'waist', 'E1', P.emerald, false],
      ['waist', 'hip', 'E0', P.emerald, false],
      ['chest', 'hip', 'E8 loop', P.emerald, false],
      ['hip', 'lth', 'E2', P.cyan, false],
      ['hip', 'rth', 'E3', P.cyan, false],
      ['lth', 'lsh', 'E4 (eFwd)', holding ? P.violet : (Math.abs(netErrDeg) < 2 ? P.emerald : P.amber), holding],
      ['rth', 'rsh', 'E5 (eFwd)', holding ? P.violet : P.emerald, holding]
    ];

    // Draw torso loop fill
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(nodes.chest.x, nodes.chest.y);
    ctx.lineTo(nodes.waist.x, nodes.waist.y);
    ctx.lineTo(nodes.hip.x, nodes.hip.y);
    ctx.closePath();
    ctx.fillStyle = D.alphaColor(P.emerald, 0.10);
    ctx.fill();
    ctx.restore();

    var ei;
    for (ei = 0; ei < edges.length; ei++) {
      var ed = edges[ei];
      var na = nodes[ed[0]];
      var nb = nodes[ed[1]];
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(na.x, na.y);
      ctx.lineTo(nb.x, nb.y);
      ctx.strokeStyle = ed[3];
      ctx.lineWidth = ed[0] === 'lth' && ed[1] === 'lsh' ? 2.8 : 2.0;
      if (ed[4]) ctx.setLineDash([4, 3]);
      ctx.stroke();
      ctx.restore();

      var mx = (na.x + nb.x) * 0.5;
      var my = (na.y + nb.y) * 0.5;
      var ox = 0;
      var oy = 0;
      if (ed[2] === 'E1') { ox = -18; oy = -4; }
      else if (ed[2] === 'E8 loop') { ox = 30; oy = -4; }
      else if (ed[2] === 'E0') { oy = 11; }
      else if (ed[2] === 'E4 (eFwd)') { ox = -36; }
      else if (ed[2] === 'E5 (eFwd)') { ox = 36; }
      else if (ed[2] === 'p_neck + CoM') { ox = 52; }
      else if (ed[2] === 'E2') { ox = -20; oy = -6; }
      else if (ed[2] === 'E3') { ox = 20; oy = -6; }
      drawText(ctx, ed[2], mx + ox, my + oy, { font: '600 9.5px ' + FONT_MONO, color: ed[3], align: 'center' });
    }

    var nkKeys = Object.keys(nodes);
    var ni;
    for (ni = 0; ni < nkKeys.length; ni++) {
      var nd = nodes[nkKeys[ni]];
      var nw = nd.isAnchor ? 64 : 62;
      var nh = 22;
      ctx.save();
      D.roundRect(ctx, nd.x - nw * 0.5, nd.y - nh * 0.5, nw, nh, 6);
      ctx.fillStyle = P.bg;
      ctx.fill();
      ctx.strokeStyle = nd.col;
      ctx.lineWidth = nd.isAnchor ? 1.8 : 1.5;
      ctx.stroke();
      ctx.restore();
      drawText(ctx, nd.label, nd.x, nd.y, { font: '700 10px ' + FONT_MONO, color: nd.col, align: 'center' });
    }

    drawText(
      ctx,
      'Arms (slots 7..8) excluded here -> BackgroundArms 6-DoF HMM',
      rightBox.x + rightBox.w * 0.5,
      rightBox.y + graphH - 8,
      { font: '500 9.5px ' + FONT_MONO, color: P.muted, align: 'center' }
    );

    // Bottom of right panel: eFwd Sagittal Swing Gauge
    var gBoxY = rightBox.y + graphH + 4;
    var gBoxH = rightBox.h - graphH - 4;
    ctx.save();
    D.roundRect(ctx, rightBox.x, gBoxY, rightBox.w, gBoxH, 7);
    ctx.fillStyle = 'rgba(8, 13, 25, 0.72)';
    ctx.fill();
    ctx.strokeStyle = P.grid;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.restore();

    drawText(
      ctx,
      'Shin eFwd = S_zz / (S_xx + S_zz)  [Ramp 0.10..0.26]',
      rightBox.x + 10,
      gBoxY + 15,
      { font: '600 10.5px ' + FONT_MONO, color: P.text }
    );
    D.drawBadge(
      ctx,
      rightBox.x + rightBox.w - 8,
      gBoxY + 6,
      !autoLock ? 'SOLVER OFF' : (kin.sagittal < 0.01 ? 'HOLD (eFwd < 0.10)' : (Math.abs(netErrDeg) < 1.5 ? 'LOCKED' : 'SOLVING')),
      !autoLock ? P.muted : (kin.sagittal < 0.01 ? P.violet : (Math.abs(netErrDeg) < 1.5 ? P.emerald : P.cyan)),
      'right'
    );

    var barX = rightBox.x + 12;
    var barY = gBoxY + 34;
    var barW = rightBox.w - 24;
    var barH = 18;

    // Background zones: [0..0.10] HOLD, [0.10..0.26] ramp, [0.26..1.0] full
    ctx.save();
    D.roundRect(ctx, barX, barY, barW, barH, 4);
    ctx.fillStyle = '#0a1020';
    ctx.fill();
    ctx.fillStyle = D.alphaColor(P.violet, 0.28);
    ctx.fillRect(barX + 1, barY + 1, barW * 0.10, barH - 2);
    ctx.fillStyle = D.alphaColor(P.amber, 0.25);
    ctx.fillRect(barX + 1 + barW * 0.10, barY + 1, barW * 0.16, barH - 2);
    ctx.fillStyle = D.alphaColor(P.emerald, 0.22);
    ctx.fillRect(barX + 1 + barW * 0.26, barY + 1, barW * 0.74 - 2, barH - 2);

    // Threshold lines at 0.10 and 0.26
    var x10 = barX + barW * 0.10;
    var x26 = barX + barW * 0.26;
    ctx.strokeStyle = P.amber;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(x10, barY);
    ctx.lineTo(x10, barY + barH);
    ctx.moveTo(x26, barY);
    ctx.lineTo(x26, barY + barH);
    ctx.stroke();

    // Pointer marker for current eFwd
    var curX = barX + barW * M.clamp(kin.eFwd, 0, 1);
    ctx.fillStyle = kin.sagittal < 0.01 ? P.violet : P.emerald;
    ctx.fillRect(curX - 2, barY - 2, 4, barH + 4);
    ctx.strokeStyle = P.panelBorder;
    ctx.strokeRect(barX, barY, barW, barH);
    ctx.restore();

    drawText(ctx, '0.0', barX, barY + barH + 10, { font: '500 9.5px ' + FONT_MONO, color: P.muted });
    drawText(ctx, '0.10', x10, barY + barH + 10, { font: '600 9.5px ' + FONT_MONO, color: P.amber, align: 'center' });
    drawText(ctx, '0.26', x26 + 4, barY + barH + 10, { font: '600 9.5px ' + FONT_MONO, color: P.emerald, align: 'left' });
    drawText(ctx, '1.00', barX + barW, barY + barH + 10, { font: '500 9.5px ' + FONT_MONO, color: P.muted, align: 'right' });

    var sagY = gBoxY + gBoxH - 42;
    drawText(
      ctx,
      'eFwd = ' + kin.eFwd.toFixed(3) + '   sagittal gain = ' + kin.sagittal.toFixed(2) + 'x',
      barX,
      sagY,
      { font: '600 10.5px ' + FONT_MONO, color: kin.sagittal < 0.01 ? P.violet : P.emerald }
    );
    drawMeterBar(ctx, barX, sagY + 11, barW, 10, kin.sagittal, kin.sagittal < 0.01 ? P.violet : P.emerald);
    drawText(
      ctx,
      'Straight walk keeps sagittal=1.0; planted-foot lateral sway drops eFwd < 0.10 -> HOLD.',
      barX,
      sagY + 31,
      { font: '500 9.5px ' + FONT_SANS, color: P.muted }
    );
  }

  E.registerDemo({
    id: 4,
    slug: 'mod-4',
    shortTitle: 'Walking & Knee-Raise Heading',
    title: '4. Walking & Knee-Raise Heading (Svf4FastObserver + BodyHeading)',
    subtitle: 'Shared horizontal knee acceleration solves relative yaw drift across L_TH -> L_SH while sagittal eFwd gates out standing sway.',
    badge: 'Heading',
    hasRealCapture: true,
    hasSandbox: true,
    defaultMode: 'real',
    autoPlay: true,
    durationSec: { real: 11.46, sandbox: 12.0 },
    controls: [
      {
        id: 'apply_align',
        type: 'toggle',
        label: 'Apply S^1 Alignment',
        onLabel: 'ALIGNED',
        offLabel: 'RAW (DRIFTED)',
        default: false,
        modes: ['real']
      },
      {
        id: 'yaw_drift',
        type: 'slider',
        label: 'Shin Yaw Drift',
        min: -30,
        max: 30,
        step: 1,
        default: 22,
        unit: 'deg',
        modes: ['sandbox']
      },
      {
        id: 'regime',
        type: 'select',
        label: 'Motion Regime',
        options: [
          { value: 'walk', label: 'Walking' },
          { value: 'knee_raise', label: 'Knee Raise' },
          { value: 'sway', label: 'Standing Sway' }
        ],
        default: 'walk',
        modes: ['sandbox']
      },
      {
        id: 'auto_lock',
        type: 'toggle',
        label: 'Auto-Lock S^1 Solver',
        onLabel: 'LOCK ON',
        offLabel: 'SOLVER OFF',
        default: true,
        modes: ['sandbox']
      }
    ],
    explainer: {
      physics: [
        'Because thigh and shin trackers ride on the same physical knee joint, their 3.0 Hz SVF4 horizontal joint accelerations a_k + K_k * u_k must point in the same room direction. Any yaw drift between L_TH and L_SH rotates one vector relative to the other, creating a measurable 2D horizontal angle that cannot be faked by duck-footed stance.',
        'Svf4FastObserver (25 Hz ring, 30 s window) aligns each edge via Huber-IRLS 2D yaw alignment and passes the 7-node body graph (slots 0..6, edges E0..E5 and E8) into BodyHeading.kt (112 L). With zero TinyOri neural priors (retired in alpha/v2), the single 3-edge torso triangle closes algebraically to 4.459e-07 deg precision.',
        'To block planted-foot lateral standing sway without starving straight walking, shin edges E4/E5 project knee acceleration onto the parent thigh forward/lateral frame and gate information by smoothstep(0.10, 0.26, eFwd).'
      ],
      whatToWatch: [
        'In Real Capture (023041, 886.0..897.5 s), toggle Apply S^1 Alignment to watch the 15.51 deg split snap together (correlation 0.9011 -> 0.9453, residual RMS 0.585 -> 0.435 m/s^2).',
        'In Interactive Sandbox, drag Shin Yaw Drift while Walking or Knee Raising and watch the S^1 solver collapse the coral residual vector to zero.',
        'Switch Motion Regime to Standing Sway: eFwd drops below 0.10 and the solver cleanly enters HOLD instead of chasing lateral sway noise.'
      ],
      codeRefs: [
        'Svf4FastObserver.kt:296-305,540-583',
        'BodyHeading.kt:24-38,47-111',
        'IkMath.huber2dYawAlignInto',
        'YawGaugeLedger.kt'
      ],
      links: [
        { label: 'Design Ch. 02: Fast Observers & Straps', href: '../design/02_fast_observers_and_straps.md' },
        { label: 'Human Physics Guide', href: '../HUMAN_PHYSICS_GUIDE.md' }
      ]
    },
    init: function (api) {
      return {
        cache: buildMod4Cache(api.signals.knee_heading),
        estYawDeg: 0,
        lastReal: null,
        lastSandbox: null
      };
    },
    onReset: function (state) {
      state.estYawDeg = 0;
    },
    onModeChange: function (mode, state) {
      if (mode === 'sandbox') {
        state.estYawDeg = 0;
      }
    },
    onControlChange: function (id, val, state) {
      if (id === 'auto_lock' && !val) {
        state.estYawDeg = 0;
      }
    },
    render: function (ctx, w, h, t, dt, state, api) {
      D.clear(ctx, w, h);
      if (api.getMode() === 'real') {
        renderMod4Real(ctx, w, h, t, state, api);
      } else {
        renderMod4Sandbox(ctx, w, h, t, dt, state, api);
      }
    },
    getDynamicCard: function (state, api) {
      if (api.getMode() === 'real') {
        var aligned = Boolean(api.getControl('apply_align'));
        return {
          title: aligned ? 'S^1 Knee-Acceleration Alignment Active' : 'Raw Drifted Frame (15.51 deg Rel Split)',
          subtitle: 'Real Capture 023041 [886.0..897.5 s] | L_TH -> L_SH',
          badge: aligned ? 'ALIGNED' : 'DRIFTED',
          accent: aligned ? P.emerald : P.amber,
          summary: aligned
            ? 'Applying ref yaw alignment removes the 15.51 deg split between L_TH (-16.77 deg) and L_SH (-1.26 deg), boosting vector correlation from 0.9011 to 0.9453.'
            : 'In raw R_adj coordinates, thigh and shin knee-acceleration vectors disagree by 15.51 deg; pure 2D horizontal alignment estimates +17.72 deg directly from dynamic motion.',
          kv: [
            { k: 'True Rel Drift', v: '15.51 deg' },
            { k: 'Accel Estimate', v: '+17.72 deg' },
            { k: 'Vector Corr', v: aligned ? '0.9453' : '0.9011' },
            { k: 'Residual RMS', v: aligned ? '0.435 m/s^2' : '0.585 m/s^2' }
          ]
        };
      }
      var sb = state.lastSandbox;
      var reg = sb ? sb.regime : 'walk';
      var isHold = sb ? sb.holding : false;
      return {
        title: isHold ? 'Shin Edge Gated to HOLD (Unexcited Sagittal Axis)' : 'Live S^1 Convergence Active',
        subtitle: 'Interactive 7-Node BodyHeading + eFwd Gate',
        badge: isHold ? 'HOLD' : 'LOCKING',
        accent: isHold ? P.violet : P.emerald,
        summary: reg === 'sway'
          ? 'Planted-foot lateral sway puts almost all knee energy on the coronal axis (eFwd < 0.10), zeroing sagittal shin gain so BodyHeading holds safely.'
          : 'Forward sagittal swing pushes eFwd well above 0.26 (sagittal gain = 1.0), giving Huber-IRLS clean observability to zero the horizontal knee residual.',
        kv: [
          { k: 'Injected Drift', v: fmtSigned(sb ? sb.driftDeg : 0, 1) + ' deg' },
          { k: 'Estimated Yaw', v: fmtSigned(sb ? sb.estYawDeg : 0, 1) + ' deg' },
          { k: 'eFwd Share', v: sb ? sb.eFwd.toFixed(3) : '0.840' },
          { k: 'Sagittal Gain', v: sb ? sb.sagittal.toFixed(2) + 'x' : '1.00x' }
        ]
      };
    },
    getMetrics: function (state, api) {
      if (api.getMode() === 'real') {
        var r = state.lastReal;
        return [
          { label: '023041 Rel Drift', value: '15.51 deg', note: 'L_TH -16.77 vs L_SH -1.26', color: P.amber },
          { label: 'Accel Yaw Est', value: '+17.72 deg', note: '+2.21 deg post-align resid', color: P.cyan },
          { label: 'Vector Corr r', value: r && r.aligned ? '0.9453' : '0.9011', note: '0.9011 raw -> 0.9453 aligned', color: P.emerald },
          { label: 'Resid RMS', value: r && r.aligned ? '0.435 m/s^2' : '0.585 m/s^2', note: 'Live |da| ' + (r ? r.instRes.toFixed(2) : '0.00'), color: P.coral }
        ];
      }
      var s = state.lastSandbox;
      return [
        { label: 'eFwd Ramp', value: '[0.10, 0.26]', note: 'Now ' + (s ? s.eFwd.toFixed(3) : '0.840'), color: s && s.holding ? P.violet : P.emerald },
        { label: 'MIN_EDGE_INFO', value: '180.0', note: 'FULL_EDGE_INFO = 281.25', color: P.cyan },
        { label: 'BodyHeading Graph', value: '7 nodes', note: '0..6 tree+triangle, 0 TinyOri', color: P.emerald },
        { label: 'Pause Cal Cap', value: '60s / 10s', note: 'Wall age <=60s, pause <=10s', color: P.amber }
      ];
    }
  });

  /* ==================== MODULE 5: Torso Loop, Neck Pivot & 3-DOF Wall ==================== */

  function buildMod5Cache(sig) {
    if (!sig || !sig.t_s || sig.t_s.length < 2) {
      return null;
    }
    var n = sig.t_s.length;
    var t0 = sig.t_s[0];
    var tRel = new Array(n);
    var highSpans = [];
    var inBurst = false;
    var bStart = 0;
    var bEnd = 0;
    var i;
    for (i = 0; i < n; i++) {
      tRel[i] = sig.t_s[i] - t0;
      if (sig.hmd_omega_deg_s[i] > 180.0) {
        if (!inBurst) {
          inBurst = true;
          bStart = tRel[i];
        }
        bEnd = tRel[i];
      } else if (inBurst) {
        highSpans.push({ start: bStart, end: bEnd });
        inBurst = false;
      }
    }
    if (inBurst) {
      highSpans.push({ start: bStart, end: bEnd });
    }
    return {
      sig: sig,
      t0: t0,
      dur: tRel[n - 1],
      tRel: tRel,
      highSpans: highSpans,
      chBaseYaw: sig.chest_ref_yaw_deg[0]
    };
  }

  function renderMod5Real(ctx, w, h, t, state, api) {
    var cache = state.cache;
    if (!cache) {
      cache = buildMod5Cache(api.signals.torso_neck_pivot);
      state.cache = cache;
    }
    if (!cache) {
      D.panel(ctx, 10, 10, w - 20, h - 20, 'Module 5 - Missing torso_neck_pivot Signal', 'Check real_signals.js');
      return;
    }

    var sig = cache.sig;
    var useNeck = Boolean(api.getControl('show_pneck'));
    var tClamped = M.clamp(t, 0, cache.dur);
    var tAbs = cache.t0 + tClamped;

    var aHmd = M.sampleSeries(cache.tRel, sig.a_hmd_mag, tClamped);
    var aNeck = M.sampleSeries(cache.tRel, sig.a_neck_mag, tClamped);
    var hmdYaw = M.sampleSeries(cache.tRel, sig.hmd_yaw_deg, tClamped);
    var chYaw = M.sampleSeries(cache.tRel, sig.chest_ref_yaw_deg, tClamped);
    var gazeDiff = M.sampleSeries(cache.tRel, sig.gaze_diff_deg, tClamped);
    var wHmd = M.sampleSeries(cache.tRel, sig.hmd_omega_deg_s, tClamped);
    var guardActive = wHmd > 180.0;

    state.lastReal = {
      tAbs: tAbs,
      aHmd: aHmd,
      aNeck: aNeck,
      gazeDiff: gazeDiff,
      wHmd: wHmd,
      guardActive: guardActive,
      useNeck: useNeck
    };

    var pad = 10;
    var gap = 10;
    var leftW = Math.round((w - pad * 2 - gap) * 0.45);
    var rightW = w - pad * 2 - gap - leftW;
    var panelH = h - pad * 2;

    var leftBox = D.panel(
      ctx,
      pad,
      pad,
      leftW,
      panelH,
      'Head & Cervical Pivot (p_neck)',
      'headShift/neck 0.10m'
    );

    var footerH = 74;
    var headAreaH = leftBox.h - footerH;
    var cx = leftBox.x + leftBox.w * 0.5;
    var cy = leftBox.y + headAreaH * 0.54;
    var leverPx = Math.min(54, headAreaH * 0.22);

    var chRelRad = M.deg2rad(chYaw - cache.chBaseYaw);
    var hmdRelRad = M.deg2rad(hmdYaw - cache.chBaseYaw);

    // Draw subtle background angle rings
    ctx.save();
    ctx.strokeStyle = P.grid;
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.arc(cx, cy, leverPx, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(cx, cy, leverPx * 1.65, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    // Draw steady CHEST torso capsule
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(chRelRad);
    D.roundRect(ctx, -64, -18, 128, 36, 16);
    ctx.fillStyle = D.alphaColor(P.cyan, 0.14);
    ctx.fill();
    ctx.strokeStyle = P.cyan;
    ctx.lineWidth = 2;
    ctx.stroke();
    // Chest forward arrow
    D.drawArrow(ctx, 0, -18, 0, -44, P.cyan, 2.0, 7);
    ctx.restore();

    // Draw raw HMD sweep arc across gaze range
    ctx.strokeStyle = D.alphaColor(P.coral, 0.35);
    ctx.lineWidth = 2;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.arc(cx, cy, leverPx, chRelRad - Math.PI * 0.5 - M.deg2rad(25), chRelRad - Math.PI * 0.5 + M.deg2rad(88));
    ctx.stroke();
    ctx.setLineDash([]);

    // Draw rotating head centered on cervical pivot p_neck
    var hmdX = cx + Math.sin(hmdRelRad) * leverPx;
    var hmdY = cy - Math.cos(hmdRelRad) * leverPx;

    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(hmdRelRad);
    // Head oval
    ctx.beginPath();
    ctx.ellipse(0, -leverPx * 0.34, 24, 30, 0, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(22, 32, 58, 0.92)';
    ctx.fill();
    ctx.strokeStyle = guardActive ? P.coral : P.amber;
    ctx.lineWidth = 2;
    ctx.stroke();
    // HMD visor bar at front
    D.roundRect(ctx, -20, -leverPx - 6, 40, 12, 4);
    ctx.fillStyle = guardActive ? P.coral : P.amber;
    ctx.fill();
    ctx.restore();

    // Lever arm line from p_neck to raw HMD
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(hmdX, hmdY);
    ctx.strokeStyle = P.muted;
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Pulsing accel magnitude halo on active anchor vs raw HMD
    var hmdHalo = 6 + Math.min(26, aHmd * 5.2);
    ctx.beginPath();
    ctx.arc(hmdX, hmdY, hmdHalo, 0, Math.PI * 2);
    ctx.fillStyle = D.alphaColor(P.coral, useNeck ? 0.14 : 0.30);
    ctx.fill();
    ctx.strokeStyle = D.alphaColor(P.coral, useNeck ? 0.45 : 0.90);
    ctx.lineWidth = 1.4;
    ctx.stroke();

    var neckHalo = 5 + Math.min(22, aNeck * 4.8);
    ctx.beginPath();
    ctx.arc(cx, cy, neckHalo, 0, Math.PI * 2);
    ctx.fillStyle = D.alphaColor(P.emerald, useNeck ? 0.30 : 0.12);
    ctx.fill();
    ctx.strokeStyle = P.emerald;
    ctx.lineWidth = 1.8;
    ctx.stroke();

    // Exact pivot dot
    ctx.beginPath();
    ctx.arc(cx, cy, 4.2, 0, Math.PI * 2);
    ctx.fillStyle = P.emerald;
    ctx.fill();
    ctx.restore();

    drawText(ctx, 'p_neck', cx + 10, cy + 14, { font: '700 10px ' + FONT_MONO, color: P.emerald });
    var hLblRad = leverPx + 22;
    var hLblX = M.clamp(cx + Math.sin(hmdRelRad) * hLblRad, leftBox.x + 34, leftBox.x + leftBox.w - 34);
    var hLblY = M.clamp(cy - Math.cos(hmdRelRad) * hLblRad, leftBox.y + 30, leftBox.y + headAreaH - 12);
    drawText(ctx, 'raw HMD', hLblX, hLblY, {
      font: '700 10px ' + FONT_MONO,
      color: P.coral,
      align: 'center'
    });

    // Top badges inside left panel (zero overlap)
    D.drawBadge(
      ctx,
      leftBox.x + 4,
      leftBox.y + 2,
      guardActive ? 'wHmd > 180 deg/s GUARD ACTIVE' : 'hmdTurnOk (wHmd <= 180 deg/s)',
      guardActive ? P.coral : P.emerald,
      'left'
    );
    D.drawBadge(
      ctx,
      leftBox.x + leftBox.w - 4,
      leftBox.y + 2,
      'Gaze ' + fmtSigned(gazeDiff, 1) + ' deg',
      Math.abs(gazeDiff) > 25 ? P.amber : P.cyan,
      'right'
    );

    // Footer inside left panel: formula + live wHmd gauge
    var fY = leftBox.y + leftBox.h - footerH;
    ctx.save();
    D.roundRect(ctx, leftBox.x, fY, leftBox.w, footerH, 7);
    ctx.fillStyle = 'rgba(8, 13, 25, 0.75)';
    ctx.fill();
    ctx.strokeStyle = P.grid;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.restore();

    drawText(
      ctx,
      'p_neck = p_hmd + headShift*R[:,2] - neckLen*R[:,1]',
      leftBox.x + 10,
      fY + 14,
      { font: '600 10px ' + FONT_MONO, color: P.emerald }
    );
    drawText(
      ctx,
      'wHmd = ' + wHmd.toFixed(1) + ' deg/s  (guard cutoff 180.0 deg/s)',
      leftBox.x + 10,
      fY + 32,
      { font: '500 10px ' + FONT_MONO, color: guardActive ? P.coral : P.text }
    );
    drawMeterBar(ctx, leftBox.x + 10, fY + 43, leftBox.w - 20, 10, wHmd / 240.0, guardActive ? P.coral : P.cyan);
    // 180 deg/s tick line on bar
    var cutX = leftBox.x + 10 + (leftBox.w - 20) * (180.0 / 240.0);
    ctx.save();
    ctx.strokeStyle = P.amber;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(cutX, fY + 41);
    ctx.lineTo(cutX, fY + 55);
    ctx.stroke();
    ctx.restore();
    drawText(
      ctx,
      'a_hmd=' + aHmd.toFixed(2) + ' vs a_neck=' + aNeck.toFixed(2) + ' m/s^2  |  3.6x chest noise cut',
      leftBox.x + 10,
      fY + 64,
      { font: '500 9.5px ' + FONT_MONO, color: P.muted }
    );

    // Right Panel: a_hmd_mag vs a_neck_mag (top) + gaze_diff_deg (bottom)
    var rightBox = D.panel(
      ctx,
      pad + leftW + gap,
      pad,
      rightW,
      panelH,
      '023041 [254..268 s] (86.3 deg Glance)',
      'Peak 226.6 deg/s'
    );

    var splitGap = 10;
    var topH = Math.round((rightBox.h - splitGap) * 0.54);
    var botH = rightBox.h - splitGap - topH;

    D.drawLegend(ctx, rightBox.x + 48, rightBox.y, [
      { label: 'a_hmd (0.954 RMS / 4.494 pk)', color: P.coral },
      { label: 'a_neck (0.717 RMS / 3.595 pk)', color: P.emerald }
    ], { itemGap: 10, fontSize: 10 });

    var axTop = D.axes(ctx, { x: rightBox.x, y: rightBox.y + 16, w: rightBox.w, h: topH - 16 }, {
      xMin: 0,
      xMax: cache.dur,
      yMin: 0,
      yMax: 4.8,
      xTicks: 5,
      yTicks: 4,
      yLabel: '|a| (m/s^2)',
      padTop: 8,
      padBottom: 18,
      fmtX: function (v) { return (cache.t0 + v).toFixed(0) + 's'; }
    });
    for (var bi = 0; bi < cache.highSpans.length; bi++) {
      var sp = cache.highSpans[bi];
      D.drawSpanV(ctx, axTop, sp.start, Math.max(sp.end, sp.start + 0.22), bi === 0 ? 'wHmd>180' : '>180', P.coral, { alpha: 0.22, yOffset: 16 });
    }
    D.plotCurve(ctx, axTop, cache.tRel, sig.a_hmd_mag, { color: P.coral, width: useNeck ? 1.5 : 2.3, fillAlpha: useNeck ? 0.08 : 0.16 });
    D.plotCurve(ctx, axTop, cache.tRel, sig.a_neck_mag, { color: P.emerald, width: useNeck ? 2.3 : 1.5, fillAlpha: useNeck ? 0.16 : 0.06 });
    D.drawPlayhead(ctx, axTop, tClamped, tAbs.toFixed(1) + 's', P.cyan);

    var botY = rightBox.y + topH + splitGap;
    D.drawLegend(ctx, rightBox.x + 48, botY, [
      { label: 'gaze_diff = HMD - CHEST (deg)', color: P.cyan },
      { label: '+-25 deg sideways shield', color: P.amber, dash: [4, 3] }
    ], { itemGap: 12, fontSize: 10 });

    var axBot = D.axes(ctx, { x: rightBox.x, y: botY + 16, w: rightBox.w, h: botH - 16 }, {
      xMin: 0,
      xMax: cache.dur,
      yMin: -35,
      yMax: 95,
      xTicks: 5,
      yTicks: 4,
      yZeroLine: true,
      xLabel: 'Capture Time (s)',
      yLabel: 'Gaze (deg)',
      padTop: 8,
      padBottom: 28,
      fmtX: function (v) { return (cache.t0 + v).toFixed(0) + 's'; }
    });
    // +-25 deg reference dashed lines
    ctx.save();
    ctx.strokeStyle = D.alphaColor(P.amber, 0.55);
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 3]);
    var yP25 = axBot.ty(25);
    var yM25 = axBot.ty(-25);
    ctx.beginPath();
    ctx.moveTo(axBot.plot.x, yP25);
    ctx.lineTo(axBot.plot.x + axBot.plot.w, yP25);
    ctx.moveTo(axBot.plot.x, yM25);
    ctx.lineTo(axBot.plot.x + axBot.plot.w, yM25);
    ctx.stroke();
    ctx.restore();

    D.plotCurve(ctx, axBot, cache.tRel, sig.gaze_diff_deg, { color: P.cyan, width: 2.1, fillAlpha: 0.12 });
    D.drawPlayhead(ctx, axBot, tClamped, fmtSigned(gazeDiff, 1) + ' deg', Math.abs(gazeDiff) > 25 ? P.amber : P.cyan);
  }

  function renderMod5Sandbox(ctx, w, h, t, state, api) {
    var glanceDeg = Number(api.getControl('head_glance'));
    if (!isFinite(glanceDeg)) glanceDeg = 55;
    var leanTwistDeg = Number(api.getControl('torso_lean'));
    if (!isFinite(leanTwistDeg)) leanTwistDeg = 22;
    var extAnchor = Boolean(api.getControl('ext_anchor'));

    // Slight gentle breathing/sway animation so the schematic feels alive
    var breath = 0.04 * Math.sin(t * 2.0 * Math.PI * 0.35);
    var leanMagDeg = 28.0 + 3.0 * Math.sin(t * 2.0 * Math.PI * 0.25);

    state.lastSandbox = {
      glanceDeg: glanceDeg,
      leanTwistDeg: leanTwistDeg,
      extAnchor: extAnchor,
      leanMagDeg: leanMagDeg
    };

    var pad = 10;
    var gap = 10;
    var leftW = Math.round((w - pad * 2 - gap) * 0.45);
    var rightW = w - pad * 2 - gap - leftW;
    var panelH = h - pad * 2;

    // Left Panel: V3 Torso Triangle + Neck Glance Decoupling
    var leftBox = D.panel(
      ctx,
      pad,
      pad,
      leftW,
      panelH,
      'V3 Torso Loop (E0/E1/E8) & p_neck',
      'closeLoop (2-node)'
    );

    D.drawBadge(ctx, leftBox.x + 4, leftBox.y + 2, 'V3 blendBody: torsoSupport = 0.0', P.emerald, 'left');
    D.drawBadge(ctx, leftBox.x + leftBox.w - 4, leftBox.y + 2, 'Glance ' + fmtSigned(glanceDeg, 0) + ' deg', Math.abs(glanceDeg) > 25 ? P.amber : P.cyan, 'right');

    var tcx = leftBox.x + leftBox.w * 0.5;
    var headY = leftBox.y + 66;
    var glanceRad = M.deg2rad(glanceDeg);
    var hmdLever = 30;

    // Top mini head + p_neck schematic
    ctx.save();
    ctx.strokeStyle = P.grid;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.arc(tcx, headY, hmdLever, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.save();
    ctx.translate(tcx, headY);
    ctx.rotate(glanceRad);
    ctx.beginPath();
    ctx.ellipse(0, -8, 16, 20, 0, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(22, 32, 58, 0.9)';
    ctx.fill();
    ctx.strokeStyle = P.amber;
    ctx.lineWidth = 1.8;
    ctx.stroke();
    D.roundRect(ctx, -14, -hmdLever - 3, 28, 8, 3);
    ctx.fillStyle = P.amber;
    ctx.fill();
    ctx.restore();

    ctx.beginPath();
    ctx.arc(tcx, headY, 4, 0, Math.PI * 2);
    ctx.fillStyle = P.emerald;
    ctx.fill();
    ctx.restore();

    drawText(ctx, 'p_neck fixed', tcx + 38, headY - 6, { font: '600 9.5px ' + FONT_MONO, color: P.emerald });
    drawText(ctx, 'CHEST decoupled', tcx + 38, headY + 8, { font: '500 9.5px ' + FONT_MONO, color: P.muted });

    // Torso Triangle E0 / E1 / E8 below head
    var chestPt = { x: tcx, y: leftBox.y + 150 };
    var waistPt = { x: tcx - 72, y: leftBox.y + 236 };
    var hipPt = { x: tcx + 72, y: leftBox.y + 236 };

    // Anchor line from p_neck to CHEST
    ctx.save();
    ctx.strokeStyle = extAnchor ? P.emerald : P.muted;
    ctx.lineWidth = extAnchor ? 2.4 : 1.5;
    if (!extAnchor) ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(tcx, headY + 6);
    ctx.lineTo(chestPt.x, chestPt.y - 12);
    ctx.stroke();
    ctx.restore();
    drawText(ctx, extAnchor ? 'HMD p_neck + CoM' : 'No external anchor', tcx + 10, (headY + chestPt.y) * 0.5, {
      font: '600 9.5px ' + FONT_MONO,
      color: extAnchor ? P.emerald : P.coral
    });

    // Filled triangle
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(chestPt.x, chestPt.y);
    ctx.lineTo(waistPt.x, waistPt.y);
    ctx.lineTo(hipPt.x, hipPt.y);
    ctx.closePath();
    ctx.fillStyle = D.alphaColor(P.cyan, 0.10);
    ctx.fill();
    ctx.strokeStyle = P.cyan;
    ctx.lineWidth = 2.2;
    ctx.stroke();
    ctx.restore();

    // Edge labels
    drawText(ctx, 'E1 (W->C)', (chestPt.x + waistPt.x) * 0.5 - 32, (chestPt.y + waistPt.y) * 0.5, { font: '600 10px ' + FONT_MONO, color: P.cyan, align: 'center' });
    drawText(ctx, 'E8 (H->C chord)', (chestPt.x + hipPt.x) * 0.5 + 42, (chestPt.y + hipPt.y) * 0.5, { font: '600 10px ' + FONT_MONO, color: P.emerald, align: 'center' });
    drawText(ctx, 'E0 (H->W)', tcx, waistPt.y + 15, { font: '600 10px ' + FONT_MONO, color: P.cyan, align: 'center' });

    // Nodes
    var triNodes = [
      { pt: chestPt, lbl: 'CHEST (2)', col: P.cyan },
      { pt: waistPt, lbl: 'WAIST (1)', col: P.cyan },
      { pt: hipPt, lbl: 'HIP (0)', col: P.cyan }
    ];
    for (var i = 0; i < triNodes.length; i++) {
      var tn = triNodes[i];
      ctx.save();
      D.roundRect(ctx, tn.pt.x - 38, tn.pt.y - 12, 76, 24, 6);
      ctx.fillStyle = P.bg;
      ctx.fill();
      ctx.strokeStyle = tn.col;
      ctx.lineWidth = 1.6;
      ctx.stroke();
      ctx.restore();
      drawText(ctx, tn.lbl, tn.pt.x, tn.pt.y, { font: '700 10px ' + FONT_MONO, color: tn.col, align: 'center' });
    }

    // Bottom formula box inside left panel
    var lbFootY = leftBox.y + leftBox.h - 102;
    ctx.save();
    D.roundRect(ctx, leftBox.x, lbFootY, leftBox.w, 102, 7);
    ctx.fillStyle = 'rgba(8, 13, 25, 0.72)';
    ctx.fill();
    ctx.strokeStyle = P.grid;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.restore();

    drawText(ctx, 'Algebraic 2-Node Loop (Cauchy scale=6 deg, 8 iters):', leftBox.x + 10, lbFootY + 15, { font: '600 10px ' + FONT_MONO, color: P.text });
    drawText(ctx, 'flow = (r_0 + r_1 - r_8) / (v_0 + v_1 + v_8)', leftBox.x + 10, lbFootY + 33, { font: '600 10px ' + FONT_MONO, color: P.cyan });
    drawText(ctx, 'Matches full 7x7 IRLS to 4.459e-07 deg.', leftBox.x + 10, lbFootY + 51, { font: '500 10px ' + FONT_SANS, color: P.muted });
    drawText(ctx, 'V3 decoupling: fast torsoSupport boosts Svf4FastObserver,', leftBox.x + 10, lbFootY + 71, { font: '500 9.5px ' + FONT_SANS, color: P.emerald });
    drawText(ctx, 'while HeadingActuator.blendBody keeps torsoSupport = 0.0.', leftBox.x + 10, lbFootY + 87, { font: '500 9.5px ' + FONT_SANS, color: P.emerald });

    // Right Panel: 3-DOF Torso Observability Wall Demonstration
    var rightBox = D.panel(
      ctx,
      pad + leftW + gap,
      pad,
      rightW,
      panelH,
      '3-DOF Torso Observability Wall',
      'Pure IMU vs Anchor'
    );

    var cardGap = 10;
    var statusH = 92;
    var subH = rightBox.h - statusH - 8;
    var subW = Math.floor((rightBox.w - cardGap) * 0.5);

    var cases = [
      {
        x: rightBox.x,
        title: 'Case A: Diagonal Lean',
        sub: 'Twist = 0 deg | Lean Az = ' + fmtSigned(leanTwistDeg, 0) + ' deg',
        leanAzDeg: leanTwistDeg,
        mountTwistDeg: 0,
        col: P.cyan
      },
      {
        x: rightBox.x + subW + cardGap,
        title: 'Case B: Straight Lean + Twist',
        sub: 'Lean Az = 0 deg | Twist = ' + fmtSigned(-leanTwistDeg, 0) + ' deg',
        leanAzDeg: 0,
        mountTwistDeg: -leanTwistDeg,
        col: P.amber
      }
    ];

    var ci;
    for (ci = 0; ci < cases.length; ci++) {
      var cs = cases[ci];
      ctx.save();
      D.roundRect(ctx, cs.x, rightBox.y, subW, subH, 7);
      ctx.fillStyle = 'rgba(8, 13, 25, 0.72)';
      ctx.fill();
      ctx.strokeStyle = extAnchor ? P.emerald : P.panelBorder;
      ctx.lineWidth = 1.2;
      ctx.stroke();
      ctx.restore();

      drawText(ctx, cs.title, cs.x + 10, rightBox.y + 15, { font: '700 11px ' + FONT_SANS, color: cs.col });
      drawText(ctx, cs.sub, cs.x + 10, rightBox.y + 31, { font: '500 9.5px ' + FONT_MONO, color: P.muted });

      // Top-down torso lean projection circle
      var scx = cs.x + subW * 0.5;
      var scy = rightBox.y + 124;
      var srad = Math.min(62, subW * 0.30);

      ctx.save();
      ctx.strokeStyle = P.grid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(scx, scy, srad, 0, Math.PI * 2);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(scx - srad, scy);
      ctx.lineTo(scx + srad, scy);
      ctx.moveTo(scx, scy - srad);
      ctx.lineTo(scx, scy + srad);
      ctx.stroke();
      ctx.restore();

      // True world lean vector (displacement of chest/CoM in world XZ)
      var azRad = M.deg2rad(cs.leanAzDeg);
      var leanLen = srad * (0.68 + breath);
      var chX = scx + Math.sin(azRad) * leanLen;
      var chY = scy - Math.cos(azRad) * leanLen;

      // Pelvis center
      ctx.save();
      ctx.fillStyle = P.muted;
      ctx.beginPath();
      ctx.arc(scx, scy, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      // Spine link in top-down view
      D.drawStickLimb(ctx, scx, scy, chX, chY, cs.col, 4.5, P.white);

      // Draw rotated tracker PCB chip frame on CHEST
      var chipYawRad = M.deg2rad(cs.mountTwistDeg);
      ctx.save();
      ctx.translate(chX, chY);
      ctx.rotate(chipYawRad);
      D.roundRect(ctx, -12, -8, 24, 16, 3);
      ctx.fillStyle = P.bg;
      ctx.fill();
      ctx.strokeStyle = cs.col;
      ctx.lineWidth = 1.6;
      ctx.stroke();
      D.drawArrow(ctx, 0, -8, 0, -20, cs.col, 1.8, 5);
      ctx.restore();

      // If external HMD/CoM anchor is ON, draw the distinguishing world translation arrow!
      if (extAnchor) {
        D.drawVector(ctx, scx, scy, Math.sin(azRad) * (srad * 0.92), -Math.cos(azRad) * (srad * 0.92), P.emerald, 'a_CoM', {
          width: 2.2,
          labelOffset: 10
        });
      }

      // IMU-local tilt reading (IDENTICAL in both cases!)
      var imuTiltAz = M.wrapDeg(cs.leanAzDeg - cs.mountTwistDeg);
      var readY = rightBox.y + subH - 68;
      ctx.save();
      D.roundRect(ctx, cs.x + 8, readY, subW - 16, 60, 5);
      ctx.fillStyle = 'rgba(18, 27, 48, 0.85)';
      ctx.fill();
      ctx.strokeStyle = P.grid;
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.restore();

      drawText(ctx, 'Pure-IMU Sensor Reading:', cs.x + 14, readY + 13, { font: '600 9.5px ' + FONT_SANS, color: P.muted });
      drawText(ctx, 'tilt=' + leanMagDeg.toFixed(1) + ' deg  localAz=' + fmtSigned(imuTiltAz, 0) + ' deg', cs.x + 14, readY + 29, {
        font: '700 10px ' + FONT_MONO,
        color: P.text
      });
      drawText(
        ctx,
        extAnchor ? ('World a_CoM az: ' + fmtSigned(cs.leanAzDeg, 0) + ' deg') : '3-DOF rotational constraint: NONE',
        cs.x + 14,
        readY + 46,
        { font: '600 9.5px ' + FONT_MONO, color: extAnchor ? P.emerald : P.coral }
      );
    }

    // Bottom Observability Verdict Box
    var stY = rightBox.y + subH + 8;
    ctx.save();
    D.roundRect(ctx, rightBox.x, stY, rightBox.w, statusH, 7);
    ctx.fillStyle = extAnchor ? D.alphaColor(P.emerald, 0.10) : D.alphaColor(P.coral, 0.10);
    ctx.fill();
    ctx.strokeStyle = extAnchor ? D.alphaColor(P.emerald, 0.55) : D.alphaColor(P.coral, 0.55);
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.restore();

    D.drawBadge(
      ctx,
      rightBox.x + 10,
      stY + 10,
      extAnchor
        ? 'DEGENERACY BROKEN: External HMD p_neck / CoM Anchor Distinguishes Cases A & B'
        : '3-DOF WALL: Cases A & B Yield IDENTICAL Pure-IMU Angles -> HOLD',
      extAnchor ? P.emerald : P.coral,
      'left'
    );

    D.wrapText(
      ctx,
      extAnchor
        ? 'World-frame HMD p_neck and [0.25, 0.90] Hz CoM translation point along the true world lean azimuth, separating diagonal lean (' + fmtSigned(leanTwistDeg, 0) + ' deg) from static mounting twist.'
        : 'HIP -> WAIST -> CHEST behaves as a 3-DOF ball-and-socket chain with zero instantaneous rotational equality constraints. Ambiguity = ' + Math.abs(leanTwistDeg).toFixed(0) + ' deg without an external anchor.',
      rightBox.x + 12,
      stY + 36,
      rightBox.w - 24,
      15,
      { font: '500 11px ' + FONT_SANS, color: P.text }
    );
  }

  E.registerDemo({
    id: 5,
    slug: 'mod-5',
    shortTitle: 'Neck Pivot & 3-DOF Wall',
    title: '5. Torso Loop, Neck Pivot (p_neck) & 3-DOF Wall',
    subtitle: 'Shifting HMD acceleration to the cervical neck pivot cuts head-glance noise 3.6x while respecting the hard 3-DOF torso observability wall.',
    badge: 'Torso',
    hasRealCapture: true,
    hasSandbox: true,
    defaultMode: 'real',
    autoPlay: true,
    durationSec: { real: 14.0, sandbox: 12.0 },
    controls: [
      {
        id: 'show_pneck',
        type: 'toggle',
        label: 'Anchor Point',
        onLabel: 'p_neck PIVOT',
        offLabel: 'RAW HMD',
        default: true,
        modes: ['real']
      },
      {
        id: 'head_glance',
        type: 'slider',
        label: 'Head Glance Angle',
        min: -90,
        max: 90,
        step: 1,
        default: 55,
        unit: 'deg',
        modes: ['sandbox']
      },
      {
        id: 'torso_lean',
        type: 'slider',
        label: 'Torso Lean / Twist',
        min: -35,
        max: 35,
        step: 1,
        default: 22,
        unit: 'deg',
        modes: ['sandbox']
      },
      {
        id: 'ext_anchor',
        type: 'toggle',
        label: 'External HMD/CoM Anchor',
        onLabel: 'ANCHOR ON',
        offLabel: 'PURE IMU ONLY',
        default: false,
        modes: ['sandbox']
      }
    ],
    explainer: {
      physics: [
        'When a VR user glances rapidly sideways, the headset sits ~10 cm forward (headShift) and ~10 cm above (neckLength) the cervical pivot, swinging along an arc that injects false horizontal acceleration into CHEST heading. FrontEndSignalBus computes p_neck = p_hmd + headShift*R[:,2] - neckLength*R[:,1] and gates fast turns above wHmd = 180 deg/s, cutting chest heading noise 3.6x.',
        'Across the torso loop (HIP-WAIST-CHEST via E0, E1, and chord E8), BodyHeading solves the 2-node Cauchy-IRLS cycle algebraically (scale = 6.0 deg, 8 iterations). In alpha/v2 V3, fast torsoSupport stays inside Svf4FastObserver while HeadingActuator.blendBody passes torsoSupport = 0.0 so fast torso bonuses never leak into the 7x7 background fusion matrix.',
        'Literature-confirmed 3-DOF torso observability wall: because spine joints have 3 rotational DOFs, pure IMUs have zero instantaneous rotational equality constraints across HIP -> WAIST -> CHEST. A diagonal upper-body lean with zero twist produces the exact same pure-IMU sensor reading as a straight lean with mounting twist unless an external HMD p_neck / CoM translational anchor breaks the degeneracy.'
      ],
      whatToWatch: [
        'In Real Capture (023041, 254.0..268.0 s), watch the wHmd > 180 deg/s guard light up during the brisk 226.6 deg/s turn (86.3 deg peak gaze) while p_neck cuts accel RMS 0.954 -> 0.717 m/s^2.',
        'In Interactive Sandbox, drag Torso Lean / Twist with External HMD/CoM Anchor OFF and verify both Case A and Case B report identical pure-IMU tilt and local azimuth.',
        'Toggle External HMD/CoM Anchor ON to see world-frame CoM translation immediately separate the two cases.'
      ],
      codeRefs: [
        'FrontEndSignalBus.kt:284-286,304-325',
        'BodyHeading.kt:24-38,86-111',
        'HeadingActuator.kt:748 (V3 torsoSupport=0)',
        'BackgroundStraps.kt:584-614 (CoM rho)'
      ],
      links: [
        { label: 'Design Ch. 02: Fast Observers & Straps', href: '../design/02_fast_observers_and_straps.md' },
        { label: 'Design Ch. 03: Online Mounting Zone 1A', href: '../design/03_seated_drift_and_online_mounting.md' }
      ]
    },
    init: function (api) {
      return {
        cache: buildMod5Cache(api.signals.torso_neck_pivot),
        lastReal: null,
        lastSandbox: null
      };
    },
    render: function (ctx, w, h, t, dt, state, api) {
      D.clear(ctx, w, h);
      if (api.getMode() === 'real') {
        renderMod5Real(ctx, w, h, t, state, api);
      } else {
        renderMod5Sandbox(ctx, w, h, t, state, api);
      }
    },
    getDynamicCard: function (state, api) {
      if (api.getMode() === 'real') {
        var r = state.lastReal;
        var guard = r && r.guardActive;
        return {
          title: guard ? 'Fast Head-Turn Guard Triggered (wHmd > 180 deg/s)' : 'Cervical Pivot p_neck Decoupling Head Glances',
          subtitle: 'Real Capture 023041 [254.0..268.0 s] | Peak 86.3 deg / 226.6 deg/s',
          badge: guard ? 'GUARD ACTIVE' : 'DECOUPLED',
          accent: guard ? P.coral : P.emerald,
          summary: guard
            ? 'Instantaneous head angular rate exceeds MAX_W_HMD_DEG_S (180 deg/s), masking the HMD sample so centrifugal head-whip cannot perturb CHEST yaw.'
            : 'Shifting anchor from raw HMD to p_neck drops horizontal acceleration RMS from 0.954 to 0.717 m/s^2 (peak 4.494 -> 3.595 m/s^2) while CHEST stays immune to gaze.',
          kv: [
            { k: 'Live |a_hmd|', v: (r ? r.aHmd.toFixed(2) : '0.00') + ' m/s^2' },
            { k: 'Live |a_neck|', v: (r ? r.aNeck.toFixed(2) : '0.00') + ' m/s^2' },
            { k: 'Gaze Diff', v: fmtSigned(r ? r.gazeDiff : 0, 1) + ' deg' },
            { k: 'HMD Rate', v: (r ? r.wHmd.toFixed(1) : '0.0') + ' deg/s' }
          ]
        };
      }
      var sb = state.lastSandbox;
      var ext = sb && sb.extAnchor;
      return {
        title: ext ? 'External Anchor Breaks 3-DOF Torso Degeneracy' : 'Pure-IMU 3-DOF Spine Wall (Identical Angles)',
        subtitle: 'Interactive V3 Torso Triangle + Observability Wall',
        badge: ext ? 'OBSERVABLE' : '3-DOF WALL',
        accent: ext ? P.emerald : P.coral,
        summary: ext
          ? 'World-frame HMD p_neck and [0.25, 0.90] Hz CoM translation anchor the true lean azimuth, separating diagonal lean from static mounting twist.'
          : 'Without an external translational anchor, diagonal lean + zero twist and straight lean + mounting twist produce identical pure-IMU joint readings, requiring HOLD.',
        kv: [
          { k: 'Head Glance', v: fmtSigned(sb ? sb.glanceDeg : 0, 0) + ' deg' },
          { k: 'Lean / Twist', v: fmtSigned(sb ? sb.leanTwistDeg : 0, 0) + ' deg' },
          { k: 'V3 blendBody', v: 'torsoSupport = 0.0' },
          { k: 'Observability', v: ext ? 'Anchored (HMD+CoM)' : 'Unobservable (HOLD)' }
        ]
      };
    },
    getMetrics: function (state, api) {
      if (api.getMode() === 'real') {
        return [
          { label: 'Raw HMD Accel', value: '0.954 m/s^2', note: 'Peak 4.494 m/s^2 on 023041', color: P.coral },
          { label: 'p_neck Accel', value: '0.717 m/s^2', note: 'Peak 3.595 m/s^2 (-25% RMS)', color: P.emerald },
          { label: 'Peak Head Glance', value: '86.3 deg', note: 'Peak rate 226.6 deg/s', color: P.cyan },
          { label: 'Turn Guard Cutoff', value: '180 deg/s', note: 'Cuts chest noise 3.6x', color: P.amber }
        ];
      }
      return [
        { label: 'p_neck Offsets', value: '0.10 / 0.10 m', note: 'headShift & neckLength', color: P.emerald },
        { label: 'CoM Bandpass', value: '0.25-0.90 Hz', note: 'LP4+HP2, r >= 0.92, |d|<=10d', color: P.cyan },
        { label: 'V3 Decoupling', value: 'torsoSup = 0', note: '7W/0L Normal Pareto win', color: P.emerald },
        { label: '3-DOF Constraints', value: '0 pure-IMU', note: 'Needs HMD/CoM or Zone 1A', color: P.coral }
      ];
    }
  });

  /* ==================== MODULE 6: Seated / Lying Drift & HOLD ==================== */

  function buildMod6Cache(sig) {
    if (!sig || !sig.t_s || !sig.drift_trajectory || !sig.drift_trajectory.t_s) {
      return null;
    }
    var n = sig.t_s.length;
    var t0 = sig.t_s[0];
    var tRel = new Array(n);
    var i;
    for (i = 0; i < n; i++) {
      tRel[i] = sig.t_s[i] - t0;
    }
    var dtj = sig.drift_trajectory;
    var m = dtj.t_s.length;
    var dT0 = dtj.t_s[0];
    var dRelMin = new Array(m);
    for (i = 0; i < m; i++) {
      dRelMin[i] = (dtj.t_s[i] - dT0) / 60.0;
    }
    return {
      sig: sig,
      dtj: dtj,
      t0: t0,
      dur: tRel[n - 1],
      tRel: tRel,
      dT0: dT0,
      dDurMin: dRelMin[m - 1],
      dRelMin: dRelMin,
      breathSpanMin0: (t0 - dT0) / 60.0,
      breathSpanMin1: (sig.t_s[n - 1] - dT0) / 60.0
    };
  }

  function renderMod6Real(ctx, w, h, t, state, api) {
    var cache = state.cache;
    if (!cache) {
      cache = buildMod6Cache(api.signals.seated_breathing);
      state.cache = cache;
    }
    if (!cache) {
      D.panel(ctx, 10, 10, w - 20, h - 20, 'Module 6 - Missing seated_breathing Signal', 'Check real_signals.js');
      return;
    }

    var sig = cache.sig;
    var dtj = cache.dtj;
    var showCollider = Boolean(api.getControl('show_collider'));
    var tClamped = M.clamp(t, 0, cache.dur);
    var tAbs = cache.t0 + tClamped;
    var tMin = (tAbs - cache.dT0) / 60.0;

    var rawWy = M.sampleSeries(cache.tRel, sig.chest_wy_deg_s, tClamped);
    var blkWy = M.sampleSeries(cache.tRel, sig.blk5_wy_deg_s, tClamped);
    var sharkErr = M.sampleSeries(cache.dRelMin, dtj.shark_err_deg, tMin);
    var stockErr = M.sampleSeries(cache.dRelMin, dtj.stock_err_deg, tMin);
    var seatedApp = M.sampleSeries(cache.dRelMin, dtj.seated_applied_deg, tMin);
    var seatedDpm = M.sampleSeries(cache.dRelMin, dtj.seated_est_dpm, tMin);

    state.lastReal = {
      tAbs: tAbs,
      rawWy: rawWy,
      blkWy: blkWy,
      sharkErr: sharkErr,
      stockErr: stockErr,
      seatedApp: seatedApp,
      seatedDpm: seatedDpm,
      showCollider: showCollider
    };

    var pad = 10;
    var gap = 10;
    var leftW = Math.round((w - pad * 2 - gap) * 0.49);
    var rightW = w - pad * 2 - gap - leftW;
    var panelH = h - pad * 2;

    // Left panel: 0.28 Hz breathing gyro vs 5 s blk5 + paired 10 s combiner readout
    var leftBox = D.panel(
      ctx,
      pad,
      pad,
      leftW,
      panelH,
      '031027 Breathing [1525..1585 s]',
      '0.28 Hz | 7.3x cut'
    );

    var lFootH = 74;
    D.drawLegend(ctx, leftBox.x + 44, leftBox.y, [
      { label: 'Raw wy (std 1.353 deg/s)', color: P.coral },
      { label: '5s blk5 (std 0.185 deg/s)', color: P.emerald }
    ], { itemGap: 10, fontSize: 10 });

    var axL = D.axes(ctx, { x: leftBox.x, y: leftBox.y + 18, w: leftBox.w, h: leftBox.h - lFootH - 22 }, {
      xMin: 0,
      xMax: cache.dur,
      yMin: -8.5,
      yMax: 8.5,
      xTicks: 6,
      yTicks: 4,
      yZeroLine: true,
      xLabel: 'Seated Capture Time (s)',
      yLabel: 'wy (deg/s)',
      padTop: 10,
      padBottom: 28,
      fmtX: function (v) { return (cache.t0 + v).toFixed(0) + 's'; }
    });

    // Optional breathing collider gate highlight
    if (showCollider) {
      var yTopC = axL.ty(1.5);
      var yBotC = axL.ty(-1.5);
      ctx.save();
      ctx.fillStyle = D.alphaColor(P.amber, 0.12);
      ctx.fillRect(axL.plot.x, yTopC, axL.plot.w, yBotC - yTopC);
      ctx.strokeStyle = D.alphaColor(P.amber, 0.6);
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(axL.plot.x, yTopC);
      ctx.lineTo(axL.plot.x + axL.plot.w, yTopC);
      ctx.moveTo(axL.plot.x, yBotC);
      ctx.lineTo(axL.plot.x + axL.plot.w, yBotC);
      ctx.stroke();
      ctx.restore();
      drawText(ctx, 'Naive |w|<1.5 gate clips asymmetric breaths (collider)', axL.plot.x + 6, yTopC - 8, {
        font: '600 9.5px ' + FONT_MONO,
        color: P.amber
      });
    }

    D.plotCurve(ctx, axL, cache.tRel, sig.chest_wy_deg_s, { color: P.coral, width: 1.5, fillAlpha: 0.10 });
    D.plotCurve(ctx, axL, cache.tRel, sig.blk5_wy_deg_s, { color: P.emerald, width: 2.4 });
    D.drawPlayhead(ctx, axL, tClamped, tAbs.toFixed(1) + 's', P.cyan);

    // Paired 10 s combiner & collider info card at bottom of left panel
    var lfY = leftBox.y + leftBox.h - lFootH;
    ctx.save();
    D.roundRect(ctx, leftBox.x, lfY, leftBox.w, lFootH, 7);
    ctx.fillStyle = 'rgba(8, 13, 25, 0.74)';
    ctx.fill();
    ctx.strokeStyle = P.grid;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.restore();

    D.drawBadge(ctx, leftBox.x + 8, lfY + 7, 'Paired 10s Combiner: LEAK_5S 0.3072 -> LEAK_10S 0.1816', P.emerald, 'left');
    drawText(
      ctx,
      'Live wy = ' + fmtSigned(rawWy, 2) + ' deg/s   |   5s blk5 = ' + fmtSigned(blkWy, 3) + ' deg/s',
      leftBox.x + 10,
      lfY + 37,
      { font: '600 10.5px ' + FONT_MONO, color: P.text }
    );
    drawText(
      ctx,
      'Stagger (slot*14)%125 cuts blk5 cost 11.3x; corr(wy,wz)=+0.467 collider avoided.',
      leftBox.x + 10,
      lfY + 57,
      { font: '500 9.5px ' + FONT_SANS, color: P.muted }
    );

    // Right panel: 10-minute seated drift trajectory [1080..1680 s]
    var rightBox = D.panel(
      ctx,
      pad + leftW + gap,
      pad,
      rightW,
      panelH,
      '10-Min Seated CHEST [1080..1680 s]',
      '2.71 vs 18.82 MAE'
    );

    D.drawLegend(ctx, rightBox.x + 8, rightBox.y, [
      { label: 'alpha/v2 (2.71 MAE)', color: P.cyan },
      { label: 'Stock (18.82 MAE)', color: P.coral, dash: [5, 3] },
      { label: 'Applied (deg)', color: P.emerald }
    ], { itemGap: 10, fontSize: 9.5, maxW: rightBox.w - 16 });

    var axR = D.axes(ctx, { x: rightBox.x, y: rightBox.y + 18, w: rightBox.w, h: rightBox.h - lFootH - 22 }, {
      xMin: 0,
      xMax: cache.dDurMin,
      yMin: -26,
      yMax: 8,
      xTicks: 5,
      yTicks: 5,
      yZeroLine: true,
      xLabel: 'Seated Elapsed Time (min, from 1080 s)',
      yLabel: 'Yaw Err (deg)',
      padTop: 10,
      padBottom: 28,
      fmtX: function (v) { return v.toFixed(0) + 'm'; }
    });

    D.drawSpanV(ctx, axR, cache.breathSpanMin0, cache.breathSpanMin1, 'Breath Win', P.violet, { alpha: 0.16, yOffset: axR.plot.h - 24 });
    D.plotCurve(ctx, axR, cache.dRelMin, dtj.stock_err_deg, { color: P.coral, width: 1.9, dash: [5, 3] });
    D.plotCurve(ctx, axR, cache.dRelMin, dtj.seated_applied_deg, { color: P.emerald, width: 1.9, fillAlpha: 0.12 });
    D.plotCurve(ctx, axR, cache.dRelMin, dtj.shark_err_deg, { color: P.cyan, width: 2.3 });
    D.drawPlayhead(ctx, axR, tMin, fmtSigned(sharkErr, 1) + ' deg', P.cyan);

    // Bottom readout strip on right panel
    var rfY = rightBox.y + rightBox.h - lFootH;
    ctx.save();
    D.roundRect(ctx, rightBox.x, rfY, rightBox.w, lFootH, 7);
    ctx.fillStyle = 'rgba(8, 13, 25, 0.74)';
    ctx.fill();
    ctx.strokeStyle = P.grid;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.restore();

    D.drawBadge(ctx, rightBox.x + 8, rfY + 7, 'HOLD + 3D_PCB_RLS_2comp (C^0 <= 0.0501 deg)', P.cyan, 'left');
    drawText(
      ctx,
      'SHARK err: ' + fmtSigned(sharkErr, 2) + ' deg   |   Stock err: ' + fmtSigned(stockErr, 2) + ' deg',
      rightBox.x + 10,
      rfY + 37,
      { font: '600 10.5px ' + FONT_MONO, color: P.text }
    );
    drawText(
      ctx,
      'Seated applied: ' + fmtSigned(seatedApp, 2) + ' deg   |   Est rate: ' + fmtSigned(seatedDpm, 2) + ' deg/min',
      rightBox.x + 10,
      rfY + 57,
      { font: '500 10px ' + FONT_MONO, color: P.emerald }
    );
  }

  var POSTURE_PRESETS = {
    stand: { label: 'Stand', pitchDeg: 0, rollDeg: 0, note: 'Upright (+Y aligned with PCB Y)' },
    sit: { label: 'Sit', pitchDeg: 18, rollDeg: 0, note: 'Seated slight recline (18 deg pitch)' },
    supine: { label: 'Supine', pitchDeg: 86, rollDeg: 0, note: 'Lying flat on back (+Y along PCB Z)' },
    sidelie: { label: 'Side-Lie', pitchDeg: 82, rollDeg: 88, note: 'Lying on side (+Y along PCB X)' }
  };

  function computeGpcbFromPitchRoll(pitchDeg, rollDeg) {
    // Shared R = R_x(-pitch) * R_y(roll) -> g_pcb = R^T * [0, 1, 0]^T matches rot3 y2 identically
    var p = M.deg2rad(pitchDeg);
    var r = M.deg2rad(rollDeg);
    var cp = Math.cos(p);
    var sp = Math.sin(p);
    var cr = Math.cos(r);
    var sr = Math.sin(r);
    var gx = sp * sr;
    var gy = cp;
    var gz = sp * cr;
    var nrm = Math.hypot(gx, gy, gz) || 1;
    return [gx / nrm, gy / nrm, gz / nrm];
  }

  function renderMod6Sandbox(ctx, w, h, t, dt, state, api) {
    var postureKey = String(api.getControl('posture') || 'sit');
    var preset = POSTURE_PRESETS[postureKey] || POSTURE_PRESETS.sit;
    var biasMag = Number(api.getControl('pcb_bias'));
    if (!isFinite(biasMag)) biasMag = 2.4;
    var holdPolicy = Boolean(api.getControl('unobs_policy'));

    if (!isFinite(state.curPitch)) state.curPitch = preset.pitchDeg;
    if (!isFinite(state.curRoll)) state.curRoll = preset.rollDeg;
    var blend = dt > 0 ? (1 - Math.exp(-7.0 * dt)) : 1.0;
    state.curPitch = M.lerp(state.curPitch, preset.pitchDeg, blend);
    state.curRoll = M.lerp(state.curRoll, preset.rollDeg, blend);

    // Fixed 3D chip-frame bias unit direction (non-trivial across all 3 PCB axes!)
    // b_dir = [-0.58, 0.52, -0.63] -> changes sign & magnitude when lying supine or side-lying!
    var bUnit = [-0.577, 0.520, -0.629];
    var bVec = [bUnit[0] * biasMag, bUnit[1] * biasMag, bUnit[2] * biasMag];
    var gPcb = computeGpcbFromPitchRoll(state.curPitch, state.curRoll);
    var wYawTrueDpm = gPcb[0] * bVec[0] + gPcb[1] * bVec[1] + gPcb[2] * bVec[2];
    var wYaw1DStandDpm = bVec[1]; // Naive 1D yaw bias assumes upright +Y forever

    // Simulate 10-minute drift trajectory (0..10 min) with pre-sit applied yaw = +14.0 deg
    var preSitYaw = 14.0;
    var nPts = 81;
    var xs = new Array(nPts);
    var errRaw = new Array(nPts);
    var errShark = new Array(nPts);
    var errBleed = new Array(nPts);
    var err1D = new Array(nPts);
    var i;
    for (i = 0; i < nPts; i++) {
      var min = (i / (nPts - 1)) * 10.0;
      xs[i] = min;
      // Uncompensated raw IMU accumulates wYawTrueDpm * min on top of 0 (or relative to preSit)
      errRaw[i] = wYawTrueDpm * min;
      // 3D b_pcb + HOLD tracks wYawTrueDpm with small Loewner deadband residual (~12%)
      var residFrac = 0.11;
      errShark[i] = wYawTrueDpm * min * residFrac + 0.35 * Math.sin(min * 0.9);
      // Naive 1D yaw bias subtracts upright b_y even while supine/side-lying!
      err1D[i] = (wYawTrueDpm - wYaw1DStandDpm) * min;
      // Zero-bleed decays preSitYaw toward 0 over tau = 2.2 min AND misses 3D bias
      var bleedDrop = preSitYaw * (1 - Math.exp(-min / 2.2));
      errBleed[i] = errShark[i] - bleedDrop;
    }

    // Playhead mapped onto 0..10 min
    var playMin = (t / 16.0) * 10.0;
    // B2 6.0 min phi_pcb rollover phase
    var phiMin = playMin % 6.0;
    var justRolled = playMin >= 6.0 && (playMin - 6.0) < 0.85;
    // STFT slow-turn veto bar (steady PCB bias stays low ~0.14; small pulse around min 7.5)
    var stftPulse = Math.exp(-Math.pow((playMin - 7.4) / 0.55, 2)) * 0.44;
    var stftRatio = 0.13 + stftPulse;
    var stftVetoed = stftRatio > 0.40;

    state.lastSandbox = {
      postureKey: postureKey,
      postureLabel: preset.label,
      biasMag: biasMag,
      holdPolicy: holdPolicy,
      gPcb: gPcb,
      bVec: bVec,
      wYawTrueDpm: wYawTrueDpm,
      wYaw1DStandDpm: wYaw1DStandDpm,
      phiMin: phiMin,
      justRolled: justRolled,
      stftRatio: stftRatio,
      stftVetoed: stftVetoed,
      playMin: playMin
    };

    var pad = 10;
    var gap = 10;
    var leftW = Math.round((w - pad * 2 - gap) * 0.45);
    var rightW = w - pad * 2 - gap - leftW;
    var panelH = h - pad * 2;

    // Left Panel: Animated Torso/PCB Box + 3D b_pcb Projection onto Gravity g
    var leftBox = D.panel(
      ctx,
      pad,
      pad,
      leftW,
      panelH,
      '3D PCB Bias b_pcb vs Gravity g',
      preset.label + ' | w = g . b'
    );

    var lFootH = 98;
    var lfY = leftBox.y + leftBox.h - lFootH;
    var boxAreaH = leftBox.h - lFootH;
    var cx = leftBox.x + leftBox.w * 0.48;
    var cy = leftBox.y + boxAreaH * 0.52;

    // Draw fixed world +Y (up) gravity axis reference
    D.drawVector(ctx, cx, cy + 56, 0, -138, P.amber, 'World +Y (-g)', { width: 2.0, labelOffset: 10 });

    // Project 3D torso/PCB box cleanly using shared R = R_x(-pitch) * R_y(roll)
    var pRad = M.deg2rad(state.curPitch);
    var rRad = M.deg2rad(state.curRoll);
    var cosP = Math.cos(pRad);
    var sinP = Math.sin(pRad);
    var cosR = Math.cos(rRad);
    var sinR = Math.sin(rRad);

    function rot3(vx, vy, vz) {
      // Roll around torso Y, then pitch R_x(-p) so world +Y projection y2 === g_pcb . v
      var x1 = vx * cosR - vz * sinR;
      var z1 = vx * sinR + vz * cosR;
      var y1 = vy;
      var y2 = y1 * cosP + z1 * sinP;
      var z2 = -y1 * sinP + z1 * cosP;
      var x2 = x1;
      // Orthographic isometric-like projection (view slightly from front-right)
      var sx = cx + x2 * 0.92 + z2 * 0.42;
      var sy = cy - y2 * 0.92 + z2 * 0.24 - x2 * 0.14;
      return { x: sx, y: sy };
    }

    // Draw torso silhouette behind PCB box
    var tTop = rot3(0, 62, 0);
    var tBot = rot3(0, -52, 0);
    D.drawStickLimb(ctx, tBot.x, tBot.y, tTop.x, tTop.y, D.alphaColor(P.muted, 0.55), 14, P.panelBorder);

    // Draw 3D PCB box (corners)
    var hw = 24;
    var hh = 30;
    var hd = 11;
    var frontFace = [
      rot3(-hw, -hh, hd),
      rot3(hw, -hh, hd),
      rot3(hw, hh, hd),
      rot3(-hw, hh, hd)
    ];
    var backFace = [
      rot3(-hw, -hh, -hd),
      rot3(hw, -hh, -hd),
      rot3(hw, hh, -hd),
      rot3(-hw, hh, -hd)
    ];

    ctx.save();
    // Back face
    ctx.beginPath();
    ctx.moveTo(backFace[0].x, backFace[0].y);
    for (i = 1; i < 4; i++) ctx.lineTo(backFace[i].x, backFace[i].y);
    ctx.closePath();
    ctx.fillStyle = D.alphaColor(P.cyan, 0.10);
    ctx.fill();
    ctx.strokeStyle = D.alphaColor(P.cyan, 0.45);
    ctx.lineWidth = 1.2;
    ctx.stroke();

    // Connecting edges
    for (i = 0; i < 4; i++) {
      ctx.beginPath();
      ctx.moveTo(backFace[i].x, backFace[i].y);
      ctx.lineTo(frontFace[i].x, frontFace[i].y);
      ctx.stroke();
    }

    // Front face
    ctx.beginPath();
    ctx.moveTo(frontFace[0].x, frontFace[0].y);
    for (i = 1; i < 4; i++) ctx.lineTo(frontFace[i].x, frontFace[i].y);
    ctx.closePath();
    ctx.fillStyle = D.alphaColor(P.cyan, 0.20);
    ctx.fill();
    ctx.strokeStyle = P.cyan;
    ctx.lineWidth = 1.8;
    ctx.stroke();
    ctx.restore();

    // PCB axes mini triad (unlabeled inside box to prevent overlap; color-coded arrows)
    var orig = rot3(0, 0, 0);
    var axX = rot3(34, 0, 0);
    var axY = rot3(0, 38, 0);
    var axZ = rot3(0, 0, 32);
    D.drawArrow(ctx, orig.x, orig.y, axX.x, axX.y, D.alphaColor(P.muted, 0.7), 1.3, 5);
    D.drawArrow(ctx, orig.x, orig.y, axY.x, axY.y, D.alphaColor(P.muted, 0.7), 1.3, 5);
    D.drawArrow(ctx, orig.x, orig.y, axZ.x, axZ.y, D.alphaColor(P.muted, 0.7), 1.3, 5);

    // Fixed 3D chip-frame bias vector b_pcb rotating with the PCB
    var bScale = 24.0;
    var bTip = rot3(bVec[0] * bScale, bVec[1] * bScale, bVec[2] * bScale);
    var bDx = bTip.x - orig.x;
    var bDy = bTip.y - orig.y;
    D.drawVector(ctx, orig.x, orig.y, bDx, bDy, P.cyan, '', { width: 2.8 });

    // Projection of b_pcb onto world vertical +Y axis (emerald arrow + dashed drop line)
    var projPx = M.clamp(-wYawTrueDpm * 22.0, -76, 76);
    ctx.save();
    ctx.strokeStyle = D.alphaColor(P.emerald, 0.50);
    ctx.lineWidth = 1.2;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(bTip.x, bTip.y);
    ctx.lineTo(orig.x, orig.y + projPx);
    ctx.stroke();
    ctx.restore();
    D.drawVector(ctx, orig.x, orig.y, 0, projPx, P.emerald, '', { width: 3.0 });

    // Clean top-left legend & non-overlapping labels for b_pcb and w_yaw
    D.drawLegend(ctx, leftBox.x + 4, leftBox.y, [
      { label: 'b_pcb (chip)', color: P.cyan },
      { label: 'w_yaw (g . b)', color: P.emerald },
      { label: 'World +Y', color: P.amber }
    ], { itemGap: 8, fontSize: 9.5, maxW: leftBox.w - 8 });

    var bLblX = M.clamp(bTip.x + (bDx >= 0 ? 18 : -18), leftBox.x + 26, leftBox.x + leftBox.w - 26);
    var bLblY = M.clamp(bTip.y + (bDy >= 0 ? 12 : -12), leftBox.y + 30, lfY - 12);
    var wLblSide = bDx >= 0 ? -1 : 1;
    var wLblX = M.clamp(orig.x + wLblSide * 32, leftBox.x + 26, leftBox.x + leftBox.w - 26);
    var wLblY = M.clamp(orig.y + projPx * 0.55, leftBox.y + 30, lfY - 12);
    if (Math.abs(bLblX - wLblX) < 42 && Math.abs(bLblY - wLblY) < 14) {
      wLblY = M.clamp(wLblY + (wLblY > cy ? -16 : 16), leftBox.y + 30, lfY - 12);
    }
    drawText(ctx, 'b_pcb', bLblX, bLblY, { font: '700 10px ' + FONT_MONO, color: P.cyan, align: 'center' });
    drawText(ctx, 'w_yaw', wLblX, wLblY, { font: '700 10px ' + FONT_MONO, color: P.emerald, align: 'center' });

    // Footer card inside left panel
    ctx.save();
    D.roundRect(ctx, leftBox.x, lfY, leftBox.w, lFootH, 7);
    ctx.fillStyle = 'rgba(8, 13, 25, 0.74)';
    ctx.fill();
    ctx.strokeStyle = P.grid;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.restore();

    drawText(
      ctx,
      'g_pcb = [' + gPcb[0].toFixed(2) + ', ' + gPcb[1].toFixed(2) + ', ' + gPcb[2].toFixed(2) + ']',
      leftBox.x + 10,
      lfY + 15,
      { font: '600 10.5px ' + FONT_MONO, color: P.amber }
    );
    drawText(
      ctx,
      'b_pcb = [' + fmtSigned(bVec[0], 2) + ', ' + fmtSigned(bVec[1], 2) + ', ' + fmtSigned(bVec[2], 2) + '] dpm',
      leftBox.x + 10,
      lfY + 33,
      { font: '600 10.5px ' + FONT_MONO, color: P.cyan }
    );
    drawText(
      ctx,
      'True 3D w_yaw = g_pcb . b_pcb = ' + fmtSigned(wYawTrueDpm, 2) + ' deg/min',
      leftBox.x + 10,
      lfY + 53,
      { font: '700 11px ' + FONT_MONO, color: P.emerald }
    );
    var err1DDpm = wYawTrueDpm - wYaw1DStandDpm;
    drawText(
      ctx,
      'Naive 1D upright bias predicts ' + fmtSigned(wYaw1DStandDpm, 2) + ' dpm (err ' + fmtSigned(err1DDpm, 2) + ' dpm)',
      leftBox.x + 10,
      lfY + 73,
      { font: '500 10px ' + FONT_MONO, color: Math.abs(err1DDpm) > 0.5 ? P.coral : P.muted }
    );
    drawText(
      ctx,
      preset.note,
      leftBox.x + 10,
      lfY + 89,
      { font: '500 9.5px ' + FONT_SANS, color: P.muted }
    );

    // Right Panel: Live Drift Trajectory (top) + STFT Veto & B2 6-min Rollover Gauges (bottom)
    var rightBox = D.panel(
      ctx,
      pad + leftW + gap,
      pad,
      rightW,
      panelH,
      '10-Min Drift: HOLD + 3D b_pcb',
      holdPolicy ? 'HOLD (alpha/v2)' : 'Zero-Bleed'
    );

    var gaugeH = 116;
    var plotH = rightBox.h - gaugeH - 10;

    D.drawLegend(ctx, rightBox.x + 44, rightBox.y, [
      { label: '3D b_pcb + HOLD', color: P.emerald },
      { label: holdPolicy ? '1D bias err' : 'Zero-Bleed err', color: P.amber, dash: [4, 3] },
      { label: 'Raw IMU drift', color: P.coral, dash: [2, 3] }
    ], { itemGap: 10, fontSize: 10 });

    var yAbsMax = Math.max(18, Math.ceil(Math.abs(wYawTrueDpm) * 10 + 4), Math.ceil(Math.abs(err1D[nPts - 1]) + 4));
    var axS = D.axes(ctx, { x: rightBox.x, y: rightBox.y + 18, w: rightBox.w, h: plotH - 18 }, {
      xMin: 0,
      xMax: 10,
      yMin: -yAbsMax,
      yMax: yAbsMax,
      xTicks: 5,
      yTicks: 4,
      yZeroLine: true,
      xLabel: 'Unobservable Posture Time (min)',
      yLabel: 'Yaw Err (deg)',
      padTop: 8,
      padBottom: 28,
      fmtX: function (v) { return v.toFixed(0) + 'm'; }
    });

    D.drawMarkerV(ctx, axS, 6.0, 'B2 6m rollover', P.violet, { yOffset: 16 });
    D.plotCurve(ctx, axS, xs, errRaw, { color: P.coral, width: 1.6, dash: [2, 3] });
    D.plotCurve(ctx, axS, xs, holdPolicy ? err1D : errBleed, { color: P.amber, width: 2.0, dash: [4, 3], fillAlpha: holdPolicy ? 0.08 : 0.14 });
    D.plotCurve(ctx, axS, xs, errShark, { color: P.emerald, width: 2.4 });
    D.drawPlayhead(ctx, axS, playMin, playMin.toFixed(1) + 'm', P.cyan);

    // Bottom two side-by-side engineering gauges
    var gY = rightBox.y + plotH + 10;
    var gGap = 10;
    var gW = Math.floor((rightBox.w - gGap) * 0.5);

    // Left Gauge: 2048-pt STFT Slow-Turn Veto (<= 0.40)
    ctx.save();
    D.roundRect(ctx, rightBox.x, gY, gW, gaugeH, 7);
    ctx.fillStyle = 'rgba(8, 13, 25, 0.74)';
    ctx.fill();
    ctx.strokeStyle = stftVetoed ? P.coral : P.grid;
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.restore();

    drawText(ctx, 'STFT Slow-Turn Veto', rightBox.x + 10, gY + 15, { font: '700 10.5px ' + FONT_SANS, color: P.text });
    D.drawBadge(ctx, rightBox.x + gW - 8, gY + 6, stftVetoed ? 'VETO > 0.40' : 'PASS <= 0.40', stftVetoed ? P.coral : P.emerald, 'right');

    var sbX = rightBox.x + 10;
    var sbW = gW - 20;
    drawMeterBar(ctx, sbX, gY + 34, sbW, 14, stftRatio / 0.80, stftVetoed ? P.coral : P.emerald);
    var v40X = sbX + sbW * (0.40 / 0.80);
    ctx.save();
    ctx.strokeStyle = P.amber;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(v40X, gY + 31);
    ctx.lineTo(v40X, gY + 51);
    ctx.stroke();
    ctx.restore();
    drawText(ctx, 'ratio=' + stftRatio.toFixed(2) + ' (cut 0.40)', sbX, gY + 62, { font: '600 10px ' + FONT_MONO, color: stftVetoed ? P.coral : P.text });
    drawText(ctx, '2048-pt packed FFT blocks slow', sbX, gY + 80, { font: '500 9.5px ' + FONT_SANS, color: P.muted });
    drawText(ctx, 'chair turns while admitting DC bias.', sbX, gY + 95, { font: '500 9.5px ' + FONT_SANS, color: P.muted });

    // Right Gauge: B2 6.0 min phi_pcb Rollover
    var b2X = rightBox.x + gW + gGap;
    ctx.save();
    D.roundRect(ctx, b2X, gY, gW, gaugeH, 7);
    ctx.fillStyle = 'rgba(8, 13, 25, 0.74)';
    ctx.fill();
    ctx.strokeStyle = justRolled ? P.violet : P.grid;
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.restore();

    drawText(ctx, 'B2 6m phi_pcb Rollover', b2X + 10, gY + 15, { font: '700 10.5px ' + FONT_SANS, color: P.text });
    D.drawBadge(ctx, b2X + gW - 8, gY + 6, justRolled ? 'ROLLED' : (phiMin.toFixed(1) + ' / 6.0m'), justRolled ? P.violet : P.cyan, 'right');

    drawMeterBar(ctx, b2X + 10, gY + 34, gW - 20, 14, phiMin / 6.0, justRolled ? P.violet : P.cyan);
    drawText(ctx, 'schurMarginalizeC0Only (b_walk kept)', b2X + 10, gY + 62, { font: '600 9.5px ' + FONT_MONO, color: justRolled ? P.violet : P.emerald });
    drawText(ctx, 'Caps O(t^2) A_obs growth; yaw reset', b2X + 10, gY + 80, { font: '500 9.5px ' + FONT_SANS, color: P.muted });
    drawText(ctx, 'clamps tr(A_obs[:3,:3]) <= 15.0.', b2X + 10, gY + 95, { font: '500 9.5px ' + FONT_SANS, color: P.muted });
  }

  E.registerDemo({
    id: 6,
    slug: 'mod-6',
    shortTitle: 'Seated / Lying Drift & HOLD',
    title: '6. Seated / Lying Drift (SeatedLyingDriftEstimator + HOLD)',
    subtitle: 'Full 5 s breath-cycle blocks + 3D chip-frame b_pcb RLS track stationary gyro drift across Stand, Sit, Supine, and Side-Lie without zero-bleed.',
    badge: 'Drift',
    hasRealCapture: true,
    hasSandbox: true,
    defaultMode: 'real',
    autoPlay: true,
    durationSec: { real: 60.0, sandbox: 16.0 },
    controls: [
      {
        id: 'show_collider',
        type: 'toggle',
        label: 'Highlight Frame-Gate Collider',
        onLabel: 'COLLIDER ON',
        offLabel: 'COLLIDER OFF',
        default: true,
        modes: ['real']
      },
      {
        id: 'posture',
        type: 'select',
        label: 'Posture',
        options: [
          { value: 'stand', label: 'Stand' },
          { value: 'sit', label: 'Sit' },
          { value: 'supine', label: 'Supine' },
          { value: 'sidelie', label: 'Side-Lie' }
        ],
        default: 'sit',
        modes: ['sandbox']
      },
      {
        id: 'pcb_bias',
        type: 'slider',
        label: 'PCB Bias Magnitude',
        min: 0,
        max: 4,
        step: 0.2,
        default: 2.4,
        unit: 'deg/min',
        modes: ['sandbox']
      },
      {
        id: 'unobs_policy',
        type: 'toggle',
        label: 'Unobservable Policy',
        onLabel: 'HOLD (alpha/v2)',
        offLabel: 'ZERO-BLEED (Naive)',
        default: true,
        modes: ['sandbox']
      }
    ],
    explainer: {
      physics: [
        'While sitting or lying still, horizontal joint acceleration drops to 0.02-0.07 m/s^2 (0% kinematic closure), so Svf4FastObserver enters HOLD. Naive frame-level stillness gates (|omega_xz| < 1.5 deg/s) hit the breathing collider: asymmetric 0.2-0.4 Hz chest respiration (corr(wy, wz) = +0.467) gets clipped asymmetrically, fabricating -3.20..-6.52 deg/min of fake yaw drift.',
        'SeatedLyingDriftEstimator integrates complete 5.0 s breath cycles (125 bins at 25 Hz, staggered by (slot*14) % 125) and pairs high-respiration blocks across 10 s (LEAK_5S = 0.3072 -> LEAK_10S = 0.1816). A 2048-pt packed real-pair STFT slow-turn veto (ratio <= 0.40) blocks intentional slow chair turns while exempting steady sensor bias.',
        'Because gyro bias b_pcb = [bx, by, bz]^T is fixed in sensor PCB coordinates, its world yaw rate is w_yaw = g_pcb . b_pcb. The 5-state 3D_PCB_RLS_2comp ([bx, by, bz, b_walk, c_0]) uses Loewner-dominant varPost (keeping unmeasured orthogonal axes quiet) and B2 6.0 min phi_pcb rollover (schurMarginalizeC0Only, preserving b_walk) to prevent O(t^2) leverage blowup.'
      ],
      whatToWatch: [
        'In Real Capture (031027), compare raw 0.28 Hz chest breathing (1.353 deg/s std) against 5 s blk5 (0.185 deg/s, 7.3x cut) on the left, and alpha/v2 (2.71 deg MAE) vs Stock (18.82 deg MAE) over 10 seated minutes on the right.',
        'In Interactive Sandbox, switch Posture from Stand -> Sit -> Supine -> Side-Lie: watch b_pcb rotate with the sensor PCB so w_yaw = g_pcb . b_pcb flips sign while a naive 1D upright bias fails.',
        'Toggle Unobservable Policy from HOLD to Zero-Bleed to see why decaying pre-sit yaw toward zero destroys seated accuracy.'
      ],
      codeRefs: [
        'SeatedLyingDriftEstimator.kt:53-95,787-879',
        'SeatedLyingDriftEstimator.kt:1204-1277 (B2 6m)',
        'IkMath.computeGpcbFromQuat & inverseLeading3FromCholesky',
        'DspFilters.radix2FftInPlace (2048-pt STFT)'
      ],
      links: [
        { label: 'Design Ch. 03: Seated Drift & Online Mounting', href: '../design/03_seated_drift_and_online_mounting.md' },
        { label: 'Human Physics Guide', href: '../HUMAN_PHYSICS_GUIDE.md' }
      ]
    },
    init: function (api) {
      return {
        cache: buildMod6Cache(api.signals.seated_breathing),
        curPitch: 18,
        curRoll: 0,
        lastReal: null,
        lastSandbox: null
      };
    },
    onReset: function (state) {
      state.curPitch = 18;
      state.curRoll = 0;
    },
    render: function (ctx, w, h, t, dt, state, api) {
      D.clear(ctx, w, h);
      if (api.getMode() === 'real') {
        renderMod6Real(ctx, w, h, t, state, api);
      } else {
        renderMod6Sandbox(ctx, w, h, t, dt, state, api);
      }
    },
    getDynamicCard: function (state, api) {
      if (api.getMode() === 'real') {
        var r = state.lastReal;
        return {
          title: '5 s Breath-Cycle Integration + 10-Min Seated HOLD',
          subtitle: 'Real Capture 031027 | [1525..1585 s] & [1080..1680 s]',
          badge: '7.3x CUT',
          accent: P.emerald,
          summary: 'Integrating complete 5 s breathing cycles cuts 0.28 Hz chest gyro ripple 7.3x (1.353 -> 0.185 deg/s), while paired 10 s combining lowers respiration leakage from 0.3072 to 0.1816 and alpha/v2 holds 10-min MAE to 2.71 deg vs Stock 18.82 deg.',
          kv: [
            { k: 'Raw / blk5 wy', v: (r ? fmtSigned(r.rawWy, 2) + ' / ' + fmtSigned(r.blkWy, 2) : '0 / 0') + ' deg/s' },
            { k: 'alpha/v2 Err', v: (r ? fmtSigned(r.sharkErr, 2) : '0.00') + ' deg' },
            { k: 'Stock Err', v: (r ? fmtSigned(r.stockErr, 2) : '0.00') + ' deg' },
            { k: 'Seated Applied', v: (r ? fmtSigned(r.seatedApp, 2) : '0.00') + ' deg' }
          ]
        };
      }
      var s = state.lastSandbox;
      return {
        title: s && s.holdPolicy ? '3D b_pcb + HOLD Tracks Across Posture Flips' : 'Naive Zero-Bleed Destroys Pre-Sit Heading',
        subtitle: 'Posture: ' + (s ? s.postureLabel : 'Sit') + ' | w_yaw = g_pcb . b_pcb',
        badge: s && s.stftVetoed ? 'STFT VETO' : (s && s.holdPolicy ? 'HOLD ON' : 'BLEEDING'),
        accent: s && s.holdPolicy ? P.emerald : P.amber,
        summary: s && s.holdPolicy
          ? 'Rotating into ' + s.postureLabel + ' changes g_pcb so true world yaw drift becomes ' + fmtSigned(s.wYawTrueDpm, 2) + ' deg/min (vs naive 1D ' + fmtSigned(s.wYaw1DStandDpm, 2) + ' deg/min). 3D b_pcb predicts the exact projection while HOLD preserves pre-sit yaw.'
          : 'Decaying unobservable applied yaw back toward zero leaks pre-sit heading corrections straight into error during quiet sitting or lying.',
        kv: [
          { k: '3D w_yaw', v: fmtSigned(s ? s.wYawTrueDpm : 0, 2) + ' deg/min' },
          { k: '1D Upright Pred', v: fmtSigned(s ? s.wYaw1DStandDpm : 0, 2) + ' deg/min' },
          { k: 'STFT Ratio', v: (s ? s.stftRatio.toFixed(2) : '0.13') + ' (<= 0.40)' },
          { k: 'B2 phi_pcb', v: (s ? s.phiMin.toFixed(1) : '0.0') + ' / 6.0 min' }
        ]
      };
    },
    getMetrics: function (state, api) {
      if (api.getMode() === 'real') {
        return [
          { label: '0.28 Hz Breath Cut', value: '7.3x', note: '1.353 -> 0.185 deg/s std', color: P.emerald },
          { label: '10s Pair Leakage', value: '0.307 -> 0.182', note: 'LEAK_5S -> LEAK_10S combiner', color: P.cyan },
          { label: '10-Min Seated MAE', value: '2.71 deg', note: 'vs 18.82 deg Stock (031027)', color: P.emerald },
          { label: 'Sit-Stand Continuity', value: '<= 0.0501 deg', note: '26/26 Track 1 scenarios PASS', color: P.amber }
        ];
      }
      return [
        { label: 'RLS State (5D)', value: '3D_PCB_2comp', note: '[bx, by, bz, b_walk, c_0]', color: P.cyan },
        { label: 'STFT Slow-Turn Veto', value: '<= 0.40', note: '2048-pt packed FFT (0 B)', color: P.emerald },
        { label: 'B2 phi_pcb Rollover', value: '6.0 min', note: 'tr(A_obs[:3,:3]) <= 15 on rst', color: P.violet },
        { label: 'Arm Cutoff', value: '20.0 s', note: '>10 deg/s accel-independent', color: P.amber }
      ];
    }
  });
})();

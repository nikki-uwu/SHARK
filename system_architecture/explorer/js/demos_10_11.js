/* SHARK alpha/v2 Interactive Physics Explorer - Modules 10 & 11
 * Module 10: Unified Auto-Proportions (v2 State & Phase 2 Roadmap)
 * Module 11: Unified Auto-Mounting & Blind Auto-ID / Swaps
 *
 * Pure classic IIFE script, 100% pure ASCII, zero external dependencies.
 * Verified against SlimeVR-Server alpha/v2 @ ebd6b198b and ref_v4_3 real captures.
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

  function fitText(ctx, text, maxW) {
    var s = String(text || '');
    if (maxW <= 12) return '';
    if (ctx.measureText(s).width <= maxW) return s;
    var ell = '...';
    var ellW = ctx.measureText(ell).width;
    var lo = 0;
    var hi = s.length;
    while (lo < hi) {
      var mid = (lo + hi + 1) >> 1;
      if (ctx.measureText(s.slice(0, mid)).width + ellW <= maxW) {
        lo = mid;
      } else {
        hi = mid - 1;
      }
    }
    return lo > 0 ? s.slice(0, lo) + ell : '';
  }

  function drawSubCard(ctx, x, y, w, h, title, accent, rightTag) {
    ctx.save();
    D.roundRect(ctx, x, y, w, h, 7);
    ctx.fillStyle = 'rgba(8, 13, 25, 0.72)';
    ctx.fill();
    ctx.strokeStyle = accent ? D.alphaColor(accent, 0.42) : P.panelBorder;
    ctx.lineWidth = 1;
    ctx.stroke();

    if (accent) {
      ctx.fillStyle = accent;
      ctx.fillRect(x + 1, y + 6, 3, Math.max(8, h - 12));
    }

    var padL = accent ? 11 : 8;
    var headerH = 0;
    if (title || rightTag) {
      headerH = 21;
      ctx.textBaseline = 'middle';
      var titleW = 0;
      if (title) {
        ctx.font = '600 10.5px ' + FONT_SANS;
        ctx.fillStyle = P.text;
        ctx.textAlign = 'left';
        var maxTW = rightTag ? Math.max(60, w - padL - 95) : (w - padL - 8);
        var tClean = fitText(ctx, title, maxTW);
        ctx.fillText(tClean, x + padL, y + 12);
        titleW = ctx.measureText(tClean).width;
      }
      if (rightTag) {
        ctx.font = '600 10px ' + FONT_MONO;
        ctx.fillStyle = accent || P.muted;
        ctx.textAlign = 'right';
        var maxRW = Math.max(24, w - padL - titleW - 14);
        ctx.fillText(fitText(ctx, rightTag, maxRW), x + w - 8, y + 12);
      }
      ctx.beginPath();
      ctx.moveTo(x + padL, y + headerH);
      ctx.lineTo(x + w - 8, y + headerH);
      ctx.strokeStyle = P.grid;
      ctx.lineWidth = 1;
      ctx.stroke();
    }
    ctx.restore();
    return {
      x: x + padL,
      y: y + headerH + 4,
      w: Math.max(10, w - padL - 8),
      h: Math.max(10, h - headerH - 8)
    };
  }

  function drawMeterBar(ctx, x, y, w, h, frac, fillCol, bgCol) {
    var f = M.clamp(frac, 0, 1);
    ctx.save();
    D.roundRect(ctx, x, y, w, h, Math.min(4, h * 0.5));
    ctx.fillStyle = bgCol || 'rgba(30, 44, 69, 0.85)';
    ctx.fill();
    if (f > 0.002) {
      D.roundRect(ctx, x, y, Math.max(h * 0.5, w * f), h, Math.min(4, h * 0.5));
      ctx.fillStyle = fillCol || P.cyan;
      ctx.fill();
    }
    ctx.restore();
  }

  function drawCurvedArrow(ctx, x0, y0, x1, y1, bendPx, color, width, tAnim) {
    var mx = (x0 + x1) * 0.5;
    var my = (y0 + y1) * 0.5;
    var dx = x1 - x0;
    var dy = y1 - y0;
    var len = Math.hypot(dx, dy);
    if (len < 1e-3) return;
    var nx = -dy / len;
    var ny = dx / len;
    var cx = mx + nx * bendPx;
    var cy = my + ny * bendPx;

    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width || 2.2;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.quadraticCurveTo(cx, cy, x1, y1);
    ctx.stroke();

    // Arrowhead tangent at u = 1 is (x1 - cx, y1 - cy)
    var tx = x1 - cx;
    var ty = y1 - cy;
    var tLen = Math.hypot(tx, ty);
    if (tLen > 1e-3) {
      var ux = tx / tLen;
      var uy = ty / tLen;
      var hl = 8;
      var hw = 3.8;
      var bx = x1 - ux * hl;
      var by = y1 - uy * hl;
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(bx - uy * hw, by + ux * hw);
      ctx.lineTo(bx + uy * hw, by - ux * hw);
      ctx.closePath();
      ctx.fill();
    }

    if (isFinite(tAnim)) {
      var u = ((tAnim % 1) + 1) % 1;
      var om = 1 - u;
      var px = om * om * x0 + 2 * om * u * cx + u * u * x1;
      var py = om * om * y0 + 2 * om * u * cy + u * u * y1;
      ctx.fillStyle = P.white;
      ctx.beginPath();
      ctx.arc(px, py, 3.0, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  /* =========================================================================
   * MODULE 10: Unified Auto-Proportions (v2 State & Phase 2 Roadmap)
   * ========================================================================= */

  var M10_REAL_DUR = 15.0;
  var M10_FLOOR_SIGMA_CM = 2.764; // Verified M1a yFloorRawSigmaM on 074153 (design/06)
  var M10_TUKEY_ZC = 2.5;
  var M10_TRUE_EYE_M = 1.496;     // user2_001549 canonical solved eye height
  var M10_TRUE_LL_CM = 40.71;     // user2_001549 solved lowerLeg (tape 40.78 cm)

  function computeFloorTieIn(floorShiftCm) {
    var absCm = Math.abs(floorShiftCm);
    var zRaw = absCm / M10_FLOOR_SIGMA_CM;
    var alphaFl = 0.0;
    if (zRaw < M10_TUKEY_ZC) {
      var r = zRaw / M10_TUKEY_ZC;
      var t = 1.0 - r * r;
      alphaFl = t * t;
    }
    var mismatch = (absCm >= 5.0) && (zRaw >= M10_TUKEY_ZC);
    // Relative planted-bout SHARK stays invariant (0.651 cm synthetic closure ceiling);
    // small residual modulation only when alphaFl > 0 and shift is genuinely small.
    var sharkLowerLegCm = M10_TRUE_LL_CM + alphaFl * floorShiftCm * 0.08;
    // Naive floor-pinned solver stretches/compresses shins directly by floor error.
    var naiveLowerLegCm = M.clamp(M10_TRUE_LL_CM + floorShiftCm * 0.88, 22.0, 62.0);
    return {
      zRaw: zRaw,
      alphaFl: alphaFl,
      mismatch: mismatch,
      sharkLowerLegCm: sharkLowerLegCm,
      naiveLowerLegCm: naiveLowerLegCm,
      naiveErrCm: naiveLowerLegCm - M10_TRUE_LL_CM
    };
  }

  function computeD2aWeight(chTiltDeg, enabled) {
    if (!enabled) {
      return { wSq: 1.0, sqrtW: 1.0, upperArmCv: 2.089 };
    }
    var u = M.clamp((chTiltDeg - 30.0) / 30.0, 0.0, 1.0);
    var ss = u * u * (3.0 - 2.0 * u);
    var wSq = 1.0 - 0.80 * ss;
    return {
      wSq: wSq,
      sqrtW: Math.sqrt(wSq),
      upperArmCv: 1.063
    };
  }

  function renderMod10Real(ctx, w, h, t, state, api) {
    var calib = (api.signals && api.signals.calib_pose_cloud) || {};
    var fps = calib.fps_pose_cloud || null;
    var fc = calib.floor_closure_user2 || null;
    var highlightFps = api.getControl('highlightFps') !== false;

    var pad = 10;
    var gap = 12;
    var leftW = Math.floor((w - pad * 2 - gap) * 0.49);
    var rightW = w - pad * 2 - gap - leftW;
    var panelH = h - pad * 2;

    /* ---- Left Panel: Uniform Pose-Cloud FPS ("White Balls on Water") ---- */
    var leftBox = D.panel(
      ctx, pad, pad, leftW, panelH,
      'Uniform Pose-Cloud FPS (074153)',
      '200 raw -> 60 FPS balls'
    );

    if (fps && fps.raw_chest_tilt_deg && fps.fps_chest_tilt_deg) {
      var rawX = fps.raw_chest_tilt_deg;
      var rawY = fps.raw_knee_bend_deg;
      var fpsX = fps.fps_chest_tilt_deg;
      var fpsY = fps.fps_knee_bend_deg;
      var nRaw = Math.min(rawX.length, rawY.length);
      var nFps = Math.min(fpsX.length, fpsY.length);

      var uProg = M.clamp(t / 11.0, 0, 1);
      var nShown = Math.max(1, Math.round(uProg * nFps));
      state.fpsShown = nShown;
      state.fpsTotal = nFps;

      D.drawLegend(ctx, leftBox.x + 2, leftBox.y, [
        { label: 'Raw time-uniform (' + nRaw + ')', color: P.coral, width: 2.2 },
        { label: 'FPS white balls (' + nShown + '/' + nFps + ')', color: P.cyan, width: 2.8 }
      ], { maxW: leftBox.w - 4, fontSize: 10, rowH: 16 });

      var scatterBox = {
        x: leftBox.x,
        y: leftBox.y + 18,
        w: leftBox.w,
        h: leftBox.h - 66
      };

      var axL = D.axes(ctx, scatterBox, {
        xMin: 0,
        xMax: 95,
        yMin: 0,
        yMax: 100,
        xTicks: 5,
        yTicks: 5,
        xLabel: 'Chest Tilt (deg)',
        yLabel: 'Knee Bend (deg)',
        padLeft: 44,
        padRight: 10,
        padTop: 8,
        padBottom: 30
      });

      // Shaded idle standing cluster (< 15 deg chest, < 20 deg knee)
      var ix0 = axL.tx(0);
      var ix1 = axL.tx(15);
      var iy0 = axL.ty(20);
      var iy1 = axL.ty(0);
      ctx.save();
      ctx.beginPath();
      ctx.rect(axL.plot.x, axL.plot.y, axL.plot.w, axL.plot.h);
      ctx.clip();

      ctx.fillStyle = D.alphaColor(P.amber, 0.14);
      ctx.fillRect(ix0, iy0, ix1 - ix0, iy1 - iy0);
      ctx.strokeStyle = D.alphaColor(P.amber, 0.65);
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 2]);
      ctx.strokeRect(ix0, iy0, ix1 - ix0, iy1 - iy0);
      ctx.setLineDash([]);

      // Idle cluster annotation positioned cleanly above the box
      ctx.font = '600 9.5px ' + FONT_MONO;
      ctx.fillStyle = P.amber;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'bottom';
      ctx.fillText('Idle (<15 / <20 deg)', ix0 + 4, iy0 - 3);

      // Raw time-uniform scatter points
      var rawAlpha = highlightFps ? 0.42 : 0.85;
      var rawRad = highlightFps ? 2.4 : 3.2;
      ctx.fillStyle = D.alphaColor(P.coral, rawAlpha);
      for (var i = 0; i < nRaw; i++) {
        ctx.beginPath();
        ctx.arc(axL.tx(rawX[i]), axL.ty(rawY[i]), rawRad, 0, Math.PI * 2);
        ctx.fill();
      }

      // FPS "white balls on water"
      var fpsAlpha = highlightFps ? 1.0 : 0.22;
      for (var j = 0; j < nShown; j++) {
        var bx = axL.tx(fpsX[j]);
        var by = axL.ty(fpsY[j]);
        // Voronoi halo
        ctx.fillStyle = D.alphaColor(P.cyan, 0.16 * fpsAlpha);
        ctx.beginPath();
        ctx.arc(bx, by, 8.2, 0, Math.PI * 2);
        ctx.fill();
        // Crisp cyan ring + white ball core
        ctx.fillStyle = D.alphaColor(P.white, 0.95 * fpsAlpha);
        ctx.strokeStyle = D.alphaColor(P.cyan, 0.95 * fpsAlpha);
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(bx, by, 3.6, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        // Highlight most recently placed ball during sweep
        if (highlightFps && j === nShown - 1 && uProg < 0.99) {
          var pulse = 6.5 + 4.5 * (0.5 + 0.5 * Math.sin(t * 10.0));
          ctx.strokeStyle = D.alphaColor(P.emerald, 0.85);
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.arc(bx, by, pulse, 0, Math.PI * 2);
          ctx.stroke();
        }
      }

      // Clean top-left empty-quadrant badge (verified 0 points in x<35, y>65)
      D.drawBadge(
        ctx,
        axL.plot.x + 6,
        axL.plot.y + 6,
        highlightFps ? 'FPS: uniform bow/squat cover' : 'Raw: 81.0% jammed in idle',
        highlightFps ? P.cyan : P.coral,
        'left'
      );
      ctx.restore();

      // Bottom summary strip outside plot
      var footY = leftBox.y + leftBox.h - 44;
      var cardGap = 8;
      var halfW = Math.floor((leftBox.w - cardGap) * 0.5);
      var c1 = drawSubCard(ctx, leftBox.x, footY, halfW, 44, null, P.coral, null);
      var c2 = drawSubCard(ctx, leftBox.x + halfW + cardGap, footY, leftBox.w - halfW - cardGap, 44, null, P.cyan, null);

      ctx.save();
      ctx.textBaseline = 'top';
      ctx.textAlign = 'left';
      ctx.font = '600 9.5px ' + FONT_MONO;
      ctx.fillStyle = P.muted;
      ctx.fillText('TIME-UNIFORM RAW', c1.x, c1.y + 1);
      ctx.font = '700 12px ' + FONT_MONO;
      ctx.fillStyle = P.coral;
      ctx.fillText(fitText(ctx, '81.0% idle cluster', c1.w), c1.x, c1.y + 15);

      ctx.font = '600 9.5px ' + FONT_MONO;
      ctx.fillStyle = P.muted;
      ctx.fillText('FPS WHITE BALLS', c2.x, c2.y + 1);
      ctx.font = '700 12px ' + FONT_MONO;
      ctx.fillStyle = P.cyan;
      ctx.fillText(fitText(ctx, '21.7% idle (87/92 deg)', c2.w), c2.x, c2.y + 15);
      ctx.restore();
    }

    /* ---- Right Panel: Real Floor Closure (user2_001549 [0..300 s]) ---- */
    var rightBox = D.panel(
      ctx, pad + leftW + gap, pad, rightW, panelH,
      'Floor Closure (user2_001549)',
      '+15.5 cm Steam Frame offset'
    );

    if (fc && fc.t_s && fc.hmd_y_m) {
      var ts = fc.t_s;
      var tEnd = ts[ts.length - 1] || 300.0;
      var tCur = M.clamp((t / M10_REAL_DUR) * tEnd, 0, tEnd);
      state.user2TimeS = tCur;
      state.user2HmdY = M.sampleSeries(ts, fc.hmd_y_m, tCur);
      state.user2FootY = M.sampleSeries(ts, fc.foot_min_y_m, tCur);
      state.user2KneeY = M.sampleSeries(ts, fc.knee_min_y_m, tCur);
      state.user2HandY = M.sampleSeries(ts, fc.hand_min_y_m, tCur);

      D.drawLegend(ctx, rightBox.x + 2, rightBox.y, [
        { label: 'HMD Y', color: P.cyan, width: 2.2 },
        { label: 'Hand min', color: P.violet, width: 1.8 },
        { label: 'Knee min', color: P.amber, width: 1.8 },
        { label: 'Foot min', color: P.emerald, width: 2.2 }
      ], { maxW: rightBox.w - 4, fontSize: 10, rowH: 16, itemGap: 10 });

      var plotBoxR = {
        x: rightBox.x,
        y: rightBox.y + 18,
        w: rightBox.w,
        h: rightBox.h - 66
      };

      var axR = D.axes(ctx, plotBoxR, {
        xMin: 0,
        xMax: 300,
        yMin: 0.0,
        yMax: 1.85,
        xTicks: 5,
        yTicks: 5,
        xLabel: 'Capture Time (s)',
        yLabel: 'Height Y (m)',
        padLeft: 44,
        padRight: 10,
        padTop: 8,
        padBottom: 30,
        fmtX: function (v) { return v.toFixed(0) + 's'; },
        fmtY: function (v) { return v.toFixed(2); }
      });

      // Shaded +15.5 cm playspace floor gap (Y = 0 .. 0.147 m)
      ctx.save();
      ctx.beginPath();
      ctx.rect(axR.plot.x, axR.plot.y, axR.plot.w, axR.plot.h);
      ctx.clip();

      var yGapTop = axR.ty(0.147);
      var yGapBot = axR.ty(0.0);
      ctx.fillStyle = D.alphaColor(P.coral, 0.17);
      ctx.fillRect(axR.plot.x, yGapTop, axR.plot.w, yGapBot - yGapTop);

      // Reference horizontal lines
      var refLines = [
        { y: 1.651, col: P.cyan, txt: 'HMD p90: 1.651 m', dy: -10 },
        { y: 1.496, col: P.emerald, txt: 'Solved eye: 1.496 m', dy: 9 },
        { y: 0.147, col: P.coral, txt: 'Planted ankle p15: +0.147 m', dy: -9 }
      ];
      for (var r = 0; r < refLines.length; r++) {
        var rl = refLines[r];
        var ry = axR.ty(rl.y);
        ctx.beginPath();
        ctx.moveTo(axR.plot.x, ry);
        ctx.lineTo(axR.plot.x + axR.plot.w, ry);
        ctx.strokeStyle = D.alphaColor(rl.col, 0.7);
        ctx.lineWidth = 1.1;
        ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.font = '600 9.5px ' + FONT_MONO;
        var tw = ctx.measureText(rl.txt).width;
        var lx = axR.plot.x + axR.plot.w - tw - 8;
        var ly = M.clamp(ry + rl.dy, axR.plot.y + 8, axR.plot.y + axR.plot.h - 8);
        ctx.fillStyle = 'rgba(13, 20, 36, 0.80)';
        ctx.fillRect(lx - 3, ly - 6, tw + 6, 12);
        ctx.fillStyle = rl.col;
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText(rl.txt, lx, ly);
      }
      ctx.restore();

      // Faint full-capture previews
      D.plotCurve(ctx, axR, ts, fc.hmd_y_m, { color: D.alphaColor(P.cyan, 0.25), width: 1.2 });
      D.plotCurve(ctx, axR, ts, fc.hand_min_y_m, { color: D.alphaColor(P.violet, 0.22), width: 1.1 });
      D.plotCurve(ctx, axR, ts, fc.knee_min_y_m, { color: D.alphaColor(P.amber, 0.22), width: 1.1 });
      D.plotCurve(ctx, axR, ts, fc.foot_min_y_m, { color: D.alphaColor(P.emerald, 0.25), width: 1.2 });

      // Active traces up to playhead
      D.plotCurve(ctx, axR, ts, fc.hand_min_y_m, { color: P.violet, width: 1.5, maxX: tCur });
      D.plotCurve(ctx, axR, ts, fc.knee_min_y_m, { color: P.amber, width: 1.5, maxX: tCur });
      D.plotCurve(ctx, axR, ts, fc.foot_min_y_m, { color: P.emerald, width: 2.1, maxX: tCur });
      D.plotCurve(ctx, axR, ts, fc.hmd_y_m, { color: P.cyan, width: 2.2, maxX: tCur });

      D.drawPlayhead(ctx, axR, tCur, tCur.toFixed(0) + ' s', P.cyan);

      // Bottom summary strip
      var footYR = rightBox.y + rightBox.h - 44;
      var rGap = 8;
      var rHalf = Math.floor((rightBox.w - rGap) * 0.52);
      var rc1 = drawSubCard(ctx, rightBox.x, footYR, rHalf, 44, null, P.coral, null);
      var rc2 = drawSubCard(ctx, rightBox.x + rHalf + rGap, footYR, rightBox.w - rHalf - rGap, 44, null, P.emerald, null);

      ctx.save();
      ctx.textBaseline = 'top';
      ctx.textAlign = 'left';
      ctx.font = '600 9.5px ' + FONT_MONO;
      ctx.fillStyle = P.muted;
      ctx.fillText('TUKEY FLOOR TIE-IN', rc1.x, rc1.y + 1);
      ctx.font = '700 11.5px ' + FONT_MONO;
      ctx.fillStyle = P.coral;
      ctx.fillText(fitText(ctx, 'alphaFl=0 | Mismatch=TRUE', rc1.w), rc1.x, rc1.y + 15);

      ctx.font = '600 9.5px ' + FONT_MONO;
      ctx.fillStyle = P.muted;
      ctx.fillText('SHIN LENGTH (NO STRETCH)', rc2.x, rc2.y + 1);
      ctx.font = '700 11.5px ' + FONT_MONO;
      ctx.fillStyle = P.emerald;
      ctx.fillText(fitText(ctx, '40.71 cm (tape 40.78)', rc2.w), rc2.x, rc2.y + 15);
      ctx.restore();
    }
  }

  function renderMod10Sandbox(ctx, w, h, t, state, api) {
    var floorShiftCm = Number(api.getControl('floorShiftCm'));
    if (!isFinite(floorShiftCm)) floorShiftCm = 15.5;
    var curvedD2a = api.getControl('curvedSpineD2a') !== false;
    var squatTiltDeg = Number(api.getControl('squatTiltDeg'));
    if (!isFinite(squatTiltDeg)) squatTiltDeg = 45;

    var fl = computeFloorTieIn(floorShiftCm);
    var d2a = computeD2aWeight(squatTiltDeg, curvedD2a);
    state.sbFloor = fl;
    state.sbD2a = d2a;

    var pad = 10;
    var gap = 12;
    var leftW = Math.floor((w - pad * 2 - gap) * 0.54);
    var rightW = w - pad * 2 - gap - leftW;
    var panelH = h - pad * 2;

    /* ---- Left Panel: Stature, Floor Shift & Tukey alphaFl ---- */
    var leftBox = D.panel(
      ctx, pad, pad, leftW, panelH,
      'Stature & Tukey Floor Closure',
      'Shift: ' + (floorShiftCm >= 0 ? '+' : '') + floorShiftCm.toFixed(1) + ' cm'
    );

    var footerH = 34;
    var topH = leftBox.h - footerH - 6;
    var schemW = Math.floor(leftBox.w * 0.50);
    var curveW = leftBox.w - schemW - 8;

    // Schematic sub-card (side-view stick figure)
    var sCard = drawSubCard(
      ctx, leftBox.x, leftBox.y, schemW, topH,
      'SHARK vs Naive',
      fl.mismatch ? P.coral : P.emerald,
      curvedD2a ? 'Sig28+D2a' : 'Straight'
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(sCard.x, sCard.y, sCard.w, sCard.h);
    ctx.clip();

    var pxPerCm = Math.min(1.55, (sCard.h - 68) / 185.0);
    var trueFloorY = sCard.y + sCard.h - 46;
    // Positive floorShiftCm means reported playspace Y=0 sits BELOW real floor (like user2 +15.5 cm)
    var vrFloorY = M.clamp(trueFloorY + floorShiftCm * pxPerCm, sCard.y + sCard.h - 80, sCard.y + sCard.h - 10);

    // Draw physical floor
    ctx.strokeStyle = P.emerald;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(sCard.x + 2, trueFloorY);
    ctx.lineTo(sCard.x + sCard.w - 2, trueFloorY);
    ctx.stroke();

    // Draw reported VR playspace floor
    if (Math.abs(floorShiftCm) >= 0.5) {
      ctx.fillStyle = D.alphaColor(P.coral, 0.13);
      var yTopBand = Math.min(trueFloorY, vrFloorY);
      ctx.fillRect(sCard.x + 2, yTopBand, sCard.w - 4, Math.abs(vrFloorY - trueFloorY));

      ctx.strokeStyle = P.coral;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(sCard.x + 2, vrFloorY);
      ctx.lineTo(sCard.x + sCard.w - 2, vrFloorY);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Labels for floor lines
    ctx.font = '600 9px ' + FONT_MONO;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillStyle = P.emerald;
    ctx.fillText('True floor', sCard.x + 4, trueFloorY - 2);
    if (Math.abs(floorShiftCm) >= 2.0) {
      ctx.fillStyle = P.coral;
      ctx.textBaseline = floorShiftCm > 0 ? 'top' : 'bottom';
      ctx.fillText(
        'VR Y=0 (' + (floorShiftCm > 0 ? '+' : '') + floorShiftCm.toFixed(1) + 'cm)',
        sCard.x + 4,
        floorShiftCm > 0 ? vrFloorY + 2 : vrFloorY - 2
      );
    }

    // Subtle animated breathing/squat pulse around squatTiltDeg
    var tiltLive = squatTiltDeg + 3.0 * Math.sin(t * 1.4);
    var bowRad = M.deg2rad(M.clamp(tiltLive, 0, 75));
    var kneeRad = M.deg2rad(M.clamp(tiltLive * 0.72, 0, 62));

    var baseFootX = sCard.x + sCard.w * 0.36;
    var llPx = fl.sharkLowerLegCm * pxPerCm;
    var ulPx = 39.5 * pxPerCm;
    var trPx = 56.0 * pxPerCm;
    var hdPx = 15.0 * pxPerCm;

    // SHARK side-view joints (anchored at true physical floor)
    var sAnkX = baseFootX;
    var sAnkY = trueFloorY;
    var sKneeX = sAnkX + Math.sin(kneeRad * 0.55) * llPx;
    var sKneeY = sAnkY - Math.cos(kneeRad * 0.55) * llPx;
    var sHipX = sKneeX - Math.sin(kneeRad * 0.65) * ulPx;
    var sHipY = sKneeY - Math.cos(kneeRad * 0.65) * ulPx;

    // Curved spine (CalibrationSig28) vs straight stick
    var curveBoost = curvedD2a ? M.smoothstep(24, 65, tiltLive) * 0.28 : 0.0;
    var sWaistX = sHipX + Math.sin(bowRad * (0.65 + curveBoost * 0.3)) * (trPx * 0.45);
    var sWaistY = sHipY - Math.cos(bowRad * (0.65 + curveBoost * 0.3)) * (trPx * 0.45);
    var sChestX = sWaistX + Math.sin(bowRad * (1.0 + curveBoost)) * (trPx * 0.55);
    var sChestY = sWaistY - Math.cos(bowRad * (1.0 + curveBoost)) * (trPx * 0.55);
    var sHeadX = sChestX + Math.sin(bowRad * 0.45) * hdPx;
    var sHeadY = sChestY - Math.cos(bowRad * 0.45) * hdPx;

    // Naive floor-pinned ghost (shifted right by +34 px, stretching shin to vrFloorY)
    var nOffX = Math.max(36, sCard.w * 0.28);
    var nAnkX = baseFootX + nOffX;
    var nAnkY = vrFloorY;
    var nKneeX = sKneeX + nOffX;
    var nKneeY = sKneeY;
    var nHipX = sHipX + nOffX;
    var nHipY = sHipY;
    var nChestX = nHipX + Math.sin(bowRad) * trPx;
    var nChestY = nHipY - Math.cos(bowRad) * trPx;

    // Draw Naive ghost first
    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = D.alphaColor(P.coral, 0.78);
    ctx.lineWidth = 3.2;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(nAnkX, nAnkY);
    ctx.lineTo(nKneeX, nKneeY);
    ctx.lineTo(nHipX, nHipY);
    ctx.lineTo(nChestX, nChestY);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = P.coral;
    ctx.beginPath();
    ctx.arc(nAnkX, nAnkY, 3.3, 0, Math.PI * 2);
    ctx.arc(nKneeX, nKneeY, 3.0, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    // Draw SHARK figure
    D.drawStickLimb(ctx, sAnkX, sAnkY, sKneeX, sKneeY, P.emerald, 4.5, P.white);
    D.drawStickLimb(ctx, sKneeX, sKneeY, sHipX, sHipY, P.emerald, 4.5, P.white);
    D.drawStickLimb(ctx, sHipX, sHipY, sWaistX, sWaistY, P.cyan, 4.5, P.white);
    D.drawStickLimb(ctx, sWaistX, sWaistY, sChestX, sChestY, P.cyan, 4.5, P.white);
    D.drawStickLimb(ctx, sChestX, sChestY, sHeadX, sHeadY, P.violet, 3.2, P.white);

    // Head circle
    ctx.strokeStyle = P.violet;
    ctx.fillStyle = D.alphaColor(P.violet, 0.25);
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(sHeadX, sHeadY - 4, 8, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Clean top labels inside schematic
    D.drawBadge(ctx, sCard.x + 2, sCard.y + 2, 'SHARK: ' + fl.sharkLowerLegCm.toFixed(1) + 'cm', P.emerald, 'left');
    D.drawBadge(ctx, sCard.x + sCard.w - 2, sCard.y + 2, 'Naive: ' + fl.naiveLowerLegCm.toFixed(1) + 'cm', P.coral, 'right');

    ctx.restore();

    // Right column inside Left Panel: Tukey alphaFl curve + D2a squat gate
    var rx = leftBox.x + schemW + 8;
    var tukeyH = Math.floor(topH * 0.56);
    var d2aH = topH - tukeyH - 8;

    var tCard = drawSubCard(
      ctx, rx, leftBox.y, curveW, tukeyH,
      'Tukey alphaFl(z)',
      fl.mismatch ? P.coral : P.cyan,
      'z=' + fl.zRaw.toFixed(2)
    );

    var axT = D.axes(ctx, { x: tCard.x - 4, y: tCard.y, w: tCard.w + 6, h: tCard.h }, {
      xMin: 0,
      xMax: 5.0,
      yMin: 0,
      yMax: 1.15,
      xTicks: 5,
      yTicks: 3,
      xLabel: 'z_floor_raw (|off|/sigma)',
      padLeft: 32,
      padRight: 8,
      padTop: 6,
      padBottom: 26,
      fmtY: function (v) { return v.toFixed(1); }
    });

    // Shaded mismatch region z >= 2.5
    D.drawSpanV(ctx, axT, 2.5, 5.0, 'Mismatch', P.coral, { alpha: 0.14, yOffset: 0 });
    D.drawMarkerV(ctx, axT, 2.5, 'z_c=2.5', P.amber, { yOffset: 16 });

    // Tukey curve points
    var tXs = [];
    var tYs = [];
    for (var k = 0; k <= 60; k++) {
      var zv = (k / 60) * 5.0;
      var av = zv < 2.5 ? Math.pow(1 - Math.pow(zv / 2.5, 2), 2) : 0;
      tXs.push(zv);
      tYs.push(av);
    }
    D.plotCurve(ctx, axT, tXs, tYs, { color: P.cyan, width: 2.2, fillAlpha: 0.16 });

    // Live operating dot
    var dotZ = M.clamp(fl.zRaw, 0, 5.0);
    var dotX = axT.tx(dotZ);
    var dotY = axT.ty(fl.alphaFl);
    ctx.save();
    ctx.fillStyle = fl.mismatch ? P.coral : P.emerald;
    ctx.strokeStyle = P.white;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(dotX, dotY, 4.6, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    // D2a Squat Gate Card
    var dCard = drawSubCard(
      ctx, rx, leftBox.y + tukeyH + 8, curveW, d2aH,
      'D2a Squat Gate',
      curvedD2a ? P.emerald : P.amber,
      'w_sq=' + d2a.wSq.toFixed(2)
    );

    ctx.save();
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.font = '600 9.5px ' + FONT_MONO;
    ctx.fillStyle = P.muted;
    ctx.fillText(fitText(ctx, 'chTilt=' + squatTiltDeg.toFixed(0) + ' deg (30..60->0.20)', dCard.w), dCard.x, dCard.y + 1);
    drawMeterBar(ctx, dCard.x, dCard.y + 16, dCard.w, 8, d2a.wSq, curvedD2a ? P.emerald : P.amber);

    ctx.font = '600 10px ' + FONT_MONO;
    ctx.fillStyle = fl.mismatch ? P.coral : P.emerald;
    ctx.fillText(
      fitText(ctx, 'Mismatch: ' + (fl.mismatch ? 'TRUE (alpha=0)' : 'false (a=' + fl.alphaFl.toFixed(2) + ')'), dCard.w),
      dCard.x, dCard.y + 30
    );
    ctx.fillStyle = P.text;
    ctx.fillText(
      fitText(ctx, 'upper_arm_cv: ' + d2a.upperArmCv.toFixed(3) + '%', dCard.w),
      dCard.x, dCard.y + 46
    );
    ctx.fillStyle = P.muted;
    ctx.fillText(
      fitText(ctx, 'Naive shin err: ' + (fl.naiveErrCm >= 0 ? '+' : '') + fl.naiveErrCm.toFixed(1) + ' cm', dCard.w),
      dCard.x, dCard.y + 62
    );
    ctx.restore();

    // Footer strip spanning left panel
    var fStrip = drawSubCard(ctx, leftBox.x, leftBox.y + topH + 6, leftBox.w, footerH, null, P.cyan, null);
    ctx.save();
    ctx.font = '600 10px ' + FONT_MONO;
    ctx.fillStyle = P.text;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(
      fitText(ctx, 'Planted bouts: 15/15 synth (+-15 cm) -> closure <= 0.651 cm', fStrip.w),
      fStrip.x, fStrip.y + fStrip.h * 0.5
    );
    ctx.restore();

    /* ---- Right Panel: Phase 2 Roadmap & k_sta / -Xmx128M Boundaries ---- */
    var rightBox = D.panel(
      ctx, pad + leftW + gap, pad, rightW, panelH,
      'Phase 2 Roadmap & Boundaries',
      'alpha/v2 @ ebd6b198b'
    );

    var cg = 8;
    var h1 = 92;
    var h2 = 122;
    var h3 = 104;
    var h4 = rightBox.h - h1 - h2 - h3 - cg * 3;
    var yCur = rightBox.y;

    // Card 1: Phase 2 Refactor Scope
    var b1 = drawSubCard(ctx, rightBox.x, yCur, rightBox.w, h1, '1. Phase 2 Clean-Room Target', P.violet, '14,941 LOC');
    ctx.save();
    ctx.font = '600 9.5px ' + FONT_MONO;
    ctx.fillStyle = P.text;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(fitText(ctx, 'UnifiedCalibration*.kt (6 files, 34.6% of ik/)', b1.w), b1.x, b1.y + 2);
    ctx.fillStyle = P.muted;
    ctx.fillText(fitText(ctx, 'Separate from Phase 1 (42 online + 6 calib = 48 ik/*.kt)', b1.w), b1.x, b1.y + 18);
    ctx.fillStyle = P.emerald;
    ctx.fillText(fitText(ctx, 'C2 max method: 4,043 B < 7,000 B | 0 Ref$ | 0 API 26', b1.w), b1.x, b1.y + 34);
    ctx.fillStyle = P.cyan;
    ctx.fillText(fitText(ctx, 'Phase 2: dedup svd2x2, mat3MulTransA, StandAnchor', b1.w), b1.x, b1.y + 50);
    ctx.restore();
    yCur += h1 + cg;

    // Card 2: Humeral k_sta & D2a Boundary Scale
    var b2 = drawSubCard(ctx, rightBox.x, yCur, rightBox.w, h2, '2. Humeral k_sta & D2a Boundary', P.amber, '-49.1% CV');
    ctx.save();
    var barX = b2.x + 4;
    var barW = b2.w - 8;
    var barY = b2.y + 22;
    var kMin = 0.70;
    var kMax = 1.06;
    function kx(kv) { return barX + M.clamp((kv - kMin) / (kMax - kMin), 0, 1) * barW; }

    // Track background
    D.roundRect(ctx, barX, barY, barW, 14, 4);
    ctx.fillStyle = 'rgba(30, 44, 69, 0.9)';
    ctx.fill();

    // Raw deltoid band 0.73..0.81
    ctx.fillStyle = D.alphaColor(P.coral, 0.75);
    ctx.fillRect(kx(0.73), barY + 1, kx(0.81) - kx(0.73), 12);
    // Batch Proportions [0.91..1.04]
    ctx.fillStyle = D.alphaColor(P.amber, 0.65);
    ctx.fillRect(kx(0.91), barY + 1, kx(1.04) - kx(0.91), 12);
    // Live / Auto-Mount k_sta = 1.00 marker
    ctx.fillStyle = P.emerald;
    ctx.fillRect(kx(1.00) - 2, barY - 3, 4, 20);

    // Top labels
    ctx.font = '600 9px ' + FONT_MONO;
    ctx.textBaseline = 'bottom';
    ctx.textAlign = 'center';
    ctx.fillStyle = P.coral;
    ctx.fillText('Raw 0.73..0.81', (kx(0.73) + kx(0.81)) * 0.5, barY - 4);
    ctx.fillStyle = P.amber;
    ctx.fillText('Prop 0.91..1.04', (kx(0.91) + kx(1.04)) * 0.5, barY - 4);

    // Bottom ticks
    ctx.textBaseline = 'top';
    ctx.fillStyle = P.muted;
    ctx.textAlign = 'left';
    ctx.fillText('0.70', barX, barY + 18);
    ctx.textAlign = 'center';
    ctx.fillStyle = P.amber;
    ctx.fillText('LB 0.91', kx(0.91), barY + 18);
    ctx.fillStyle = P.emerald;
    ctx.textAlign = 'right';
    ctx.fillText('Live/Mount 1.00', barX + barW, barY + 18);

    // Explanatory lines below scale
    ctx.textAlign = 'left';
    ctx.font = '600 10px ' + FONT_MONO;
    ctx.fillStyle = P.text;
    ctx.fillText(fitText(ctx, 'D2a upper_arm_cv: 2.089% -> 1.063% (-49.1%)', b2.w), b2.x, barY + 38);
    ctx.fillStyle = P.muted;
    ctx.fillText(fitText(ctx, 'NO-GO cross-day LUT (2.5-2.7x placement overshoot)', b2.w), b2.x, barY + 54);
    ctx.restore();
    yCur += h2 + cg;

    // Card 3: -Xmx128M Paged Capture & G1GC Cliff
    var b3 = drawSubCard(ctx, rightBox.x, yCur, rightBox.w, h3, '3. -Xmx128M Paged IkCaptureBuffer', P.cyan, '< 512 KiB');
    ctx.save();
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.font = '600 9.5px ' + FONT_MONO;
    ctx.fillStyle = P.muted;
    ctx.fillText(fitText(ctx, 'Page: 256 KiB vs 512 KiB G1GC humongous cliff', b3.w), b3.x, b3.y + 1);
    drawMeterBar(ctx, b3.x, b3.y + 15, b3.w, 8, 256 / 512, P.cyan);

    ctx.fillStyle = P.muted;
    ctx.fillText(fitText(ctx, 'Heap ballast delta: 0.07 - 1.06 MB / 6.0 MB cap', b3.w), b3.x, b3.y + 30);
    drawMeterBar(ctx, b3.x, b3.y + 44, b3.w, 8, 1.06 / 6.0, P.emerald);

    ctx.fillStyle = P.text;
    ctx.fillText(fitText(ctx, '<= 24k frames (200->100->50 Hz), 5:00 auto-stop', b3.w), b3.x, b3.y + 58);
    ctx.restore();
    yCur += h3 + cg;

    // Card 4: Locked Phase 2 Invariants
    var b4 = drawSubCard(ctx, rightBox.x, yCur, rightBox.w, h4, '4. Non-Negotiable Phase 2 Gates', P.emerald, 'PASS');
    var pills = [
      { txt: '21/21 real (cv 3.645%)', col: P.emerald },
      { txt: '15/15 synth (0.651 cm)', col: P.cyan },
      { txt: '5/5 mount_arms', col: P.amber },
      { txt: '0.000000 mm stretch', col: P.violet }
    ];
    var pGap = 6;
    var pW = Math.floor((b4.w - pGap) * 0.5);
    var pH = Math.max(16, Math.floor((b4.h - 4) * 0.5));
    ctx.save();
    for (var p = 0; p < pills.length; p++) {
      var colI = p % 2;
      var rowI = Math.floor(p / 2);
      var px = b4.x + colI * (pW + pGap);
      var py = b4.y + rowI * (pH + 4);
      D.roundRect(ctx, px, py, pW, pH, 4);
      ctx.fillStyle = D.alphaColor(pills[p].col, 0.14);
      ctx.fill();
      ctx.strokeStyle = D.alphaColor(pills[p].col, 0.55);
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.font = '600 9.5px ' + FONT_MONO;
      ctx.fillStyle = P.text;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(fitText(ctx, pills[p].txt, pW - 8), px + pW * 0.5, py + pH * 0.5 + 0.5);
    }
    ctx.restore();
  }

  E.registerDemo({
    id: 10,
    slug: 'mod-10',
    shortTitle: 'Unified Auto-Proportions',
    title: '10. Unified Auto-Proportions (v2 State & Phase 2 Roadmap)',
    subtitle: 'Uniform FPS pose-cloud ("white balls on water"), floor-invariant planted bouts with Tukey alphaFl, D2a squat gate, and Phase 2 UnifiedCalibration*.kt boundary.',
    badge: 'Calib',
    hasRealCapture: true,
    hasSandbox: true,
    defaultMode: 'real',
    autoPlay: true,
    durationSec: { real: M10_REAL_DUR, sandbox: 12.0 },
    controls: [
      {
        id: 'highlightFps',
        type: 'toggle',
        label: 'Highlight FPS Balls',
        default: true,
        onLabel: 'ON',
        offLabel: 'OFF',
        modes: ['real']
      },
      {
        id: 'floorShiftCm',
        type: 'slider',
        label: 'Playspace Floor Shift',
        min: -20,
        max: 20,
        step: 0.5,
        default: 15.5,
        unit: 'cm',
        modes: ['sandbox'],
        format: function (v) {
          var n = Number(v);
          return (n >= 0 ? '+' : '') + n.toFixed(1) + ' cm';
        }
      },
      {
        id: 'curvedSpineD2a',
        type: 'toggle',
        label: 'Curved-Spine R4 & D2a Squat Gate',
        default: true,
        onLabel: 'ON',
        offLabel: 'OFF',
        modes: ['sandbox']
      },
      {
        id: 'squatTiltDeg',
        type: 'slider',
        label: 'Calibration Bow / Squat Tilt',
        min: 0,
        max: 75,
        step: 1,
        default: 45,
        unit: 'deg',
        modes: ['sandbox']
      }
    ],
    explainer: {
      physics: [
        'Movement is continuous, not a checklist of rigid poses. UnifiedCalibrationRolesAndCoresets.fpsWhiteBalls samples the kinematic manifold uniformly ("white balls on water"), cutting idle-standing cluster density from 81.0% to 21.7% on 074153 so brief deep bows (87.1 deg) and squats (91.8 deg) carry honest weight.',
        'Stage 3 runs strictly floor-free via O(M) TridiagVarPro relative planted bouts, cancelling constant playspace floor errors identically. Stage 4 then applies a single exogenous Kalman floor tie-in gated by a Tukey Biweight (z_c = 2.5): when |rawFloorOffsetM| >= 5 cm and z >= 2.5 (as on user2_001549 +15.5 cm Steam Frame offset), FloorTieInState.alphaFl tapers to 0.0 and flags floorMismatchDetected without stretching shins underground.',
        'D2a attenuates R4 arm residuals by w_sq (1.0 -> 0.20 over chest tilt 30..60 deg) and locks Auto-Mount k_sta = 1.0 (matching live HumanSkeleton/BgRef) while Proportions retains [0.91, 1.04] above raw deltoid lag (0.73..0.81), cutting upper_arm_cv by -49.1% (2.089% -> 1.063%). UnifiedCalibration*.kt (14,941 LOC) stays cleanly separated for Phase 2 while IkCaptureBuffer pages at 256 KiB (< 512 KiB G1GC humongous cliff) to hold -Xmx128M ballast at 0.07-1.06 < 6.0 MB.'
      ],
      whatToWatch: [
        'Real Capture (Left): Watch the 60 cyan/white FPS balls spread evenly across bows and squats while 81.0% of the 200 raw coral samples pile into the bottom-left idle box. Toggle Highlight FPS Balls OFF to see how raw sampling drowns high-observability poses.',
        'Real Capture (Right): Track user2_001549 HMD Y (1.651 m p90) vs canonical solved eye height (1.496 m) and planted ankle Y (+0.147 m p15). SHARK detects the +15.5 cm floor gap (alphaFl = 0) and solves lowerLeg = 40.71 cm (tape 40.78 cm).',
        'Interactive Sandbox: Drag Playspace Floor Shift past +-7 cm (z >= 2.5) to watch Tukey alphaFl drop to 0 and keep SHARK shins rigid while the dashed coral naive floor-pinned solver stretches or compresses shins. Toggle Curved-Spine R4 & D2a Squat Gate and sweep Bow/Squat Tilt through 30..60 deg.'
      ],
      codeRefs: [
        'ik/UnifiedCalibrationRolesAndCoresets.kt:fpsWhiteBalls',
        'ik/UnifiedCalibrationMap.kt:runStage3FloorFree',
        'ik/UnifiedCalibrationMapPost.kt:FloorTieInState',
        'ik/CalibrationSig28.kt',
        'ik/IkCaptureBuffer.kt:CaptureFloats',
        'ik/PhysicsProportionsCalibrator.kt'
      ],
      links: [
        { label: 'Ch 06: Calibration & Phase 2 Roadmap', href: '../design/06_calibration_swaps_and_phase2_roadmap.md' },
        { label: 'Human Physics Guide', href: '../HUMAN_PHYSICS_GUIDE.md' },
        { label: 'System Architecture Index', href: '../README.md' }
      ]
    },
    init: function () {
      return {
        fpsShown: 1,
        fpsTotal: 60,
        user2TimeS: 0,
        user2HmdY: 1.63,
        user2FootY: 0.158,
        user2KneeY: 0.563,
        user2HandY: 0.804,
        sbFloor: computeFloorTieIn(15.5),
        sbD2a: computeD2aWeight(45, true)
      };
    },
    onReset: function (state) {
      state.fpsShown = 1;
      state.user2TimeS = 0;
      state.sbFloor = computeFloorTieIn(15.5);
      state.sbD2a = computeD2aWeight(45, true);
    },
    onModeChange: function () {},
    onControlChange: function () {},
    render: function (ctx, w, h, t, dt, state, api) {
      D.clear(ctx, w, h);
      if (api.getMode() === 'sandbox') {
        renderMod10Sandbox(ctx, w, h, t, state, api);
      } else {
        renderMod10Real(ctx, w, h, t, state, api);
      }
    },
    getDynamicCard: function (state, api) {
      if (api.getMode() === 'sandbox') {
        var shift = Number(api.getControl('floorShiftCm'));
        if (!isFinite(shift)) shift = 15.5;
        var curved = api.getControl('curvedSpineD2a') !== false;
        var tilt = Number(api.getControl('squatTiltDeg'));
        if (!isFinite(tilt)) tilt = 45;
        var fl = computeFloorTieIn(shift);
        var d2a = computeD2aWeight(tilt, curved);
        return {
          title: 'Phase 2 Roadmap & Floor / D2a State',
          subtitle: 'UnifiedCalibration*.kt (14,941 LOC kept separate from Phase 1 online alpha/v2)',
          badge: fl.mismatch ? 'FLOOR MISMATCH' : 'FLOOR NOMINAL',
          accent: fl.mismatch ? P.coral : P.emerald,
          summary: fl.mismatch
            ? 'FloorTieInState.alphaFl tapered to 0.00 (z = ' + fl.zRaw.toFixed(2) + ' >= 2.5), locking relative planted-bout leg lengths while naive floor pinning distorts shins by ' + (fl.naiveErrCm >= 0 ? '+' : '') + fl.naiveErrCm.toFixed(1) + ' cm.'
            : 'Small floor residual (z = ' + fl.zRaw.toFixed(2) + ' < 2.5) permits smooth Tukey floor tie-in (alphaFl = ' + fl.alphaFl.toFixed(2) + ') without triggering false sus-floor alerts.',
          kv: [
            { k: 'Tukey alphaFl', v: fl.alphaFl.toFixed(3) + ' (z=' + fl.zRaw.toFixed(2) + ')' },
            { k: 'D2a w_sq / CV', v: d2a.wSq.toFixed(2) + ' / ' + d2a.upperArmCv.toFixed(3) + '%' },
            { k: 'k_sta Boundary', v: 'Raw 0.73..0.81 | Prop >=0.91 | Live 1.0' },
            { k: '-Xmx128M Ballast', v: '0.07-1.06 < 6.0 MB (256 KiB pages)' }
          ],
          bullets: [
            'Phase 2 target: clean-room refactor of 6 UnifiedCalibration*.kt files (14,941 LOC, max 4,043 B) while preserving 21/21 real, 15/15 synth (0.651 cm closure), and 5/5 mount_arms.',
            'D2a locks Auto-Mount k_sta = 1.0 to match live HumanSkeleton/BgRef and de-weights deep-squat R4 protraction (-49.1% upper_arm_cv).'
          ],
          jumpToModule: 11,
          jumpLabel: 'Next: Module 11 Auto-Mount & Swaps ->'
        };
      }
      return {
        title: 'Real Capture: 074153 FPS Cloud & user2_001549 Floor Closure',
        subtitle: 'ref_v4_3 + alpha/v2 @ ebd6b198b (--calib-eval baseline_shark_v2_calib.json)',
        badge: 'REAL TELEMETRY',
        accent: P.cyan,
        summary: 'Farthest-Point Sampling turns 200 idle-heavy frames (81.0% standing) into 60 evenly distributed balls (21.7% idle), while user2_001549 proves +15.5 cm Steam Frame floor immunity without stretching shins.',
        kv: [
          { k: 'Idle Density Cut', v: '81.0% -> 21.7% (074153)' },
          { k: 'user2 Floor Offset', v: '+15.5 cm (HMD 1.651 vs 1.496 m)' },
          { k: 'Solved Lower Leg', v: '40.71 cm (tape 40.78 cm)' },
          { k: 'Corp / Synth Gate', v: '21/21 real | 15/15 synth (0.651 cm)' }
        ],
        jumpToModule: 11,
        jumpLabel: 'Next: Module 11 Auto-Mount & Swaps ->'
      };
    },
    getMetrics: function (state, api) {
      if (api.getMode() === 'sandbox') {
        var shift = Number(api.getControl('floorShiftCm'));
        if (!isFinite(shift)) shift = 15.5;
        var curved = api.getControl('curvedSpineD2a') !== false;
        var tilt = Number(api.getControl('squatTiltDeg'));
        if (!isFinite(tilt)) tilt = 45;
        var fl = computeFloorTieIn(shift);
        var d2a = computeD2aWeight(tilt, curved);
        return [
          { label: 'FloorTieIn alphaFl', value: fl.alphaFl.toFixed(2), note: 'z = ' + fl.zRaw.toFixed(2) + ' (Tukey z_c = 2.5)', color: fl.mismatch ? P.coral : P.cyan },
          { label: 'SHARK vs Naive Shin', value: fl.sharkLowerLegCm.toFixed(1) + ' cm', note: 'Naive pin: ' + fl.naiveLowerLegCm.toFixed(1) + ' cm', color: P.emerald },
          { label: 'D2a Squat w_sq', value: d2a.wSq.toFixed(2), note: 'upper_arm_cv: ' + d2a.upperArmCv.toFixed(3) + '%', color: curved ? P.emerald : P.amber },
          { label: '-Xmx128M Ballast', value: '1.06 MB', note: '< 6.0 MB cap | 256 KiB pages', color: P.violet }
        ];
      }
      return [
        { label: 'FPS Balls Placed', value: (state.fpsShown || 1) + ' / ' + (state.fpsTotal || 60), note: 'Idle share 81.0% -> 21.7%', color: P.cyan },
        { label: 'user2 HMD / Foot Y', value: (state.user2HmdY || 1.63).toFixed(2) + ' / ' + (state.user2FootY || 0.15).toFixed(2) + ' m', note: 't = ' + (state.user2TimeS || 0).toFixed(0) + ' s (p15 +0.147 m)', color: P.emerald },
        { label: 'Floor Offset Flag', value: '+15.5 cm', note: 'alphaFl = 0.00 | Mismatch TRUE', color: P.coral },
        { label: 'D2a upper_arm_cv', value: '1.063%', note: '-49.1% vs 2.089% | 0.651 cm synth', color: P.amber }
      ];
    }
  });

  /* =========================================================================
   * MODULE 11: Unified Auto-Mounting & Blind Auto-ID / Swaps
   * ========================================================================= */

  var M11_REAL_DUR = 20.0;

  var SWAP_SCENARIOS = {
    clean: {
      label: 'Clean (Identity)',
      cycleText: 'Identity: 0 swap cycles',
      detail: 'All 9 slots verified by JointMotion + hinge + forearm DFS (0 natural corpus FPs/mode).',
      guard: 'qMask bitCount <= 1 | supportedMove ok',
      color: P.emerald,
      pairs: [],
      legacyNote: 'No tracker swap required.'
    },
    lr_thigh: {
      label: 'L_TH <-> R_TH',
      cycleText: 'Cycle: (L_TH <-> R_TH)',
      detail: 'Left/Right thigh mirror swap resolved cleanly once turning SNR passes kneeCrossAmbig (snrLr >= 15.0).',
      guard: 'snrLr >= 15.0 | CalibRoles.permute',
      color: P.amber,
      pairs: [['L_TH', 'R_TH']],
      legacyNote: 'Exact 2-cycle permutation applied atomically.'
    },
    hip_chest: {
      label: 'HIP <-> CHEST',
      cycleText: 'Cycle: (HIP <-> CHEST)',
      detail: 'Torso swap requires mutual torso or neck co-excitation (rmsA >= 0.20 m/s^2 within [0.40, 2.50]x).',
      guard: 'Torso co-excite | qMask bitCount <= 1',
      color: P.amber,
      pairs: [['HIP', 'CHEST']],
      legacyNote: 'WP1 O_24 polarity isolates Rz180 first so aux IMUs never false-swap.'
    },
    cross_ch_lsh: {
      label: 'CHEST <-> L_SH',
      cycleText: 'Cycle: (CHEST <-> L_SH)',
      detail: 'Cross-body DFS cycle emitted intact by supportedCycles! Legacy hardcoded 5-pair list corrupted this into a 3-tracker scramble.',
      guard: 'True DFS cycle | 0 pair corruption',
      color: P.coral,
      pairs: [['CHEST', 'L_SH']],
      legacyNote: 'Zero hardcoded 5-pair filter; moved OTPE straps hard-reset.'
    }
  };

  function extractBentSpans(ts, isBent) {
    var spans = [];
    if (!ts || !isBent) return spans;
    var n = Math.min(ts.length, isBent.length);
    var inB = false;
    var s0 = 0;
    for (var i = 0; i < n; i++) {
      var b = isBent[i] ? 1 : 0;
      if (b && !inB) {
        inB = true;
        s0 = ts[i];
      } else if (!b && inB) {
        inB = false;
        spans.push([s0, Math.max(s0 + 0.25, ts[i - 1])]);
      }
    }
    if (inB && n > 0) {
      spans.push([s0, ts[n - 1]]);
    }
    return spans;
  }

  function buildDRelHistogram(dRel, isBent) {
    var nBins = 12;
    var lo = 0.25;
    var hi = 1.05;
    var bentCounts = [];
    var strCounts = [];
    var i;
    for (i = 0; i < nBins; i++) {
      bentCounts.push(0);
      strCounts.push(0);
    }
    if (!dRel || !isBent) {
      return { lo: lo, hi: hi, nBins: nBins, bent: bentCounts, straight: strCounts, maxC: 1 };
    }
    var n = Math.min(dRel.length, isBent.length);
    for (i = 0; i < n; i++) {
      var idx = Math.floor(((dRel[i] - lo) / (hi - lo)) * nBins);
      idx = M.clamp(idx, 0, nBins - 1);
      if (isBent[i]) {
        bentCounts[idx]++;
      } else {
        strCounts[idx]++;
      }
    }
    var maxC = 1;
    for (i = 0; i < nBins; i++) {
      var tot = bentCounts[i] + strCounts[i];
      if (tot > maxC) maxC = tot;
    }
    return { lo: lo, hi: hi, nBins: nBins, bent: bentCounts, straight: strCounts, maxC: maxC };
  }

  function renderMod11Real(ctx, w, h, t, state, api) {
    var calib = (api.signals && api.signals.calib_pose_cloud) || {};
    var ac = calib.arm_coreset || null;
    var fixB = api.getControl('fixBStrat') !== false;

    var pad = 10;
    var gap = 12;
    var leftW = Math.floor((w - pad * 2 - gap) * 0.56);
    var rightW = w - pad * 2 - gap - leftW;
    var panelH = h - pad * 2;

    /* ---- Left Panel: 073346 Elbow Bend & d_rel Timeline ---- */
    var leftBox = D.panel(
      ctx, pad, pad, leftW, panelH,
      'ArmCoreset Timeline (073346)',
      '44 bent vs 124 straight'
    );

    if (ac && ac.t_s && ac.elbow_bend_deg && ac.d_rel) {
      var ts = ac.t_s;
      var bend = ac.elbow_bend_deg;
      var dRel = ac.d_rel;
      var isBent = ac.is_bent || [];
      var tEnd = ts[ts.length - 1] || 41.75;
      var tCur = M.clamp((t / M11_REAL_DUR) * tEnd, 0, tEnd);

      if (!state.bentSpans) {
        state.bentSpans = extractBentSpans(ts, isBent);
      }
      if (!state.dRelHist) {
        state.dRelHist = buildDRelHistogram(dRel, isBent);
      }

      var curBend = M.sampleSeries(ts, bend, tCur);
      var curDRel = M.sampleSeries(ts, dRel, tCur);
      var curIdx = M.findIndex(ts, tCur);
      var curIsBent = curIdx >= 0 && isBent[curIdx] ? true : false;
      state.acTimeS = tCur;
      state.acBend = curBend;
      state.acDRel = curDRel;
      state.acIsBent = curIsBent;

      D.drawLegend(ctx, leftBox.x + 2, leftBox.y, [
        { label: 'Elbow bend (deg)', color: P.cyan, width: 2.2 },
        { label: 'Reach d_rel', color: P.amber, width: 2.2 },
        { label: 'Bent-elbow span (44)', color: P.emerald, width: 3.0 }
      ], { maxW: leftBox.w - 4, fontSize: 10, rowH: 16, itemGap: 10 });

      var footerH = 28;
      var availH = leftBox.h - 20 - footerH - 8;
      var subH1 = Math.floor(availH * 0.50);
      var subH2 = availH - subH1 - 8;

      // Top subplot: elbow_bend_deg
      var ax1 = D.axes(ctx, { x: leftBox.x, y: leftBox.y + 18, w: leftBox.w, h: subH1 }, {
        xMin: 0,
        xMax: 42,
        yMin: 0,
        yMax: 160,
        xTicks: 6,
        yTicks: 4,
        yLabel: 'Bend (deg)',
        padLeft: 44,
        padRight: 10,
        padTop: 6,
        padBottom: 18,
        fmtX: function (v) { return v.toFixed(0) + 's'; }
      });

      // Bottom subplot: d_rel
      var ax2 = D.axes(ctx, { x: leftBox.x, y: leftBox.y + 18 + subH1 + 8, w: leftBox.w, h: subH2 }, {
        xMin: 0,
        xMax: 42,
        yMin: 0.2,
        yMax: 1.15,
        xTicks: 6,
        yTicks: 4,
        xLabel: 'Capture Time (s) - 073346 straight-arm spin corridor [10..27 s]',
        yLabel: 'Reach d_rel',
        padLeft: 44,
        padRight: 10,
        padTop: 6,
        padBottom: 28,
        fmtX: function (v) { return v.toFixed(0) + 's'; },
        fmtY: function (v) { return v.toFixed(2); }
      });

      // Shade bent spans on both subplots (yOffset=24 clears top playhead badge rail)
      for (var s = 0; s < state.bentSpans.length; s++) {
        var sp = state.bentSpans[s];
        var lbl1 = (s === 1) ? 'Bent' : null;
        D.drawSpanV(ctx, ax1, sp[0], sp[1], lbl1, P.emerald, { alpha: 0.16, yOffset: 24 });
        D.drawSpanV(ctx, ax2, sp[0], sp[1], null, P.emerald, { alpha: 0.16 });
      }
      // Subtle straight-spin label in [10..27 s] below top playhead badge rail
      D.drawSpanV(ctx, ax1, 10.0, 27.3, 'Straight-arm spin (1,268 deg)', P.coral, { alpha: 0.08, yOffset: 24 });
      D.drawSpanV(ctx, ax2, 10.0, 27.3, 'd_rel ~ 0.984 (collinear)', P.coral, { alpha: 0.08, yOffset: 24 });

      // Horizontal thresholds: 65 deg bend & 0.85 d_rel
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.lineWidth = 1.1;
      var y65 = ax1.ty(65);
      ctx.strokeStyle = D.alphaColor(P.emerald, 0.7);
      ctx.beginPath();
      ctx.moveTo(ax1.plot.x, y65);
      ctx.lineTo(ax1.plot.x + ax1.plot.w, y65);
      ctx.stroke();

      var y85 = ax2.ty(0.85);
      ctx.strokeStyle = D.alphaColor(P.coral, 0.7);
      ctx.beginPath();
      ctx.moveTo(ax2.plot.x, y85);
      ctx.lineTo(ax2.plot.x + ax2.plot.w, y85);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();

      // Ghost & active curves
      D.plotCurve(ctx, ax1, ts, bend, { color: D.alphaColor(P.cyan, 0.25), width: 1.2 });
      D.plotCurve(ctx, ax1, ts, bend, { color: P.cyan, width: 2.2, maxX: tCur });

      D.plotCurve(ctx, ax2, ts, dRel, { color: D.alphaColor(P.amber, 0.25), width: 1.2 });
      D.plotCurve(ctx, ax2, ts, dRel, { color: P.amber, width: 2.2, maxX: tCur });

      D.drawPlayhead(ctx, ax1, tCur, curBend.toFixed(0) + ' deg', curIsBent ? P.emerald : P.coral);
      D.drawPlayhead(ctx, ax2, tCur, 'd_rel ' + curDRel.toFixed(2), curIsBent ? P.emerald : P.amber);

      // Footer live readout bar
      var fBox = drawSubCard(ctx, leftBox.x, leftBox.y + leftBox.h - footerH, leftBox.w, footerH, null, curIsBent ? P.emerald : P.coral, null);
      ctx.save();
      ctx.font = '600 10px ' + FONT_MONO;
      ctx.fillStyle = P.text;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      var stTxt = curIsBent
        ? 'BENT TRIANGLE (med d_rel = 0.554, sv1=25.90, cond=5.09)'
        : 'STRAIGHT-ARM SPIN (med d_rel = 0.984, collinear)';
      ctx.fillText(
        fitText(ctx, 't=' + tCur.toFixed(1) + 's | ' + stTxt, fBox.w),
        fBox.x, fBox.y + fBox.h * 0.5
      );
      ctx.restore();
    }

    /* ---- Right Panel: d_rel Histogram + Fix B Pool + Fix C / Status ---- */
    var rightBox = D.panel(
      ctx, pad + leftW + gap, pad, rightW, panelH,
      'Fix B & Fix C Gates',
      fixB ? 'armsSolved = TRUE' : 'armsSolved = FALSE'
    );

    var cg = 8;
    var hHist = 158;
    var hPool = 126;
    var hGate = rightBox.h - hHist - hPool - cg * 2;
    var ry = rightBox.y;

    // 1. Real d_rel Histogram
    var hc = drawSubCard(ctx, rightBox.x, ry, rightBox.w, hHist, 'Real d_rel Distribution (n=168)', P.cyan, 'med 0.554 vs 0.984');
    var hist = state.dRelHist || buildDRelHistogram(ac && ac.d_rel, ac && ac.is_bent);
    var plotX = hc.x + 24;
    var plotY = hc.y + 8;
    var plotW = hc.w - 30;
    var plotH = hc.h - 28;
    var binW = plotW / hist.nBins;

    ctx.save();
    ctx.fillStyle = 'rgba(8, 13, 25, 0.55)';
    ctx.fillRect(plotX, plotY, plotW, plotH);
    ctx.strokeStyle = P.panelBorder;
    ctx.lineWidth = 1;
    ctx.strokeRect(plotX, plotY, plotW, plotH);

    for (var b = 0; b < hist.nBins; b++) {
      var bx = plotX + b * binW + 1.5;
      var bw = Math.max(2, binW - 3);
      var cBent = hist.bent[b];
      var cStr = hist.straight[b];
      var hB = (cBent / hist.maxC) * (plotH - 6);
      var hS = (cStr / hist.maxC) * (plotH - 6);
      if (hB > 0.5) {
        ctx.fillStyle = P.emerald;
        ctx.fillRect(bx, plotY + plotH - hB, bw, hB);
      }
      if (hS > 0.5) {
        ctx.fillStyle = P.coral;
        ctx.fillRect(bx, plotY + plotH - hB - hS, bw, hS);
      }
    }

    // Labels for histogram x-axis
    ctx.font = '500 9.5px ' + FONT_MONO;
    ctx.fillStyle = P.muted;
    ctx.textBaseline = 'top';
    ctx.textAlign = 'left';
    ctx.fillText('0.25 (bent)', plotX, plotY + plotH + 4);
    ctx.textAlign = 'center';
    ctx.fillText('0.65', plotX + plotW * 0.5, plotY + plotH + 4);
    ctx.textAlign = 'right';
    ctx.fillText('1.05 (straight)', plotX + plotW, plotY + plotH + 4);

    // Count max label on Y
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText(String(hist.maxC), plotX - 4, plotY + 6);
    ctx.fillText('0', plotX - 4, plotY + plotH - 2);

    // Clean top-left legend pills inside histogram
    D.drawBadge(ctx, plotX + 4, plotY + 4, 'Bent: 44 (26.2%)', P.emerald, 'left');
    D.drawBadge(ctx, plotX + 4, plotY + 25, 'Straight: 124 (73.8%)', P.coral, 'left');
    ctx.restore();
    ry += hHist + cg;

    // 2. Fix B Stratification Pool Bar
    var pc = drawSubCard(
      ctx, rightBox.x, ry, rightBox.w, hPool,
      'Fix B Saturation-Gated ArmCoreset',
      fixB ? P.emerald : P.coral,
      fixB ? 'STRATIFIED' : 'UNSTRATIFIED'
    );
    ctx.save();
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.font = '600 10px ' + FONT_MONO;
    var bentShare = fixB ? 0.25 : 0.081; // 40/160 per-arm pool vs 26/320 unstratified
    var barLabel = fixB
      ? 'Sat trigger (aIdx>=160 & bent<32): 40 bent reserved'
      : 'Saturated 320/320: only 26 bent (8.1% < 10% req)';
    ctx.fillStyle = P.text;
    ctx.fillText(fitText(ctx, barLabel, pc.w), pc.x, pc.y + 1);

    // Stacked bar: emerald bent + coral straight
    var pbY = pc.y + 18;
    var pbH = 16;
    D.roundRect(ctx, pc.x, pbY, pc.w, pbH, 4);
    ctx.fillStyle = D.alphaColor(P.coral, 0.55);
    ctx.fill();
    D.roundRect(ctx, pc.x, pbY, Math.max(8, pc.w * bentShare), pbH, 4);
    ctx.fillStyle = P.emerald;
    ctx.fill();

    // 10% threshold tick on bar
    var thrX = pc.x + pc.w * 0.10;
    ctx.strokeStyle = P.white;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(thrX, pbY - 3);
    ctx.lineTo(thrX, pbY + pbH + 3);
    ctx.stroke();

    ctx.font = '600 9.5px ' + FONT_MONO;
    ctx.fillStyle = P.muted;
    ctx.fillText(
      fitText(ctx, fixB ? 'reqBent capped: min(12, max(8, 10%)) -> 12' : '10% gate requires 32 bent balls -> STARVED', pc.w),
      pc.x, pbY + 22
    );

    D.drawBadge(
      ctx, pc.x, pbY + 42,
      fixB ? 'armsSolved = TRUE (5/5 mount_arms)' : 'armsSolved = FALSE (073346 starved)',
      fixB ? P.emerald : P.coral,
      'left'
    );
    ctx.restore();
    ry += hPool + cg;

    // 3. Fix C 720 deg Gate + StandLock / R_right Status
    var gc = drawSubCard(ctx, rightBox.x, ry, rightBox.w, hGate, 'Fix C 720 deg Gate & Transport', P.amber, 'dur < 60 s');
    ctx.save();
    var mX = gc.x;
    var mW = gc.w;
    var mY = gc.y + 16;
    var maxDeg = 1400;
    function gx(deg) { return mX + M.clamp(deg / maxDeg, 0, 1) * mW; }

    D.roundRect(ctx, mX, mY, mW, 12, 4);
    ctx.fillStyle = 'rgba(30, 44, 69, 0.85)';
    ctx.fill();
    // Calm waving <= 602.7 deg
    ctx.fillStyle = D.alphaColor(P.emerald, 0.72);
    ctx.fillRect(mX + 1, mY + 1, gx(602.7) - mX - 1, 10);
    // Multi-turn spin band 849..1268 deg
    ctx.fillStyle = D.alphaColor(P.amber, 0.78);
    ctx.fillRect(gx(849), mY + 1, gx(1268) - gx(849), 10);
    // 720 deg gate line
    ctx.strokeStyle = P.white;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(gx(720), mY - 3);
    ctx.lineTo(gx(720), mY + 15);
    ctx.stroke();

    ctx.font = '600 9px ' + FONT_MONO;
    ctx.textBaseline = 'bottom';
    ctx.textAlign = 'left';
    ctx.fillStyle = P.emerald;
    ctx.fillText('Calm <=602.7 (locked)', mX, mY - 3);
    ctx.textAlign = 'right';
    ctx.fillStyle = P.amber;
    ctx.fillText('Spin 849..1268 (open)', mX + mW, mY - 3);

    ctx.textBaseline = 'top';
    ctx.textAlign = 'center';
    ctx.fillStyle = P.white;
    ctx.fillText('720 deg gate', gx(720), mY + 15);

    ctx.textAlign = 'left';
    ctx.font = '600 9.5px ' + FONT_MONO;
    ctx.fillStyle = P.cyan;
    ctx.fillText(fitText(ctx, 'StandLock: Torso-IMU (0.00 deg glance skew)', gc.w), gc.x, mY + 34);
    ctx.fillStyle = P.emerald;
    ctx.fillText(fitText(ctx, 'R_right FP64: < 1e-11 m | 0/160 cold wipes', gc.w), gc.x, mY + 50);
    ctx.restore();
  }

  function renderMod11Sandbox(ctx, w, h, t, state, api) {
    var glanceDeg = Number(api.getControl('headGlanceDeg'));
    if (!isFinite(glanceDeg)) glanceDeg = 32;
    var turnDeg = Number(api.getControl('roomTurnDeg'));
    if (!isFinite(turnDeg)) turnDeg = 85;
    var swapKey = String(api.getControl('swapScenario') || 'cross_ch_lsh');
    var scen = SWAP_SCENARIOS[swapKey] || SWAP_SCENARIOS.cross_ch_lsh;

    var pad = 10;
    var gap = 10;
    var colW = Math.floor((w - pad * 2 - gap * 2) / 3);
    var colW3 = w - pad * 2 - gap * 2 - colW * 2;
    var panelH = h - pad * 2;

    /* ---- Sub-Panel 1: Torso-IMU StandLock vs Head Glance ---- */
    var p1 = D.panel(ctx, pad, pad, colW, panelH, '1. Torso StandLock', 'vs HMD dhy');
    var diag1H = Math.floor(p1.h * 0.58);
    var cx1 = p1.x + p1.w * 0.5;
    var cy1 = p1.y + diag1H * 0.54;
    var rad1 = Math.min(p1.w * 0.36, diag1H * 0.38);

    ctx.save();
    // Compass ring
    ctx.strokeStyle = P.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(cx1, cy1, rad1, 0, Math.PI * 2);
    ctx.stroke();

    ctx.font = '600 9.5px ' + FONT_MONO;
    ctx.fillStyle = P.muted;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText('0 deg (Body Fwd)', cx1, cy1 - rad1 - 4);

    var gRad = M.deg2rad(glanceDeg);

    // Legacy HMD-dragged ghost torso (rotated by glanceDeg)
    if (Math.abs(glanceDeg) >= 2) {
      ctx.save();
      ctx.translate(cx1, cy1);
      ctx.rotate(gRad);
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = D.alphaColor(P.coral, 0.85);
      ctx.fillStyle = D.alphaColor(P.coral, 0.12);
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.ellipse(0, 0, rad1 * 0.72, rad1 * 0.34, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();
    }

    // Rock-steady Torso-IMU StandLock torso (0 deg)
    ctx.fillStyle = D.alphaColor(P.emerald, 0.16);
    ctx.strokeStyle = P.emerald;
    ctx.lineWidth = 2.0;
    ctx.beginPath();
    ctx.ellipse(cx1, cy1, rad1 * 0.72, rad1 * 0.34, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // StandLock forward arrow (North)
    D.drawArrow(ctx, cx1, cy1, cx1, cy1 - rad1 * 0.92, P.emerald, 2.5, 9);

    // HMD glance cone + rotating head circle
    ctx.save();
    ctx.translate(cx1, cy1);
    ctx.rotate(gRad);
    ctx.fillStyle = D.alphaColor(P.amber, 0.16);
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.arc(0, 0, rad1 * 0.94, -Math.PI * 0.5 - 0.28, -Math.PI * 0.5 + 0.28);
    ctx.closePath();
    ctx.fill();

    // Head circle
    ctx.fillStyle = P.panel;
    ctx.strokeStyle = P.amber;
    ctx.lineWidth = 2.0;
    ctx.beginPath();
    ctx.arc(0, 0, rad1 * 0.25, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    // Nose/visor notch
    D.drawArrow(ctx, 0, -rad1 * 0.18, 0, -rad1 * 0.82, P.amber, 2.2, 8);
    ctx.restore();
    ctx.restore();

    // Bottom info card for Panel 1
    var c1 = drawSubCard(ctx, p1.x, p1.y + diag1H + 6, p1.w, p1.h - diag1H - 6, 'Mounting Reference Yaw Skew', P.emerald, null);
    ctx.save();
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.font = '600 10px ' + FONT_MONO;
    ctx.fillStyle = P.emerald;
    ctx.fillText(fitText(ctx, 'Torso StandLock: 0.00 deg', c1.w), c1.x, c1.y + 2);
    drawMeterBar(ctx, c1.x, c1.y + 17, c1.w, 7, 0.015, P.emerald);

    ctx.fillStyle = P.coral;
    ctx.fillText(fitText(ctx, 'Legacy HMD dhy: ' + (glanceDeg > 0 ? '+' : '') + glanceDeg.toFixed(0) + ' deg', c1.w), c1.x, c1.y + 30);
    drawMeterBar(ctx, c1.x, c1.y + 45, c1.w, 7, Math.abs(glanceDeg) / 50.0, P.coral);

    ctx.font = '500 9.5px ' + FONT_SANS;
    ctx.fillStyle = P.muted;
    D.wrapText(
      ctx,
      '1.0 s quiet / 6.0 s fallback + two-evidence guard blocks post-squat UI glances (001619: +0.000 deg, 120851: 0.110 deg).',
      c1.x, c1.y + 59, c1.w, 13
    );
    ctx.restore();

    /* ---- Sub-Panel 2: FP64 R_right Strap Transport ---- */
    var x2 = pad + colW + gap;
    var p2 = D.panel(ctx, x2, pad, colW, panelH, '2. R_right Transport', '< 1e-11 m');
    var diag2H = Math.floor(p2.h * 0.58);
    var cx2 = p2.x + p2.w * 0.5;
    var cy2 = p2.y + diag2H * 0.54;
    var rad2 = Math.min(p2.w * 0.34, diag2H * 0.36);

    var turnRad = M.deg2rad(turnDeg);
    var naiveWipe = turnDeg > 75.0;

    ctx.save();
    // Outer rotation arc guide
    ctx.strokeStyle = P.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(cx2, cy2, rad2 * 1.12, 0, Math.PI * 2);
    ctx.stroke();

    // Arc sweeping roomTurnDeg from -PI/2 clockwise
    if (turnDeg > 1) {
      ctx.strokeStyle = D.alphaColor(P.cyan, 0.65);
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.arc(cx2, cy2, rad2 * 1.12, -Math.PI * 0.5, -Math.PI * 0.5 + turnRad);
      ctx.stroke();
    }

    // Limb cross-section (thigh skin cylinder)
    ctx.fillStyle = 'rgba(56, 189, 248, 0.10)';
    ctx.strokeStyle = P.cyan;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(cx2, cy2, rad2 * 0.62, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Bone center dot
    ctx.fillStyle = P.white;
    ctx.beginPath();
    ctx.arc(cx2, cy2, 3.2, 0, Math.PI * 2);
    ctx.fill();

    // Naive untransported ghost strap (stays fixed at North, drifting off skin -> >75 deg wipe!)
    if (turnDeg >= 5) {
      var gx0 = cx2;
      var gy0 = cy2 - rad2 * 0.68;
      ctx.save();
      ctx.setLineDash([3, 2]);
      ctx.strokeStyle = D.alphaColor(P.coral, 0.85);
      ctx.fillStyle = D.alphaColor(P.coral, 0.16);
      ctx.lineWidth = 1.4;
      ctx.strokeRect(gx0 - 9, gy0 - 5, 18, 10);
      ctx.fillRect(gx0 - 9, gy0 - 5, 18, 10);
      ctx.beginPath();
      ctx.moveTo(cx2, cy2);
      ctx.lineTo(gx0, gy0);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();
    }

    // FP64 R_right transported tracker rotating rigidly with skin
    var sx = cx2 + Math.sin(turnRad) * (rad2 * 0.68);
    var sy = cy2 - Math.cos(turnRad) * (rad2 * 0.68);
    D.drawArrow(ctx, cx2, cy2, sx, sy, P.emerald, 2.2, 7);

    ctx.save();
    ctx.translate(sx, sy);
    ctx.rotate(turnRad);
    D.roundRect(ctx, -10, -6, 20, 12, 3);
    ctx.fillStyle = P.emerald;
    ctx.fill();
    ctx.strokeStyle = P.white;
    ctx.lineWidth = 1.2;
    ctx.stroke();
    // Outward +Z PCB normal arrow
    D.drawArrow(ctx, 0, -6, 0, -22, P.cyan, 1.8, 6);
    ctx.restore();

    D.drawBadge(ctx, p2.x + 2, p2.y + 2, 'Turn +' + turnDeg.toFixed(0) + ' deg', P.cyan, 'left');
    D.drawBadge(
      ctx, p2.x + p2.w - 2, p2.y + 2,
      naiveWipe ? 'Naive: WIPE' : '8/8 GREEN',
      naiveWipe ? P.coral : P.emerald,
      'right'
    );
    ctx.restore();

    // Bottom info card for Panel 2
    var c2 = drawSubCard(ctx, p2.x, p2.y + diag2H + 6, p2.w, p2.h - diag2H - 6, 'FP64 Transport Invariance', P.cyan, null);
    ctx.save();
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.font = '600 9.5px ' + FONT_MONO;
    ctx.fillStyle = P.cyan;
    ctx.fillText(fitText(ctx, 'R_right = mntOri * attFix', c2.w), c2.x, c2.y + 1);
    ctx.fillText(fitText(ctx, '        * mntRotFix * tposeDown', c2.w), c2.x, c2.y + 14);

    ctx.fillStyle = P.emerald;
    ctx.fillText(fitText(ctx, 'FP64 dM err: < 1e-11 m (8/8 OK)', c2.w), c2.x, c2.y + 32);
    ctx.fillStyle = naiveWipe ? P.coral : P.amber;
    ctx.fillText(
      fitText(ctx, 'Naive leak: +' + turnDeg.toFixed(0) + ' deg' + (naiveWipe ? ' (>75 WIPE!)' : ' (<75 deg)'), c2.w),
      c2.x, c2.y + 47
    );
    ctx.fillStyle = P.muted;
    ctx.fillText(fitText(ctx, 'Cold-boot mask (dM=I): 0/160 wipes', c2.w), c2.x, c2.y + 63);
    ctx.fillText(fitText(ctx, 'YZX gimbal fix: 90 -> <0.05 deg', c2.w), c2.x, c2.y + 78);
    ctx.restore();

    /* ---- Sub-Panel 3: LiveSwapMonitor 9-Slot DFS Cycle Visualizer ---- */
    var x3 = x2 + colW + gap;
    var p3 = D.panel(ctx, x3, pad, colW3, panelH, '3. LiveSwapMonitor', '0.164 ms');
    var diag3H = Math.floor(p3.h * 0.63);
    var gx3 = p3.x;
    var gy3 = p3.y;
    var gw3 = p3.w;
    var gh3 = diag3H;

    // 9-slot body graph normalized coordinates
    var nodes = {
      CHEST: { u: 0.50, v: 0.17, lbl: 'CHEST', side: 'top' },
      WAIST: { u: 0.50, v: 0.34, lbl: 'WAIST', side: 'right' },
      HIP:   { u: 0.50, v: 0.50, lbl: 'HIP',   side: 'right' },
      L_UA:  { u: 0.18, v: 0.25, lbl: 'L_UA',  side: 'left' },
      R_UA:  { u: 0.82, v: 0.25, lbl: 'R_UA',  side: 'right' },
      L_TH:  { u: 0.32, v: 0.69, lbl: 'L_TH',  side: 'left' },
      R_TH:  { u: 0.68, v: 0.69, lbl: 'R_TH',  side: 'right' },
      L_SH:  { u: 0.28, v: 0.89, lbl: 'L_SH',  side: 'left' },
      R_SH:  { u: 0.72, v: 0.89, lbl: 'R_SH',  side: 'right' }
    };

    var edges = [
      ['CHEST', 'WAIST'], ['WAIST', 'HIP'],
      ['CHEST', 'L_UA'], ['CHEST', 'R_UA'],
      ['HIP', 'L_TH'], ['HIP', 'R_TH'],
      ['L_TH', 'L_SH'], ['R_TH', 'R_SH']
    ];

    var pos = {};
    var keys = Object.keys(nodes);
    var i;
    for (i = 0; i < keys.length; i++) {
      var nk = keys[i];
      pos[nk] = {
        x: gx3 + 22 + nodes[nk].u * (gw3 - 44),
        y: gy3 + 10 + nodes[nk].v * (gh3 - 20)
      };
    }

    var swappedSet = {};
    for (i = 0; i < scen.pairs.length; i++) {
      swappedSet[scen.pairs[i][0]] = true;
      swappedSet[scen.pairs[i][1]] = true;
    }

    ctx.save();
    // Draw skeleton edges
    ctx.strokeStyle = P.panelBorder;
    ctx.lineWidth = 2.0;
    for (i = 0; i < edges.length; i++) {
      var a = pos[edges[i][0]];
      var b = pos[edges[i][1]];
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }

    // Draw animated bidirectional DFS swap cycle arrows
    for (i = 0; i < scen.pairs.length; i++) {
      var pA = pos[scen.pairs[i][0]];
      var pB = pos[scen.pairs[i][1]];
      var dx = pB.x - pA.x;
      var dy = pB.y - pA.y;
      var dLen = Math.hypot(dx, dy) || 1;
      var rTrim = 11;
      var ax0 = pA.x + (dx / dLen) * rTrim;
      var ay0 = pA.y + (dy / dLen) * rTrim;
      var bx0 = pB.x - (dx / dLen) * rTrim;
      var by0 = pB.y - (dy / dLen) * rTrim;
      var bend = Math.min(34, Math.max(18, dLen * 0.24));
      drawCurvedArrow(ctx, ax0, ay0, bx0, by0, bend, scen.color, 2.3, t * 0.75);
      drawCurvedArrow(ctx, bx0, by0, ax0, ay0, bend, scen.color, 2.3, t * 0.75 + 0.5);
    }

    // Draw 9 slot nodes + crisp non-overlapping labels
    for (i = 0; i < keys.length; i++) {
      var k = keys[i];
      var pt = pos[k];
      var isSw = Boolean(swappedSet[k]);
      var col = isSw ? scen.color : P.emerald;

      if (isSw) {
        ctx.fillStyle = D.alphaColor(col, 0.24);
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 13, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.fillStyle = P.bg;
      ctx.strokeStyle = col;
      ctx.lineWidth = isSw ? 2.4 : 1.7;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 7.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.font = (isSw ? '700' : '600') + ' 9.5px ' + FONT_MONO;
      ctx.fillStyle = isSw ? P.white : P.muted;
      var side = nodes[k].side;
      if (side === 'top') {
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        ctx.fillText(nodes[k].lbl, pt.x, pt.y - 10);
      } else if (side === 'left') {
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        ctx.fillText(nodes[k].lbl, pt.x - 11, pt.y);
      } else {
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText(nodes[k].lbl, pt.x + 11, pt.y);
      }
    }
    ctx.restore();

    // Bottom status card for Panel 3
    var c3 = drawSubCard(ctx, p3.x, p3.y + diag3H + 6, p3.w, p3.h - diag3H - 6, scen.cycleText, scen.color, null);
    ctx.save();
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.font = '600 9.5px ' + FONT_MONO;
    ctx.fillStyle = P.text;
    ctx.fillText(fitText(ctx, scen.guard, c3.w), c3.x, c3.y + 1);

    // Split-lock stall bar comparison (68.5 ms vs 0.164 ms)
    ctx.fillStyle = P.muted;
    ctx.fillText('Legacy @Sync stall: 68.5 ms', c3.x, c3.y + 18);
    drawMeterBar(ctx, c3.x, c3.y + 31, c3.w, 6, 1.0, P.coral);

    ctx.fillStyle = P.emerald;
    ctx.fillText('Split-lock: 0.164 ms (417x, -99.9% alloc)', c3.x, c3.y + 42);
    drawMeterBar(ctx, c3.x, c3.y + 55, c3.w, 6, 0.02, P.emerald);

    ctx.font = '500 9.5px ' + FONT_SANS;
    ctx.fillStyle = P.muted;
    D.wrapText(ctx, scen.legacyNote, c3.x, c3.y + 66, c3.w, 12.5);
    ctx.restore();
  }

  E.registerDemo({
    id: 11,
    slug: 'mod-11',
    shortTitle: 'Auto-Mount & Blind Auto-ID',
    title: '11. Unified Auto-Mounting & Blind Auto-ID / Swaps',
    subtitle: 'Fix B saturation-gated ArmCoreset, Fix C 720 deg torso-travel gate, torso-IMU StandLock, FP64 R_right strap transport, and LiveSwapMonitor DFS cycles.',
    badge: 'Mount/ID',
    hasRealCapture: true,
    hasSandbox: true,
    defaultMode: 'real',
    autoPlay: true,
    durationSec: { real: M11_REAL_DUR, sandbox: 12.0 },
    controls: [
      {
        id: 'fixBStrat',
        type: 'toggle',
        label: 'Fix B Saturation Stratification',
        default: true,
        onLabel: 'ON',
        offLabel: 'OFF',
        modes: ['real']
      },
      {
        id: 'headGlanceDeg',
        type: 'slider',
        label: 'Head Glance Yaw',
        min: -50,
        max: 50,
        step: 1,
        default: 32,
        unit: 'deg',
        modes: ['sandbox'],
        format: function (v) {
          var n = Number(v);
          return (n > 0 ? '+' : '') + n.toFixed(0) + ' deg';
        }
      },
      {
        id: 'roomTurnDeg',
        type: 'slider',
        label: 'Room Turn (R_right)',
        min: 0,
        max: 150,
        step: 1,
        default: 85,
        unit: 'deg',
        modes: ['sandbox'],
        format: function (v) {
          return '+' + Number(v).toFixed(0) + ' deg';
        }
      },
      {
        id: 'swapScenario',
        type: 'select',
        label: 'Swap Scenario',
        default: 'cross_ch_lsh',
        modes: ['sandbox'],
        options: [
          { value: 'clean', label: 'Clean (Identity)' },
          { value: 'lr_thigh', label: 'L_TH <-> R_TH' },
          { value: 'hip_chest', label: 'HIP <-> CHEST' },
          { value: 'cross_ch_lsh', label: 'CHEST <-> L_SH' }
        ]
      }
    ],
    explainer: {
      physics: [
        'Fast straight-arm spinning (1,268 deg on 073346) saturates an unstratified ArmCoreset (320/320) and pushes well-conditioned bent-elbow triangles (44 samples, 26.2%, median d_rel = 0.554) down to 8.1% < 10%, falsely tripping armsSolved = False. Fix B triggers two-pool stratification strictly on saturation (aIdx >= 160 && bent < 32) with capped reqBent <= 12 (2 arms), restoring 5/5 mount_arms without duplicating unsaturated captures (001316).',
        'Fix C suppresses spurious < 60 s open-chain arm drift (Pseudo-Huber d = 3.0) unless Stage 0 torso yaw travel reaches >= 720 deg (separating calm <= 602.7 deg waving from 849..1,268 deg spins). Meanwhile, torso-IMU StandLock + two-evidence protection holds body mounting yaw invariant to head glances (0.00 deg skew), and FP64 R_right = mountingOrientation * attachmentFix * mountRotFix * tposeDownFix transports learned straps across room turns (< 1e-11 m, 0/160 cold-boot wipes via unmounted dM = I masking).',
        'In alpha/v2, legacy BlindTrackerAutoId.kt is retired and cleanly split across CalibRoles.kt (complete-permutation assignment), UnifiedCalibrationRolesAndCoresets.kt (supportedCycles DFS), and LiveSwapMonitor.kt (split worker -> rawRingLock over SharedRawPoseRing with 0.4/6 ms CooperativePacer and pooled SwapSnapshot). True DFS permutation cycles handle cross-body swaps (CHEST <-> L_SH) cleanly with 0 natural corpus FPs/mode and 0.164 ms pose impact (down 417x from 68.5 ms).'
      ],
      whatToWatch: [
        'Real Capture: Follow 073346 across the bent-elbow triangles (green spans, d_rel ~ 0.554) and the long straight-arm spin corridor (10..27 s, d_rel ~ 0.984). Toggle Fix B Saturation Stratification OFF/ON to compare unstratified starvation (8.1% -> armsSolved = False) against Fix B recovery (5/5 mount_arms).',
        'Sandbox Panel 1 & 2: Sweep Head Glance Yaw (-50..+50 deg) to see torso-IMU StandLock stay locked at 0.00 deg while legacy HMD dhy drags the body, then sweep Room Turn (0..150 deg) past 75 deg to see FP64 R_right keep straps glued to skin (< 1e-11 m) where naive mountRotFix leaks and wipes.',
        'Sandbox Panel 3: Switch Swap Scenario across Clean, L_TH <-> R_TH, HIP <-> CHEST, and Cross-Body CHEST <-> L_SH to inspect exact DFS permutation cycles emitted by supportedCycles + CalibRoles.permute.'
      ],
      codeRefs: [
        'ik/UnifiedCalibrationRolesAndCoresets.kt:supportedCycles',
        'ik/ContinuousMountingCalibrator.kt',
        'ik/StandLock.kt',
        'ik/LiveSwapMonitor.kt',
        'ik/CalibRoles.kt',
        'trackers/TrackerResetsHandler.kt:copyRightMountRotD'
      ],
      links: [
        { label: 'Ch 06: Calibration, Swaps & Phase 2', href: '../design/06_calibration_swaps_and_phase2_roadmap.md' },
        { label: 'Human Physics Guide', href: '../HUMAN_PHYSICS_GUIDE.md' },
        { label: 'System Architecture Index', href: '../README.md' }
      ]
    },
    init: function () {
      return {
        bentSpans: null,
        dRelHist: null,
        acTimeS: 0,
        acBend: 110.9,
        acDRel: 0.53,
        acIsBent: true
      };
    },
    onReset: function (state) {
      state.acTimeS = 0;
    },
    onModeChange: function () {},
    onControlChange: function () {},
    render: function (ctx, w, h, t, dt, state, api) {
      D.clear(ctx, w, h);
      if (api.getMode() === 'sandbox') {
        renderMod11Sandbox(ctx, w, h, t, state, api);
      } else {
        renderMod11Real(ctx, w, h, t, state, api);
      }
    },
    getDynamicCard: function (state, api) {
      if (api.getMode() === 'sandbox') {
        var glance = Number(api.getControl('headGlanceDeg'));
        if (!isFinite(glance)) glance = 32;
        var turn = Number(api.getControl('roomTurnDeg'));
        if (!isFinite(turn)) turn = 85;
        var swapKey = String(api.getControl('swapScenario') || 'cross_ch_lsh');
        var scen = SWAP_SCENARIOS[swapKey] || SWAP_SCENARIOS.cross_ch_lsh;
        return {
          title: 'Auto-Mount & LiveSwapMonitor Diagnostics: ' + scen.label,
          subtitle: 'CalibRoles + LiveSwapMonitor + UnifiedCalibrationRolesAndCoresets (BlindTrackerAutoId retired in alpha/v2)',
          badge: swapKey === 'clean' ? 'IDENTITY OK' : 'DFS CYCLE',
          accent: scen.color,
          summary: scen.detail,
          kv: [
            { k: 'StandLock vs dhy', v: '0.00 deg vs ' + (glance > 0 ? '+' : '') + glance.toFixed(0) + ' deg' },
            { k: 'R_right Room Turn', v: '+' + turn.toFixed(0) + ' deg (< 1e-11 m, 0/160 wipes)' },
            { k: 'Detected Cycle', v: scen.cycleText },
            { k: 'Split-Lock Impact', v: '0.164 ms (417x vs 68.5 ms)' }
          ],
          bullets: [
            'LiveSwapMonitor runs off-pose-thread on SharedRawPoseRing (0.4/6 ms pacer, pooled SwapSnapshot -99.9% allocs, qMask bitCount <= 1).',
            'Moved or originally unassigned trackers never inherit pre-swap OTPE straps; applying a swap resets moved edges cleanly.'
          ],
          jumpToModule: 1,
          jumpLabel: 'Return to Module 01 Architecture Map ->'
        };
      }
      var fixB = api.getControl('fixBStrat') !== false;
      return {
        title: 'Real Capture 073346: Fix B ArmCoreset & Fix C 720 deg Gate',
        subtitle: '44 bent-elbow samples (26.2%, med d_rel = 0.554) vs 124 straight-arm spins (73.8%, med d_rel = 0.984)',
        badge: fixB ? 'armsSolved = TRUE' : 'armsSolved = FALSE',
        accent: fixB ? P.emerald : P.coral,
        summary: fixB
          ? 'Fix B triggers strictly on ArmCoreset saturation (aIdx >= 160 && bent < 32), reserving up to 40 bent balls and capping reqBent <= 12 to restore 5/5 mount_arms while Fix C unlocks arm drift cleanly at 1,268 >= 720 deg.'
          : 'Without Fix B saturation stratification, straight-arm spinning saturates 320/320 world-frame balls and pushes the 26 bent balls down to 8.1% < 10%, starving 073346 to armsSolved = False.',
        kv: [
          { k: 'Bent vs Straight', v: '44 (26.2%) vs 124 (73.8%)' },
          { k: 'Median d_rel', v: '0.554 (bent) vs 0.984 (straight)' },
          { k: 'Fix C Torso Travel', v: '1,268 deg >= 720 deg (calm <= 602.7)' },
          { k: '3.5-sigma Rao Handoff', v: '0 s BgRef lockout | 0/160 cold wipes' }
        ],
        jumpToModule: 10,
        jumpLabel: 'Back to Module 10 Auto-Proportions ->'
      };
    },
    getMetrics: function (state, api) {
      if (api.getMode() === 'sandbox') {
        var glance = Number(api.getControl('headGlanceDeg'));
        if (!isFinite(glance)) glance = 32;
        var turn = Number(api.getControl('roomTurnDeg'));
        if (!isFinite(turn)) turn = 85;
        var swapKey = String(api.getControl('swapScenario') || 'cross_ch_lsh');
        var scen = SWAP_SCENARIOS[swapKey] || SWAP_SCENARIOS.cross_ch_lsh;
        return [
          { label: 'StandLock Skew', value: '0.00 deg', note: 'Legacy HMD dhy: ' + (glance > 0 ? '+' : '') + glance.toFixed(0) + ' deg', color: P.emerald },
          { label: 'R_right Transport', value: '< 1e-11 m', note: '+' + turn.toFixed(0) + ' deg turn | 0/160 wipes', color: P.cyan },
          { label: 'DFS Swap Output', value: scen.label, note: scen.guard, color: scen.color },
          { label: 'Pose-Thread Stall', value: '0.164 ms', note: 'Down from 68.5 ms (-99.9% alloc)', color: P.violet }
        ];
      }
      var fixB = api.getControl('fixBStrat') !== false;
      return [
        { label: 'Elbow Bend (073346)', value: (state.acBend || 0).toFixed(1) + ' deg', note: state.acIsBent ? 'Bent triangle (>= 65 deg)' : 'Straight-arm spin', color: state.acIsBent ? P.emerald : P.coral },
        { label: 'Reach Ratio d_rel', value: (state.acDRel || 0).toFixed(3), note: 'Med 0.554 bent / 0.984 straight', color: P.amber },
        { label: 'Fix B ArmCoreset', value: fixB ? 'armsSolved=TRUE' : 'armsSolved=FALSE', note: fixB ? '5/5 mount_arms (reqBent <= 12)' : '8.1% < 10% starved', color: fixB ? P.emerald : P.coral },
        { label: 'Fix C Torso Gate', value: '720 deg', note: 'Spin 849..1268 vs calm <= 602.7', color: P.cyan }
      ];
    }
  });
})();

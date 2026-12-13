/* SHARK alpha/v2 Interactive Physics Explorer - Modules 7, 8, 9
 * Module 7: 2-Channel Elbow & Arm Recovery (BackgroundArms + Fix A)
 * Module 8: 5-Minute Non-Causal Hindsight (BackgroundReferenceEstimator)
 * Module 9: Rigid 3D Smooth Spine (M2c) & Downstream Order
 * Pure classic ASCII script: no ES modules, no fetch, no external URLs.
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

  function fmtSigned(v, dec) {
    if (!isFinite(v)) return '0.0';
    var d = isFinite(dec) ? dec : 1;
    return (v >= 0 ? '+' : '') + v.toFixed(d);
  }

  function drawMeterBar(ctx, x, y, w, h, frac, color, label, valText, threshFrac, threshLabel) {
    var f = M.clamp(isFinite(frac) ? frac : 0, 0, 1);
    ctx.save();
    ctx.font = '600 10.5px ' + FONT_SANS;
    ctx.fillStyle = P.text;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(label, x, y);

    ctx.font = '600 10.5px ' + FONT_MONO;
    ctx.fillStyle = color;
    ctx.textAlign = 'right';
    ctx.fillText(valText, x + w, y);

    var by = y + 15;
    var bh = Math.max(8, h - 15);
    D.roundRect(ctx, x, by, w, bh, 4);
    ctx.fillStyle = 'rgba(8, 13, 25, 0.82)';
    ctx.fill();
    ctx.strokeStyle = P.panelBorder;
    ctx.lineWidth = 1;
    ctx.stroke();

    if (f > 0.002) {
      D.roundRect(ctx, x + 1, by + 1, Math.max(3, (w - 2) * f), bh - 2, 3);
      ctx.fillStyle = D.alphaColor(color, 0.78);
      ctx.fill();
    }

    if (isFinite(threshFrac) && threshFrac > 0 && threshFrac < 1) {
      var tx = x + w * threshFrac;
      ctx.beginPath();
      ctx.moveTo(tx, by - 2);
      ctx.lineTo(tx, by + bh + 2);
      ctx.strokeStyle = P.white;
      ctx.lineWidth = 1.4;
      ctx.stroke();

      if (threshLabel) {
        ctx.font = '500 9.5px ' + FONT_MONO;
        ctx.fillStyle = P.muted;
        ctx.textAlign = threshFrac > 0.72 ? 'right' : 'left';
        ctx.textBaseline = 'top';
        ctx.fillText(threshLabel, threshFrac > 0.72 ? tx - 3 : tx + 3, by + bh + 2);
      }
    }
    ctx.restore();
  }

  function drawHorizGuide(ctx, ax, yVal, label, color) {
    if (!ax || yVal < ax.yMin || yVal > ax.yMax) return;
    var p = ax.plot;
    var yy = ax.ty(yVal);
    ctx.save();
    ctx.beginPath();
    ctx.rect(p.x, p.y, p.w, p.h);
    ctx.clip();
    ctx.beginPath();
    ctx.moveTo(p.x, yy);
    ctx.lineTo(p.x + p.w, yy);
    ctx.strokeStyle = D.alphaColor(color, 0.55);
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.stroke();
    ctx.setLineDash([]);
    if (label) {
      ctx.font = '500 9.5px ' + FONT_MONO;
      ctx.fillStyle = color;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'bottom';
      ctx.fillText(label, p.x + p.w - 4, yy - 2);
    }
    ctx.restore();
  }

  /* =========================================================================
   * MODULE 7: 2-Channel Elbow & Arm Recovery (BackgroundArms + Fix A)
   * ========================================================================= */

  function computeMod7Sandbox(api, t) {
    var bendDeg = Number(api.getControl('bendDeg'));
    if (!isFinite(bendDeg)) bendDeg = 88;
    var elevDeg = Number(api.getControl('elevDeg'));
    if (!isFinite(elevDeg)) elevDeg = 35;
    var mirageGuard = Boolean(api.getControl('mirageGuard'));
    var supineReset = Boolean(api.getControl('supineReset'));

    var armUpY = supineReset ? 0.1215 : Math.cos(M.deg2rad(elevDeg));
    var wUp = M.smoothstep(0.50, 0.85, armUpY);
    var storedOffsetDeg = -28.75;
    var appliedFixAOffsetDeg = wUp * storedOffsetDeg;
    var ribcageSwingDeg = supineReset ? -23.74 : (5.01 + (1 - wUp) * storedOffsetDeg);
    var fixAPostDeg = supineReset ? 5.01 : 0.0;

    // Channel 1: Raised forearm-sphere (MIN_RANGE_TILT = 22.0 deg, reach envelope)
    var ch1TiltRamp = M.clamp((elevDeg - 22.0) / 38.0, 0.25, 1.0);
    var ch1ReachRamp = M.clamp((bendDeg - 20.0) / 35.0, 0, 1);
    var ch1Info = (supineReset || elevDeg < 22.0)
      ? 0.0
      : M.clamp(ch1TiltRamp * (0.22 + 0.78 * ch1ReachRamp), 0, 1);

    // Channel 2: Meter-space bent-elbow plane
    // Linear ramp: ramp(45, 90, phi) * (1 - ramp(22, 45, tilt))
    var ch2BendRamp = M.clamp((bendDeg - 45.0) / 45.0, 0, 1);
    var ch2TiltRamp = M.clamp((elevDeg - 22.0) / 23.0, 0, 1);
    var ch2Gain = supineReset ? 0.0 : (ch2BendRamp * (1.0 - ch2TiltRamp));

    // Carrying angle beta(phi) = d_eff * sin(sign * 15 deg * max(0, 1 - phi/115))
    var carryDeg = 15.0 * Math.max(0, 1.0 - bendDeg / 115.0);
    var dEffM = 0.37;
    var betaCm = dEffM * Math.sin(M.deg2rad(carryDeg)) * 100.0;

    // Cold Ch1-only collinearity regimes (BackgroundArms.kt:1073-1151):
    // 1) Direct collinear curl/straight arm (bend < 35 deg): V_SCH25_SCL catches sch_g < 0.25 (|dpsi| < 10 deg).
    // 2) Opposite-sign shoulder protraction mirage (35 <= bend < 55 deg): global 2x2 cancels I_pd
    //    (sch_g >= 0.45) while 8-phase 8s block-Schur exposes per-bin collinearity (sch_blk < 0.095).
    // 3) Well-conditioned non-collinear geometry (bend >= 55 deg): sch_g >= 0.45 and sch_blk >= 0.095.
    var schGlobal;
    var schBlock;
    if (bendDeg < 35.0) {
      var uCol = M.clamp((bendDeg - 5.0) / 30.0, 0, 1);
      schGlobal = M.clamp(0.08 + 0.14 * uCol, 0.08, 0.22);
      schBlock = M.clamp(0.028 + 0.045 * uCol, 0.028, 0.073);
    } else if (bendDeg < 55.0) {
      var uMir = M.clamp((bendDeg - 35.0) / 20.0, 0, 1);
      schGlobal = M.clamp(0.47 + 0.15 * uMir, 0.47, 0.62);
      schBlock = M.clamp(0.048 + 0.038 * uMir, 0.048, 0.086);
    } else {
      var uOk = M.clamp((bendDeg - 55.0) / 65.0, 0, 1) * M.clamp((elevDeg - 22.0) / 53.0, 0.20, 1.0);
      schGlobal = M.clamp(0.58 + 0.34 * uOk, 0.55, 0.92);
      schBlock = M.clamp(0.115 + 0.48 * uOk, 0.115, 0.62);
    }

    var vSch25Triggered = !supineReset && schGlobal < 0.25;
    var mirageTriggered = !supineReset && schGlobal >= 0.45 && schBlock < 0.095;
    var mirageBlocked = mirageTriggered && mirageGuard;
    var effectiveCh1Scale = vSch25Triggered
      ? schGlobal
      : (mirageBlocked ? schBlock : 1.0);

    // Animated small protraction/sweep phase for visual motion
    var phase = Math.sin(t * (Math.PI * 2 / 6.0));
    return {
      bendDeg: bendDeg,
      elevDeg: elevDeg,
      mirageGuard: mirageGuard,
      supineReset: supineReset,
      armUpY: armUpY,
      wUp: wUp,
      storedOffsetDeg: storedOffsetDeg,
      appliedFixAOffsetDeg: appliedFixAOffsetDeg,
      ribcageSwingDeg: ribcageSwingDeg,
      fixAPostDeg: fixAPostDeg,
      ch1Info: ch1Info,
      ch2Gain: ch2Gain,
      carryDeg: carryDeg,
      betaCm: betaCm,
      schGlobal: schGlobal,
      schBlock: schBlock,
      vSch25Triggered: vSch25Triggered,
      mirageTriggered: mirageTriggered,
      mirageBlocked: mirageBlocked,
      effectiveCh1Scale: effectiveCh1Scale,
      phase: phase
    };
  }

  function drawFixACurvePlot(ctx, box, armUpYCur, wUpCur, labelNote) {
    var ax = D.axes(ctx, box, {
      xMin: -0.35,
      xMax: 1.0,
      yMin: -0.08,
      yMax: 1.12,
      xTicks: 5,
      yTicks: 3,
      padLeft: 38,
      padRight: 10,
      padTop: 12,
      padBottom: 24,
      xLabel: 'signed armUpY (cos tilt)',
      yLabel: 'wUp',
      fmtX: function (v) { return v.toFixed(2); },
      fmtY: function (v) { return v.toFixed(1); }
    });

    D.drawSpanV(ctx, ax, -0.35, 0.50, 'Supine/Overhead: 0.0', P.coral, { alpha: 0.10, yOffset: 4 });
    D.drawSpanV(ctx, ax, 0.50, 0.85, 'Ramp', P.amber, { alpha: 0.12, yOffset: 4 });
    D.drawSpanV(ctx, ax, 0.85, 1.0, 'Stand', P.emerald, { alpha: 0.12, yOffset: 4 });

    var xs = [];
    var ys = [];
    for (var i = 0; i <= 90; i++) {
      var x = -0.35 + (1.35 * i) / 90;
      xs.push(x);
      ys.push(M.smoothstep(0.50, 0.85, x));
    }
    D.plotCurve(ctx, ax, xs, ys, { color: P.emerald, width: 2.4, fillAlpha: 0.12 });

    var cx = ax.tx(M.clamp(armUpYCur, -0.35, 1.0));
    var cy = ax.ty(M.clamp(wUpCur, 0, 1));
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, 5.5, 0, Math.PI * 2);
    ctx.fillStyle = P.cyan;
    ctx.fill();
    ctx.strokeStyle = P.white;
    ctx.lineWidth = 1.6;
    ctx.stroke();

    if (labelNote) {
      D.drawBadge(ctx, ax.plot.x + ax.plot.w - 4, ax.plot.y + ax.plot.h - 22, labelNote, P.cyan, 'right');
    }
    ctx.restore();
  }

  function drawSupineTopDown(ctx, box, lUnattErr, lFixErr, rUnattErr, rFixErr, isPostReset, armUpYL) {
    var cx = box.x + box.w * 0.5;
    var cy = box.y + box.h * 0.45;
    var scale = Math.min(box.w * 0.27, box.h * 0.34);

    ctx.save();
    // Bed / mat outline
    D.roundRect(ctx, cx - scale * 1.45, cy - scale * 1.15, scale * 2.9, scale * 2.25, 10);
    ctx.fillStyle = 'rgba(15, 23, 42, 0.65)';
    ctx.fill();
    ctx.strokeStyle = D.alphaColor(P.panelBorder, 0.9);
    ctx.lineWidth = 1.2;
    ctx.stroke();

    // Torso (head, chest, pelvis) lying flat on back (top-down view)
    var headY = cy - scale * 0.72;
    var shY = cy - scale * 0.32;
    var hipY = cy + scale * 0.55;
    var shHalf = scale * 0.46;

    // Torso silhouette
    D.roundRect(ctx, cx - shHalf * 0.82, shY - 6, shHalf * 1.64, hipY - shY + 18, 12);
    ctx.fillStyle = 'rgba(56, 189, 248, 0.12)';
    ctx.fill();
    ctx.strokeStyle = D.alphaColor(P.cyan, 0.55);
    ctx.lineWidth = 1.6;
    ctx.stroke();

    // Head circle
    ctx.beginPath();
    ctx.arc(cx, headY, scale * 0.22, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(56, 189, 248, 0.18)';
    ctx.fill();
    ctx.strokeStyle = P.cyan;
    ctx.lineWidth = 1.6;
    ctx.stroke();

    ctx.font = '600 9.5px ' + FONT_MONO;
    ctx.fillStyle = P.muted;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('SUPINE TORSO', cx, cy + scale * 0.12);
    ctx.fillText('HEAD', cx, headY);

    // Shoulders
    var lShX = cx - shHalf;
    var rShX = cx + shHalf;
    var armLen = scale * 0.85;
    var foreLen = scale * 0.65;

    // Left arm baseline rests along body (-Y is toward head, +Y is toward feet)
    // Unattenuated swings inward (+X toward ribcage) by |lUnattErr| after reset
    var lSwingUnatt = isPostReset ? M.deg2rad(-lUnattErr) : M.deg2rad(16);
    var lSwingFix = isPostReset ? M.deg2rad(-lFixErr) : M.deg2rad(16);
    var rSwingUnatt = isPostReset ? M.deg2rad(-23.3) : M.deg2rad(-14);
    var rSwingFix = isPostReset ? M.deg2rad(-4.5) : M.deg2rad(-14);

    // Unattenuated ghost arms (coral dashed)
    ctx.setLineDash([4, 3]);
    var luElX = lShX + Math.sin(lSwingUnatt) * armLen;
    var luElY = shY + Math.cos(lSwingUnatt) * armLen;
    var luHdX = luElX + Math.sin(lSwingUnatt + 0.15) * foreLen;
    var luHdY = luElY + Math.cos(lSwingUnatt + 0.15) * foreLen;
    D.drawStickLimb(ctx, lShX, shY, luElX, luElY, P.coral, 4, P.coral);
    D.drawStickLimb(ctx, luElX, luElY, luHdX, luHdY, D.alphaColor(P.coral, 0.75), 3, P.coral);

    var ruElX = rShX + Math.sin(rSwingUnatt) * armLen;
    var ruElY = shY + Math.cos(rSwingUnatt) * armLen;
    D.drawStickLimb(ctx, rShX, shY, ruElX, ruElY, D.alphaColor(P.coral, 0.7), 3.5, P.coral);
    ctx.setLineDash([]);

    // Fix A solid arms (emerald)
    var lfElX = lShX + Math.sin(lSwingFix) * armLen;
    var lfElY = shY + Math.cos(lSwingFix) * armLen;
    var lfHdX = lfElX + Math.sin(lSwingFix - 0.12) * foreLen;
    var lfHdY = lfElY + Math.cos(lSwingFix - 0.12) * foreLen;
    D.drawStickLimb(ctx, lShX, shY, lfElX, lfElY, P.emerald, 5, P.white);
    D.drawStickLimb(ctx, lfElX, lfElY, lfHdX, lfHdY, P.cyan, 4, P.cyan);

    var rfElX = rShX + Math.sin(rSwingFix) * armLen;
    var rfElY = shY + Math.cos(rSwingFix) * armLen;
    var rfHdX = rfElX + Math.sin(rSwingFix + 0.1) * foreLen;
    var rfHdY = rfElY + Math.cos(rSwingFix + 0.1) * foreLen;
    D.drawStickLimb(ctx, rShX, shY, rfElX, rfElY, P.emerald, 5, P.white);
    D.drawStickLimb(ctx, rfElX, rfElY, rfHdX, rfHdY, P.cyan, 4, P.cyan);

    // Callout arrow showing ribcage swing when post-reset
    if (isPostReset) {
      D.drawArrow(ctx, lfElX - 2, lfElY, luElX - 4, luElY, P.coral, 1.8, 7);
      D.drawBadge(ctx, box.x + 6, box.y + box.h - 22, 'Unatt: ' + fmtSigned(lUnattErr, 2) + ' deg (ribcage!)', P.coral, 'left');
      D.drawBadge(ctx, box.x + box.w - 6, box.y + box.h - 22, 'Fix A: ' + fmtSigned(lFixErr, 2) + ' deg', P.emerald, 'right');
    } else {
      D.drawBadge(ctx, box.x + 6, box.y + box.h - 22, 'Pre-reset supine (armUpY=' + armUpYL.toFixed(2) + ')', P.amber, 'left');
    }

    D.drawLegend(ctx, box.x + 6, box.y + 2, [
      { label: 'Fix A (wUp=0)', color: P.emerald },
      { label: 'Unattenuated', color: P.coral, dash: [4, 3] }
    ], { maxW: box.w - 12, fontSize: 10 });
    ctx.restore();
  }

  function drawArmTriangleDiagram(ctx, box, tiltDeg, bendDeg, dEhCm, showMirageNote, mirageBlocked, phase) {
    var cx = box.x + box.w * 0.42;
    var sy = box.y + box.h * 0.28;
    var pxPerCm = Math.min(box.w * 0.0085, box.h * 0.0082);
    var lUaPx = 28.0 * pxPerCm;
    var dEhPx = (isFinite(dEhCm) ? dEhCm : 38.0) * pxPerCm;

    // Upper arm hangs down at tiltDeg from vertical (+Y downward)
    var tiltRad = M.deg2rad(M.clamp(tiltDeg, 0, 125));
    var bendRad = M.deg2rad(M.clamp(bendDeg, 0, 150));
    var protShiftPx = showMirageNote ? (phase * 7.5) : 0;

    var shX = cx + protShiftPx;
    var shY = sy;
    var elX = shX + Math.sin(tiltRad) * lUaPx;
    var elY = shY + Math.cos(tiltRad) * lUaPx;

    // Forearm bends forward/upward by bendRad relative to upper-arm extension
    var faAng = tiltRad + bendRad;
    var hdX = elX + Math.sin(faAng) * dEhPx;
    var hdY = elY + Math.cos(faAng) * dEhPx;

    // Mirror root reflection of elbow across shoulder->hand chord
    var dxSH = hdX - shX;
    var dySH = hdY - shY;
    var lenSH = Math.hypot(dxSH, dySH);
    var mirElX = elX;
    var mirElY = elY;
    if (lenSH > 4) {
      var ux = dxSH / lenSH;
      var uy = dySH / lenSH;
      var proj = (elX - shX) * ux + (elY - shY) * uy;
      var footX = shX + proj * ux;
      var footY = shY + proj * uy;
      mirElX = 2 * footX - elX;
      mirElY = 2 * footY - elY;
    }

    ctx.save();
    // Subtle torso post
    ctx.strokeStyle = D.alphaColor(P.muted, 0.35);
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(cx, shY - 26);
    ctx.lineTo(cx, shY + lUaPx * 1.45);
    ctx.stroke();

    // Forearm sphere circle centered at hand controller (radius = d_eff)
    ctx.beginPath();
    ctx.arc(hdX, hdY, dEhPx, 0, Math.PI * 2);
    ctx.strokeStyle = D.alphaColor(P.violet, 0.42);
    ctx.lineWidth = 1.3;
    ctx.setLineDash([5, 4]);
    ctx.stroke();
    ctx.setLineDash([]);

    // Shaded shoulder-elbow-hand observability triangle
    var isBent = bendDeg >= 45;
    ctx.beginPath();
    ctx.moveTo(shX, shY);
    ctx.lineTo(elX, elY);
    ctx.lineTo(hdX, hdY);
    ctx.closePath();
    ctx.fillStyle = isBent ? D.alphaColor(P.emerald, 0.14) : D.alphaColor(P.coral, 0.14);
    ctx.fill();

    // Mirror root ghost (when bent enough to separate)
    if (bendDeg > 20 && lenSH > 10) {
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = D.alphaColor(P.amber, 0.55);
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(shX, shY);
      ctx.lineTo(mirElX, mirElY);
      ctx.lineTo(hdX, hdY);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.arc(mirElX, mirElY, 4, 0, Math.PI * 2);
      ctx.fillStyle = P.amber;
      ctx.fill();
    }

    // Upper arm + forearm limbs
    D.drawStickLimb(ctx, shX, shY, elX, elY, P.cyan, 5.5, P.white);
    D.drawStickLimb(ctx, elX, elY, hdX, hdY, isBent ? P.emerald : P.coral, 4.5, P.white);

    // Hand 6-DoF controller glow ring
    ctx.beginPath();
    ctx.arc(hdX, hdY, 7, 0, Math.PI * 2);
    ctx.fillStyle = D.alphaColor(P.violet, 0.32);
    ctx.fill();
    ctx.strokeStyle = P.violet;
    ctx.lineWidth = 1.8;
    ctx.stroke();

    // Clean labels (offset p_el strictly outside elbow apex along outward angle bisector)
    ctx.font = '600 10px ' + FONT_MONO;
    ctx.fillStyle = P.text;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText('p_sh', shX - 10, shY);

    var u1x = shX - elX;
    var u1y = shY - elY;
    var l1 = Math.hypot(u1x, u1y) || 1;
    u1x /= l1; u1y /= l1;
    var u2x = hdX - elX;
    var u2y = hdY - elY;
    var l2 = Math.hypot(u2x, u2y) || 1;
    u2x /= l2; u2y /= l2;
    var outX = -(u1x + u2x);
    var outY = -(u1y + u2y);
    var outL = Math.hypot(outX, outY);
    if (outL < 0.25) {
      outX = -u1y;
      outY = u1x;
      outL = Math.hypot(outX, outY) || 1;
    }
    outX /= outL; outY /= outL;
    var pelText = 'p_el (' + bendDeg.toFixed(0) + ' deg)';
    var pelX = M.clamp(elX + outX * 15, box.x + 48, box.x + box.w - 48);
    var pelY = M.clamp(elY + outY * 15, box.y + 24, box.y + box.h - 32);
    ctx.fillStyle = P.cyan;
    ctx.textAlign = outX > 0.2 ? 'left' : (outX < -0.2 ? 'right' : 'center');
    ctx.fillText(pelText, pelX, pelY);

    ctx.fillStyle = P.violet;
    ctx.textAlign = hdX >= elX ? 'left' : 'right';
    ctx.fillText('6-DoF Hand', hdX + (hdX >= elX ? 11 : -11), hdY - 8);

    // Status badges at top & bottom of panel
    D.drawLegend(ctx, box.x + 6, box.y + 2, [
      { label: 'Forearm d_eh=' + dEhCm.toFixed(1) + ' cm', color: P.violet, dash: [4, 3] },
      { label: 'Mirror Root', color: P.amber, dash: [3, 3] }
    ], { maxW: box.w - 12, fontSize: 9.8 });

    var statusText;
    var statusColor;
    if (showMirageNote === 'vsch25') {
      statusText = 'V_SCH25_SCL: sch_g < 0.25 (Ch1 scaled)';
      statusColor = P.amber;
    } else if (showMirageNote) {
      statusText = mirageBlocked
        ? 'V2_MIRAGE CAUGHT: sch_blk < 0.095 (scaled)'
        : 'PROTRACTION MIRAGE: global 2x2 fooled!';
      statusColor = mirageBlocked ? P.emerald : P.coral;
    } else if (isBent) {
      statusText = 'BENT TRIANGLE: Strong Ch1 + Ch2 Plane';
      statusColor = P.emerald;
    } else {
      statusText = 'COLLINEAR BLIND ZONE: O(dtheta^2)';
      statusColor = P.coral;
    }
    D.drawBadge(ctx, box.x + box.w * 0.5, box.y + box.h - 22, statusText, statusColor, 'center');
    ctx.restore();
  }

  E.registerDemo({
    id: 7,
    slug: 'mod-7',
    shortTitle: 'Elbow Channels & Lying',
    title: '7. 2-Channel Elbow & Arm Recovery (BackgroundArms + Fix A)',
    subtitle: 'Forearm-sphere Ch1, bent-elbow plane Ch2, V2_MIRAGE block-Schur guard & supine resetYaw Fix A',
    badge: 'Arms',
    hasRealCapture: true,
    hasSandbox: true,
    defaultMode: 'real',
    autoPlay: true,
    durationSec: function (mode, state, api) {
      if (mode === 'sandbox') return 12.0;
      var view = api ? api.getControl('datasetView') : 'lying';
      return view === 'elbow' ? 22.0 : 14.0;
    },
    controls: [
      {
        id: 'datasetView',
        type: 'select',
        label: 'Dataset View',
        modes: ['real'],
        default: 'lying',
        options: [
          { value: 'lying', label: 'Supine resetYaw (100657)' },
          { value: 'elbow', label: 'Elbow Channels (073346)' }
        ]
      },
      {
        id: 'bendDeg',
        type: 'slider',
        label: 'Elbow Bend Angle',
        modes: ['sandbox'],
        min: 5,
        max: 140,
        step: 1,
        default: 88,
        unit: 'deg'
      },
      {
        id: 'elevDeg',
        type: 'slider',
        label: 'Arm Elevation (Tilt)',
        modes: ['sandbox'],
        min: 0,
        max: 90,
        step: 1,
        default: 35,
        unit: 'deg'
      },
      {
        id: 'mirageGuard',
        type: 'toggle',
        label: 'V2_MIRAGE Block-Schur Guard',
        modes: ['sandbox'],
        default: true,
        onLabel: 'ON (sch_blk)',
        offLabel: 'OFF (2x2 only)'
      },
      {
        id: 'supineReset',
        type: 'toggle',
        label: 'Supine Horizontal Reset',
        modes: ['sandbox'],
        default: false,
        onLabel: 'Supine (0.12)',
        offLabel: 'Upright'
      }
    ],
    explainer: {
      physics: [
        'Upper arms carry a single 6-DoF IMU with no forearm tracker, so BackgroundArms fuses two complementary geometric channels inside a 180-cell (2 deg) circular S1 Forward-Backward HMM using 6-DoF VR hand controllers: Channel 1 (raised-arm forearm-sphere distance for tilt >= 22 deg, invariant to wrist pronation to 0.64/0.26 mm RMS by Pythagoras) and Channel 2 (meter-space bent-elbow plane with linearly shrinking Morrey-Chao carrying angle, calibrated strictly from pure-Ch1 bins at sigma <= 8.0 deg). Standard publication requires G8 (sigma <= 10.0 deg); tight non-collinear Ch1-only windows (plane == 0, sch_g >= 0.45, sch_blk >= 0.095, medErr <= 0.025 m) may publish via the G8_NC rescue gate (sigma <= 13.0 deg).',
        'Two nested collinearity guards protect cold Ch1-only arms: V_SCH25_SCL scales Ch1 log-likelihoods by sch_g when global 2x2 Fisher Schur sch_g < 0.25 and |dpsi| < 10 deg (blocking single-axis flat bicep-curl dips while preserving genuine cold rescues). When opposite-sign shoulder protraction across bins cancels global I_pd so sch_g >= 0.45 while every bin remains collinear, V2_MIRAGE runs an exact 8-phase staggered 8 s block-Schur check (sch_blk < 0.095) to catch the mirage and scale down Ch1 likelihoods.',
        'When resetting yaw while lying supine (100657), applying standing I-pose yawResetOffsetRad (-28.75 L / +23.27 deg R) around world +Y swings horizontal upper arms (-23.74 deg) straight into the ribcage. Fix A weights only yawResetOffsetRad by smoothstep(0.50, 0.85, armUpY), landing cleanly at +5.01 deg while preserving exact 0.000000 deg standing parity.'
      ],
      whatToWatch: [
        'In Real Capture (Supine 100657), watch the 26.103 s triple-tap: armUpY = 0.1215 L / 0.2144 R holds wUp = 0.0, preventing the -23.74 deg coral ribcage swing.',
        'Switch Dataset View to Elbow Channels (073346) to contrast bent sweeps (4..12 s, bend <= 138.6 deg) against the straight-arm spin blind zone (12..24 s, bend >= 5.6 deg) at constant d_eh = 40.93 cm.',
        'In Interactive Sandbox, drop Elbow Bend below 50 deg and toggle V2_MIRAGE Block-Schur Guard OFF vs ON to see global sch_g >= 0.45 fail while sch_blk < 0.095 catches the protraction mirage.'
      ],
      codeRefs: [
        'BackgroundArms.kt:54-79, 926-1161',
        'ArmHeading.kt:18-278',
        'ArmAcquisitionGuard.kt:48-154',
        'ShoulderMount.kt:23-302',
        'TrackerResetsHandler.kt:874-903'
      ],
      links: [
        { label: 'Ch 4: Background Reference & Arms', href: '../design/04_background_reference_and_arms.md' },
        { label: 'Ch 5: Actuator & Spine Output', href: '../design/05_actuator_spine_and_skeleton_output.md' },
        { label: 'Human Physics Guide', href: '../HUMAN_PHYSICS_GUIDE.md' }
      ]
    },
    init: function () {
      return { lastT: 0 };
    },
    onReset: function (state) {
      state.lastT = 0;
    },
    onControlChange: function (id, val, state, api) {
      if (id === 'datasetView') {
        api.setTime(0);
      }
    },
    render: function (ctx, w, h, t, dt, state, api) {
      D.clear(ctx, w, h);
      state.lastT = t;
      var pad = 10;
      var gap = 10;
      var mode = api.getMode();

      if (mode === 'real') {
        var root = (api.signals && api.signals.elbow_channels_and_lying) || {};
        var view = api.getControl('datasetView') || 'lying';

        if (view === 'lying') {
          var lr = root.lying_reset;
          if (!lr || !lr.t_s) {
            D.panel(ctx, pad, pad, w - pad * 2, h - pad * 2, 'Supine resetYaw (100657)', 'Signal data unavailable');
            return;
          }
          var tCur = lr.t0_s + M.clamp(t, 0, lr.t1_s - lr.t0_s);
          var lUp = M.sampleSeries(lr.t_s, lr.l_arm_up_y, tCur);
          var rUp = M.sampleSeries(lr.t_s, lr.r_arm_up_y, tCur);
          var lW = M.sampleSeries(lr.t_s, lr.l_w_up, tCur);
          var lUn = M.sampleSeries(lr.t_s, lr.l_ua_unatt_err_deg, tCur);
          var lFx = M.sampleSeries(lr.t_s, lr.l_ua_fix_a_err_deg, tCur);
          var rUn = M.sampleSeries(lr.t_s, lr.r_ua_unatt_err_deg, tCur);
          var rFx = M.sampleSeries(lr.t_s, lr.r_ua_fix_a_err_deg, tCur);
          var resetT = (lr.markers && lr.markers.reset_t_s) || 26.103;
          var isPost = tCur >= resetT;

          var leftW = Math.round((w - pad * 2 - gap) * 0.40);
          var rightW = w - pad * 2 - gap - leftW;
          var topLeftH = Math.round((h - pad * 2 - gap) * 0.62);
          var botLeftH = h - pad * 2 - gap - topLeftH;

          var bTL = D.panel(ctx, pad, pad, leftW, topLeftH, 'Supine Torso & Arms (100657)', 't = ' + tCur.toFixed(2) + ' s');
          drawSupineTopDown(ctx, bTL, lUn, lFx, rUn, rFx, isPost, lUp);

          var bBL = D.panel(ctx, pad, pad + topLeftH + gap, leftW, botLeftH, 'Fix A smoothstep(0.50, 0.85, armUpY)', 'wUp = ' + lW.toFixed(2));
          drawFixACurvePlot(ctx, bBL, lUp, lW, 'L=' + lUp.toFixed(3) + ' -> w=0');

          var topRightH = Math.round((h - pad * 2 - gap) * 0.58);
          var botRightH = h - pad * 2 - gap - topRightH;
          var rx = pad + leftW + gap;

          var bTR = D.panel(ctx, rx, pad, rightW, topRightH, 'L_UA Heading Error Across resetYaw() (100657)', '-23.74 vs +5.01 deg');
          D.drawLegend(ctx, bTR.x + 48, bTR.y + 1, [
            { label: 'Unattenuated (-23.74 deg)', color: P.coral, dash: [5, 3] },
            { label: 'alpha/v2 Fix A (+5.01 deg)', color: P.emerald }
          ], { maxW: bTR.w - 54, fontSize: 10 });
          var axErr = D.axes(ctx, bTR, {
            xMin: lr.t0_s, xMax: lr.t1_s, yMin: -35, yMax: 75,
            xTicks: 7, yTicks: 5, yZeroLine: true,
            padTop: 22, padBottom: 28, padLeft: 46, padRight: 12,
            xLabel: 'Capture time (s)', yLabel: 'L_UA error (deg)'
          });
          D.drawMarkerV(ctx, axErr, resetT, 'resetYaw @ 26.10s', P.amber, { yOffset: 24 });
          D.plotCurve(ctx, axErr, lr.t_s, lr.l_ua_unatt_err_deg, { color: P.coral, width: 2.1, dash: [5, 3] });
          D.plotCurve(ctx, axErr, lr.t_s, lr.l_ua_fix_a_err_deg, { color: P.emerald, width: 2.4 });
          D.drawPlayhead(ctx, axErr, tCur, tCur.toFixed(2) + 's', P.cyan);

          var bBR = D.panel(ctx, rx, pad + topRightH + gap, rightW, botRightH, 'Signed armUpY & Fix A Attenuation Weight', 'L=0.122 R=0.214 @ reset');
          D.drawLegend(ctx, bBR.x + 48, bBR.y + 1, [
            { label: 'L armUpY', color: P.cyan },
            { label: 'R armUpY', color: P.violet },
            { label: 'wUp (0.00)', color: P.emerald }
          ], { maxW: bBR.w - 54, fontSize: 10 });
          var axUp = D.axes(ctx, bBR, {
            xMin: lr.t0_s, xMax: lr.t1_s, yMin: -0.45, yMax: 1.05,
            xTicks: 7, yTicks: 3, yZeroLine: true,
            padTop: 22, padBottom: 26, padLeft: 46, padRight: 12,
            xLabel: 'Capture time (s)', yLabel: 'cos(tilt) / wUp',
            fmtY: function (v) { return v.toFixed(1); }
          });
          // Shade [0.50, 0.85] ramp band horizontally
          ctx.save();
          ctx.fillStyle = D.alphaColor(P.amber, 0.12);
          ctx.fillRect(axUp.plot.x, axUp.ty(0.85), axUp.plot.w, axUp.ty(0.50) - axUp.ty(0.85));
          ctx.restore();
          drawHorizGuide(ctx, axUp, 0.50, 'ramp 0.50..0.85', P.amber);
          D.drawMarkerV(ctx, axUp, resetT, null, P.amber);
          D.plotCurve(ctx, axUp, lr.t_s, lr.l_arm_up_y, { color: P.cyan, width: 2 });
          D.plotCurve(ctx, axUp, lr.t_s, lr.r_arm_up_y, { color: P.violet, width: 1.8 });
          D.plotCurve(ctx, axUp, lr.t_s, lr.l_w_up, { color: P.emerald, width: 2.2 });
          D.drawPlayhead(ctx, axUp, tCur, null, P.cyan);
        } else {
          // Real Capture: Elbow Channels (073346)
          var ec = root.elbow_channels;
          if (!ec || !ec.t_s) {
            D.panel(ctx, pad, pad, w - pad * 2, h - pad * 2, 'Elbow Channels (073346)', 'Signal data unavailable');
            return;
          }
          var tE = ec.t0_s + M.clamp(t, 0, ec.t1_s - ec.t0_s);
          var bendNow = M.sampleSeries(ec.t_s, ec.elbow_bend_deg, tE);
          var tiltNow = M.sampleSeries(ec.t_s, ec.ua_tilt_deg, tE);
          var dehNow = M.sampleSeries(ec.t_s, ec.d_eh_cm, tE);
          var dshNow = M.sampleSeries(ec.t_s, ec.d_sh_h_cm, tE);

          var lW = Math.round((w - pad * 2 - gap) * 0.38);
          var rW = w - pad * 2 - gap - lW;

          var bL = D.panel(ctx, pad, pad, lW, h - pad * 2, 'Right Arm Geometry (073346 R_UA)', 't = ' + tE.toFixed(2) + ' s');
          drawArmTriangleDiagram(ctx, bL, tiltNow, bendNow, dehNow, false, true, 0);

          var hT = Math.round((h - pad * 2 - gap) * 0.54);
          var hB = h - pad * 2 - gap - hT;
          var rx2 = pad + lW + gap;

          var bT = D.panel(ctx, rx2, pad, rW, hT, 'Elbow Flexion vs Upper-Arm Tilt (073346)', 'Bent <=138.6 | Spin >=5.6 deg');
          D.drawLegend(ctx, bT.x + 48, bT.y + 1, [
            { label: 'Elbow Bend (deg)', color: P.cyan },
            { label: 'Upper-Arm Tilt (deg)', color: P.amber, dash: [4, 3] }
          ], { maxW: bT.w - 54, fontSize: 10 });
          var axB = D.axes(ctx, bT, {
            xMin: ec.t0_s, xMax: ec.t1_s, yMin: 0, yMax: 155,
            xTicks: 6, yTicks: 5,
            padTop: 22, padBottom: 28, padLeft: 46, padRight: 12,
            xLabel: 'Capture time (s)', yLabel: 'Angle (deg)'
          });
          D.drawSpanV(ctx, axB, 4, 12, 'Bent Sweeps (Ch2 Strong)', P.emerald, { alpha: 0.11, yOffset: 16 });
          D.drawSpanV(ctx, axB, 12, 24, 'Straight Spin (Blind Zone)', P.coral, { alpha: 0.11, yOffset: 16 });
          drawHorizGuide(ctx, axB, 45, 'Ch2 bend > 45 deg', P.emerald);
          D.plotCurve(ctx, axB, ec.t_s, ec.ua_tilt_deg, { color: P.amber, width: 1.8, dash: [4, 3] });
          D.plotCurve(ctx, axB, ec.t_s, ec.elbow_bend_deg, { color: P.cyan, width: 2.3 });
          D.drawPlayhead(ctx, axB, tE, tE.toFixed(1) + 's', P.white);

          var bB = D.panel(ctx, rx2, pad + hT + gap, rW, hB, 'Pythagorean Forearm d_eh vs Reach d_sh_h', 'median d_eh = 40.93 cm');
          D.drawLegend(ctx, bB.x + 48, bB.y + 1, [
            { label: 'd_eh Elbow-Hand (cm)', color: P.emerald },
            { label: 'd_sh_h Shoulder-Hand (cm)', color: P.violet }
          ], { maxW: bB.w - 54, fontSize: 10 });
          var axD = D.axes(ctx, bB, {
            xMin: ec.t0_s, xMax: ec.t1_s, yMin: 20, yMax: 80,
            xTicks: 6, yTicks: 4,
            padTop: 22, padBottom: 26, padLeft: 46, padRight: 12,
            xLabel: 'Capture time (s)', yLabel: 'Distance (cm)'
          });
          D.drawSpanV(ctx, axD, 4, 12, null, P.emerald, { alpha: 0.07 });
          D.drawSpanV(ctx, axD, 12, 24, null, P.coral, { alpha: 0.07 });
          drawHorizGuide(ctx, axD, 40.93, null, P.emerald);
          D.plotCurve(ctx, axD, ec.t_s, ec.d_sh_h_cm, { color: P.violet, width: 2.0 });
          D.plotCurve(ctx, axD, ec.t_s, ec.d_eh_cm, { color: P.emerald, width: 2.4 });
          D.drawBadge(ctx, axD.plot.x + axD.plot.w - 6, axD.plot.y + axD.plot.h - 21, 'd_eh median: 40.93 cm', P.emerald, 'right');
          D.drawPlayhead(ctx, axD, tE, dshNow.toFixed(1) + 'cm', P.cyan);
        }
        return;
      }

      // Interactive Sandbox mode (Module 7)
      var sb = computeMod7Sandbox(api, t);
      var sLeftW = Math.round((w - pad * 2 - gap) * 0.43);
      var sRightW = w - pad * 2 - gap - sLeftW;

      var sBL = D.panel(
        ctx, pad, pad, sLeftW, h - pad * 2,
        sb.supineReset ? 'Supine Horizontal resetYaw()' : '2-Channel Arm & Forearm Sphere',
        sb.supineReset ? 'armUpY = 0.12 -> wUp = 0.0' : ('bend=' + sb.bendDeg.toFixed(0) + ' tilt=' + sb.elevDeg.toFixed(0) + ' deg')
      );

      if (sb.supineReset) {
        drawSupineTopDown(ctx, sBL, -23.74, 5.01, 49.45, 26.18, true, sb.armUpY);
      } else {
        var diagMode = sb.vSch25Triggered ? 'vsch25' : sb.mirageTriggered;
        drawArmTriangleDiagram(ctx, sBL, sb.elevDeg, sb.bendDeg, 37.0, diagMode, sb.mirageBlocked, sb.phase);
      }

      var sTopH = Math.round((h - pad * 2 - gap) * 0.54);
      var sBotH = h - pad * 2 - gap - sTopH;
      var srx = pad + sLeftW + gap;

      var topStatusSub = sb.supineReset
        ? 'SUPINE FIX A (wUp = 0)'
        : (sb.vSch25Triggered
          ? 'V_SCH25_SCL ACTIVE'
          : (sb.mirageTriggered ? (sb.mirageBlocked ? 'MIRAGE BLOCKED' : 'MIRAGE EXPOSED') : 'NON-COLLINEAR OK'));

      var sBT = D.panel(
        ctx, srx, pad, sRightW, sTopH,
        'Ch1 / Ch2 & Schur Guards (V_SCH25_SCL + V2_MIRAGE)',
        topStatusSub
      );

      var mx = sBT.x + 6;
      var mw = sBT.w - 12;
      var rowStep = Math.floor((sBT.h - 26) / 4);
      var ry = sBT.y + 2;

      drawMeterBar(ctx, mx, ry, mw, 26, sb.ch1Info, P.cyan,
        'Ch1 Forearm-Sphere Info (tilt >= 22 deg)',
        (sb.ch1Info * 100).toFixed(0) + '% (scale=' + sb.effectiveCh1Scale.toFixed(2) + ')',
        null, null);
      ry += rowStep;

      drawMeterBar(ctx, mx, ry, mw, 26, sb.ch2Gain, P.emerald,
        'Ch2 Bent-Elbow Plane Gain (beta=' + sb.betaCm.toFixed(1) + ' cm)',
        (sb.ch2Gain * 100).toFixed(0) + '%',
        null, null);
      ry += rowStep;

      drawMeterBar(ctx, mx, ry, mw, 26, sb.schGlobal,
        sb.vSch25Triggered ? P.amber : (sb.mirageTriggered ? P.amber : P.violet),
        'Global 2x2 Schur (V_SCH25 <0.25 | Mirage >=0.45)',
        sb.schGlobal.toFixed(3) + (sb.schGlobal < 0.25 ? ' < 0.25!' : (sb.schGlobal >= 0.45 ? ' >= 0.45' : '')),
        sb.vSch25Triggered ? 0.25 : 0.45, sb.vSch25Triggered ? '0.25' : '0.45');
      ry += rowStep;

      drawMeterBar(ctx, mx, ry, mw, 26, M.clamp(sb.schBlock / 0.50, 0, 1),
        sb.schBlock < 0.095 ? (sb.mirageGuard || sb.vSch25Triggered ? P.emerald : P.coral) : P.emerald,
        'V2_MIRAGE 8-Phase 8s Block-Schur (sch_blk)',
        sb.schBlock.toFixed(3) + (sb.schBlock < 0.095 ? ' < 0.095!' : ' >= 0.095'),
        0.095 / 0.50, '0.095');

      var bannerMsg = sb.supineReset
        ? 'Supine lying: Fix A holds wUp = 0.00 (no ribcage swing)'
        : (sb.vSch25Triggered
          ? 'V_SCH25_SCL: sch_g < 0.25 (|dpsi| < 10 deg) -> scales Ch1 LL by ' + sb.schGlobal.toFixed(2)
          : (sb.mirageTriggered
            ? (sb.mirageGuard
              ? 'V2_MIRAGE catches protraction mirage -> scales Ch1 LL by ' + sb.schBlock.toFixed(3)
              : 'WARNING: Global 2x2 sch_g >= 0.45 passes collinear mirage unguarded!')
            : (sb.ch2Gain > 0.01
              ? 'Well-conditioned: G8 (<= 10.0 deg) & Ch2 plane (sig_cal <= 8.0 deg)'
              : 'Ch1-only: G8 (<= 10.0 deg) / G8_NC rescue (<= 13.0 deg, plane == 0)')));
      var bannerCol = sb.vSch25Triggered
        ? P.amber
        : (sb.mirageTriggered ? (sb.mirageGuard ? P.emerald : P.coral) : P.cyan);
      D.drawBadge(ctx, sBT.x + sBT.w * 0.5, sBT.y + sBT.h - 20, bannerMsg, bannerCol, 'center');

      var sBB = D.panel(
        ctx, srx, pad + sTopH + gap, sRightW, sBotH,
        'Fix A Curve: smoothstep(0.50, 0.85, armUpY)',
        'applied offset = ' + fmtSigned(sb.appliedFixAOffsetDeg, 2) + ' deg'
      );
      drawFixACurvePlot(ctx, sBB, sb.armUpY, sb.wUp,
        'armUpY=' + sb.armUpY.toFixed(2) + ' wUp=' + sb.wUp.toFixed(2));
    },
    getDynamicCard: function (state, api) {
      var mode = api.getMode();
      if (mode === 'real') {
        var view = api.getControl('datasetView') || 'lying';
        if (view === 'lying') {
          return {
            title: 'Supine Lying resetYaw() Fix A (100657)',
            subtitle: 'TrackerResetsHandler.kt:874-903 | triple-tap @ 26.103 s',
            badge: 'REAL CAPTURE',
            accent: P.emerald,
            summary: 'Standing I-pose yawResetOffsetRad (-28.75 L / +23.27 deg R) applied around world +Y swings supine horizontal arms straight into the ribcage. Signed armUpY = +0.1215 L / +0.2144 R zeroes wUp via smoothstep(0.50, 0.85, armUpY).',
            kv: [
              { k: 'Unattenuated L_UA', v: '-23.74 deg' },
              { k: 'Fix A L_UA', v: '+5.01 deg' },
              { k: 'armUpY @ reset', v: '0.1215 L / 0.2144 R' },
              { k: 'Standing Parity', v: '0.000000 deg' }
            ]
          };
        }
        return {
          title: 'Bent Sweeps vs Straight Spin Blind Zone (073346)',
          subtitle: 'BackgroundArms.kt | R_UA 4..26 s real telemetry',
          badge: 'REAL CAPTURE',
          accent: P.cyan,
          summary: 'Deep bent-elbow sweeps (4..12 s, bend up to 138.6 deg) create a wide shoulder-elbow-hand plane for Ch1 + Ch2, while straight-arm spinning (12..24 s, bend down to 5.6 deg) collapses into the O(delta_theta^2) collinear blind zone even though d_eh stays stable at 40.93 cm.',
          kv: [
            { k: 'Max Bent Flexion', v: '138.6 deg' },
            { k: 'Min Straight Bend', v: '5.6 deg' },
            { k: 'Median d_eh', v: '40.93 cm' },
            { k: 'Wrist-Twist RMS', v: '0.64 / 0.26 mm' }
          ]
        };
      }
      var sb = computeMod7Sandbox(api, state.lastT || 0);
      var cardTitle = sb.vSch25Triggered
        ? 'V_SCH25_SCL Guard Active: Direct Collinear Curl'
        : (sb.mirageTriggered
          ? (sb.mirageGuard ? 'V2_MIRAGE Guard Active: Collinear Mirage Caught' : 'Global 2x2 Mirage Exposed (Guard OFF)')
          : (sb.ch2Gain > 0.01 ? '2-Channel Active: G8 (<= 10.0 deg) + Ch2 Plane' : 'Ch1-Only Non-Collinear: G8 / G8_NC Rescue'));
      var cardBadge = sb.vSch25Triggered
        ? 'V_SCH25_SCL'
        : (sb.mirageTriggered ? (sb.mirageGuard ? 'V2_MIRAGE' : 'WARNING') : (sb.ch2Gain > 0.01 ? 'G8 + CH2' : 'G8 / G8_NC'));
      var cardAccent = sb.vSch25Triggered
        ? P.amber
        : (sb.mirageTriggered ? (sb.mirageGuard ? P.emerald : P.coral) : P.cyan);
      var cardSummary = sb.vSch25Triggered
        ? 'Flat collinear motion drops global 2x2 Schur sch_g = ' + sb.schGlobal.toFixed(3) + ' < 0.25: V_SCH25_SCL scales cold Ch1 log-likelihoods by sch_g (|dpsi| < 10 deg), eliminating bicep-curl false dips while preserving genuine cold rescues.'
        : (sb.mirageTriggered
          ? 'Opposite-sign protraction shifts across bins cancel global I_pd (sch_g = ' + sb.schGlobal.toFixed(3) + ' >= 0.45), but the 8-phase 8 s block-Schur check exposes true per-bin collinearity (sch_blk = ' + sb.schBlock.toFixed(3) + ' < 0.095).'
          : (sb.ch2Gain > 0.01
            ? 'Both Ch1 forearm-sphere and Ch2 bent-elbow plane are active: standard G8 (sigma <= 10.0 deg) publishes cleanly while pure-Ch1 bins (<= 8.0 deg) calibrate m_ua_eff.'
            : 'Above 45 deg elevation Ch2 plane tapers off (plane == 0): standard G8 (<= 10.0 deg) or tight non-collinear G8_NC rescue (<= 13.0 deg, sch_g >= 0.45, sch_blk >= 0.095) governs publication.'));
      return {
        title: cardTitle,
        subtitle: 'Ch1 Forearm-Sphere + Ch2 Plane + V_SCH25_SCL / V2_MIRAGE',
        badge: cardBadge,
        accent: cardAccent,
        summary: cardSummary,
        kv: [
          { k: 'sch_g (Global 2x2)', v: sb.schGlobal.toFixed(3) + (sb.vSch25Triggered ? ' (< 0.25)' : '') },
          { k: 'sch_blk (8-Phase 8s)', v: sb.schBlock.toFixed(3) },
          { k: 'Pub Gate', v: sb.ch2Gain > 0.01 ? 'G8 <= 10.0 deg + Ch2' : 'G8 <= 10 / G8_NC <= 13' },
          { k: 'Fix A wUp', v: sb.wUp.toFixed(2) + ' (' + fmtSigned(sb.appliedFixAOffsetDeg, 1) + ' deg)' }
        ]
      };
    },
    getMetrics: function (state, api) {
      var mode = api.getMode();
      if (mode === 'real') {
        var view = api.getControl('datasetView') || 'lying';
        if (view === 'lying') {
          return [
            { label: 'L_UA Fix A vs Unatt', value: '+5.01 vs -23.74 deg', note: '100657 @ 26.103 s', color: P.emerald },
            { label: 'Supine armUpY', value: '0.122 L / 0.214 R', note: 'wUp = 0.000', color: P.cyan },
            { label: 'Stored I-Pose Offset', value: '-28.75 / +23.27 deg', note: 'Preserved, not mutated', color: P.amber },
            { label: 'Standing Parity', value: '0.000000 deg', note: 'armUpY >= 0.85 -> wUp=1', color: P.violet }
          ];
        }
        return [
          { label: 'Bent Sweep Peak', value: '138.6 deg', note: '073346 [4..12 s]', color: P.emerald },
          { label: 'Straight Spin Min', value: '5.6 deg', note: 'Collinear blind zone', color: P.coral },
          { label: 'Pythagorean d_eh', value: '40.93 cm', note: 'Pronation-invariant', color: P.cyan },
          { label: 'Ch2 Cal Floor', value: 'sigma <= 8.0 deg', note: 'Pure-Ch1 prior only', color: P.amber }
        ];
      }
      var sb = computeMod7Sandbox(api, state.lastT || 0);
      return [
        { label: 'Ch1 Sphere / Ch2 Plane', value: (sb.ch1Info * 100).toFixed(0) + '% / ' + (sb.ch2Gain * 100).toFixed(0) + '%', note: 'tilt >= 22 deg / linear ramp', color: P.cyan },
        { label: 'Global vs Block Schur', value: sb.schGlobal.toFixed(2) + ' vs ' + sb.schBlock.toFixed(3), note: sb.vSch25Triggered ? 'V_SCH25 < 0.25' : 'V2_MIRAGE < 0.095', color: sb.vSch25Triggered ? P.amber : (sb.mirageTriggered ? (sb.mirageGuard ? P.emerald : P.coral) : P.emerald) },
        { label: 'Pub Gate Mode', value: sb.ch2Gain > 0.01 ? 'G8 <= 10 deg' : 'G8 / G8_NC <= 13', note: sb.ch2Gain > 0.01 ? 'Ch2 active' : 'Ch1-only (plane == 0)', color: P.violet },
        { label: 'Fix A Weight wUp', value: sb.wUp.toFixed(2), note: 'armUpY = ' + sb.armUpY.toFixed(2), color: P.amber }
      ];
    }
  });

  /* =========================================================================
   * MODULE 8: 5-Minute Non-Causal Hindsight (BackgroundReferenceEstimator)
   * ========================================================================= */

  function drawBgRefTelemetryCard(ctx, box, phaseLabel, phaseColor, luaPostMae) {
    var x = box.x + 6;
    var w = box.w - 12;
    var y = box.y + 4;

    ctx.save();
    // Arena footprint stacked bar (5.9526 / 6.0000 MiB)
    ctx.font = '600 10.5px ' + FONT_SANS;
    ctx.fillStyle = P.text;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText('Lazy Arena Footprint', x, y);

    ctx.font = '700 10.5px ' + FONT_MONO;
    ctx.fillStyle = P.emerald;
    ctx.textAlign = 'right';
    ctx.fillText('5.9526 / 6.00 MiB', x + w, y);

    var barY = y + 17;
    var barH = 16;
    D.roundRect(ctx, x, barY, w, barH, 4);
    ctx.fillStyle = 'rgba(8, 13, 25, 0.85)';
    ctx.fill();
    ctx.strokeStyle = P.panelBorder;
    ctx.lineWidth = 1;
    ctx.stroke();

    // Stacked breakdown: BgSamples 4.0365, BgWindow 1.2338, Rest 0.6823 (out of 6.0000 MiB)
    var segs = [
      { mib: 4.0365, col: P.cyan },
      { mib: 1.2338, col: P.violet },
      { mib: 0.6823, col: P.emerald }
    ];
    var curX = x + 1;
    var innerW = w - 2;
    for (var i = 0; i < segs.length; i++) {
      var sw = (segs[i].mib / 6.0) * innerW;
      ctx.fillStyle = D.alphaColor(segs[i].col, 0.82);
      ctx.fillRect(curX, barY + 1, Math.max(2, sw - 1), barH - 2);
      curX += sw;
    }

    ctx.font = '500 9.5px ' + FONT_MONO;
    ctx.fillStyle = P.muted;
    ctx.textAlign = 'left';
    ctx.fillText('Samples 4.04 | Win 1.23 | Solve 0.68 MiB', x, barY + barH + 5);
    ctx.fillText('0 B disabled/<6T | max arr 351.6 < 512 KiB', x, barY + barH + 18);

    // Divider
    var listY = barY + barH + 36;
    ctx.strokeStyle = P.grid;
    ctx.beginPath();
    ctx.moveTo(x, listY - 6);
    ctx.lineTo(x + w, listY - 6);
    ctx.stroke();

    var rows = [
      { k: 'Ingest Alloc', v: '0 B/tick (50 Hz, 12 Hz AA)', c: P.emerald },
      { k: 'Solve Alloc', v: '0 B/slice (Ref$ = 0)', c: P.emerald },
      { k: 'Window / Stride', v: '300 s / 15.0 s free-run', c: P.cyan },
      { k: 'Arm HMM Bins', v: '7.5 s (48 x 180 cells)', c: P.violet },
      { k: 'Pacer Budget', v: '0.35 ms / 12.0 ms EcoQoS', c: P.amber },
      { k: 'Arm Epochs', v: 'armEpochLeft / Right indep.', c: P.cyan },
      { k: 'L_UA Post-Pub', v: luaPostMae.toFixed(2) + ' vs 21.10 deg Stock', c: P.emerald }
    ];

    var availH = Math.max(120, (box.y + box.h - 32) - listY);
    var step = Math.min(30, Math.floor(availH / rows.length));
    for (var r = 0; r < rows.length; r++) {
      var ry = listY + r * step;
      ctx.font = '500 10px ' + FONT_SANS;
      ctx.fillStyle = P.muted;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(rows[r].k, x, ry);

      ctx.font = '600 10px ' + FONT_MONO;
      ctx.fillStyle = rows[r].c;
      ctx.textAlign = 'right';
      ctx.fillText(rows[r].v, x + w, ry);
    }

    D.drawBadge(ctx, box.x + box.w * 0.5, box.y + box.h - 24, phaseLabel, phaseColor, 'center');
    ctx.restore();
  }

  function drawHindsightSandbox(ctx, topBox, botBox, t, state, api) {
    var gapDur = Number(api.getControl('gapDurSec'));
    if (!isFinite(gapDur)) gapDur = 100;

    var g0 = 150 - gapDur * 0.5;
    var g1 = 150 + gapDur * 0.5;
    var pubT = Math.min(285, g1 + 12);

    // Top panel: Causal Live vs 5-Min Non-Causal BgRef Bridge across quiet gap
    D.drawLegend(ctx, topBox.x + 50, topBox.y + 1, [
      { label: 'True Drift', color: P.muted, dash: [3, 3] },
      { label: 'Causal Live (past only)', color: P.amber, dash: [6, 3] },
      { label: '5-Min BgRef (both ends)', color: P.emerald }
    ], { maxW: topBox.w - 58, fontSize: 10 });

    var ax = D.axes(ctx, topBox, {
      xMin: 0, xMax: 300, yMin: -8, yMax: 24,
      xTicks: 6, yTicks: 5, yZeroLine: true,
      padTop: 22, padBottom: 26, padLeft: 48, padRight: 14,
      xLabel: 'Sliding 5-minute window (s)', yLabel: 'Heading error (deg)'
    });

    D.drawSpanV(ctx, ax, g0, g1, 'Quiet Gap (' + gapDur.toFixed(0) + ' s)', P.violet, { alpha: 0.14, yOffset: 16 });
    D.drawMarkerV(ctx, ax, pubT, 'BgRef Bridge', P.emerald, { yOffset: 24 });

    var xs = [];
    var yTrue = [];
    var yCausal = [];
    var yBg = [];
    var yBgHi = [];
    var yBgLo = [];
    var N = 150;
    for (var i = 0; i <= N; i++) {
      var s = (300 * i) / N;
      xs.push(s);
      // Physical drift builds smoothly across the gap
      var drift = 1.5 + 14.5 * M.smoothstep(g0 - 15, g1 + 10, s) + 1.1 * Math.sin(s * 0.06);
      yTrue.push(drift);

      // Causal filter only sees past -> stuck holding pre-gap value during quiet gap,
      // then slowly slews down once post-gap motion arrives
      var causal;
      if (s < g0) {
        causal = 1.4 + 0.5 * Math.sin(s * 0.08);
      } else if (s <= g1) {
        causal = 1.4 + (drift - 1.4) * 0.92; // uncompensated drift error grows!
      } else {
        var afterG = s - g1;
        var exitErr = 1.4 + (16.0 - 1.4) * 0.92;
        causal = 1.5 + (exitErr - 1.5) * Math.exp(-afterG / 26.0);
      }
      yCausal.push(causal);

      // Non-causal 5-min BgRef anchors BOTH sides of the gap -> lens-shaped small error
      var bgErr;
      var sig;
      if (s < g0 || s > g1) {
        bgErr = 0.7 + 0.35 * Math.sin(s * 0.09);
        sig = 1.2;
      } else {
        var u = (s - g0) / Math.max(1, g1 - g0); // 0..1 across gap
        var arch = 4 * u * (1 - u); // 0 at edges, 1 at center
        var gapScale = Math.sqrt(gapDur / 100.0);
        bgErr = 0.7 + 2.8 * arch * gapScale;
        sig = 1.2 + 2.3 * arch * gapScale;
      }
      yBg.push(bgErr);
      yBgHi.push(bgErr + sig);
      yBgLo.push(bgErr - sig);
    }

    // Draw +-1 sigma lens band around BgRef
    ctx.save();
    ctx.beginPath();
    ctx.rect(ax.plot.x, ax.plot.y, ax.plot.w, ax.plot.h);
    ctx.clip();
    ctx.beginPath();
    for (var j = 0; j <= N; j++) {
      var px = ax.tx(xs[j]);
      var py = ax.ty(yBgHi[j]);
      if (j === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    for (var k = N; k >= 0; k--) {
      ctx.lineTo(ax.tx(xs[k]), ax.ty(yBgLo[k]));
    }
    ctx.closePath();
    ctx.fillStyle = D.alphaColor(P.emerald, 0.16);
    ctx.fill();
    ctx.restore();

    D.plotCurve(ctx, ax, xs, yTrue, { color: P.muted, width: 1.5, dash: [3, 3] });
    D.plotCurve(ctx, ax, xs, yCausal, { color: P.amber, width: 2.2, dash: [6, 3] });
    D.plotCurve(ctx, ax, xs, yBg, { color: P.emerald, width: 2.5 });

    // Animated bidirectional hindsight bridge arrows across quiet gap (placed cleanly below BgRef band, clear of Causal Live curve)
    var pulse = 0.5 + 0.5 * Math.sin(t * 2.4);
    var midX = ax.tx((g0 + g1) * 0.5);
    var leftEdgeX = ax.tx(g0);
    var rightEdgeX = ax.tx(g1);
    var arrowY = ax.ty(-6.0);
    var reach = M.lerp(0.68, 0.92, pulse);
    if (rightEdgeX - leftEdgeX > 28) {
      D.drawArrow(ctx, leftEdgeX + 4, arrowY, M.lerp(leftEdgeX + 4, midX - 4, reach), arrowY, P.cyan, 2.0, 7);
      D.drawArrow(ctx, rightEdgeX - 4, arrowY, M.lerp(rightEdgeX - 4, midX + 4, reach), arrowY, P.emerald, 2.0, 7);
      ctx.save();
      ctx.font = '600 9.5px ' + FONT_MONO;
      ctx.fillStyle = P.emerald;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillText('Forward + Backward Hindsight', midX, arrowY - 4);
      ctx.restore();
    }

    // Bottom panel: CooperativePacer Flat-Load vs Unpaced Sawtooth Burst
    var pBox = botBox;
    var padL = 134;
    var padR = 14;
    var tx0 = pBox.x + padL;
    var tw = Math.max(120, pBox.w - padL - padR);
    var winMs = 240; // visible scrolling timeline width in ms
    var nowMs = state.pacerClockMs || 0;
    var oversleepStartMs = state.oversleepStartMs;

    var trackH = Math.floor((pBox.h - 46) / 2);
    var yTrack1 = pBox.y + 18;
    var yTrack2 = yTrack1 + trackH + 14;

    ctx.save();
    // Header hint
    ctx.font = '500 10px ' + FONT_MONO;
    ctx.fillStyle = P.muted;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText('Scrolling CPU timeline (240 ms window) | Red dashed = 11.1 ms (90 Hz VR frame budget)', pBox.x + 6, pBox.y + 1);

    function drawTrackChrome(yTop, title, sub, accent) {
      D.roundRect(ctx, tx0, yTop, tw, trackH, 6);
      ctx.fillStyle = 'rgba(8, 13, 25, 0.72)';
      ctx.fill();
      ctx.strokeStyle = P.panelBorder;
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.font = '700 10.5px ' + FONT_SANS;
      ctx.fillStyle = accent;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(title, pBox.x + 6, yTop + 6);

      ctx.font = '500 9.5px ' + FONT_MONO;
      ctx.fillStyle = P.muted;
      ctx.fillText(sub, pBox.x + 6, yTop + 21);

      // Subtle vertical 20 ms ticks
      ctx.strokeStyle = D.alphaColor(P.grid, 0.7);
      ctx.lineWidth = 1;
      for (var ms = 20; ms < winMs; ms += 20) {
        var gx = tx0 + (ms / winMs) * tw;
        ctx.beginPath();
        ctx.moveTo(gx, yTop + 1);
        ctx.lineTo(gx, yTop + trackH - 1);
        ctx.stroke();
      }
    }

    drawTrackChrome(yTrack1, 'CooperativePacer', '0.35 ms / 12 ms park', P.emerald);
    drawTrackChrome(yTrack2, 'Unpaced Sawtooth', 'Stutters 90 Hz VR!', P.coral);

    // Track 1: CooperativePacer 0.35 ms slices every 12.35 ms, with zero catch-up after 60 ms oversleep!
    var periodMs = 12.35;
    var winStartMs = nowMs - winMs;
    var hasOversleep = isFinite(oversleepStartMs) && oversleepStartMs > winStartMs - 100 && oversleepStartMs < nowMs + 20;
    var ovEndMs = hasOversleep ? (oversleepStartMs + 60.0) : -1e9;

    ctx.save();
    ctx.beginPath();
    ctx.rect(tx0 + 1, yTrack1 + 1, tw - 2, trackH - 2);
    ctx.clip();

    // Draw OS oversleep amber span if visible
    if (hasOversleep) {
      var ox0 = tx0 + ((oversleepStartMs - winStartMs) / winMs) * tw;
      var ox1 = tx0 + ((ovEndMs - winStartMs) / winMs) * tw;
      ctx.fillStyle = D.alphaColor(P.amber, 0.22);
      ctx.fillRect(ox0, yTrack1 + 2, ox1 - ox0, trackH - 4);
      ctx.strokeStyle = P.amber;
      ctx.lineWidth = 1.2;
      ctx.strokeRect(ox0, yTrack1 + 2, ox1 - ox0, trackH - 4);
      ctx.font = '600 9.5px ' + FONT_MONO;
      ctx.fillStyle = P.amber;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('60 ms OS Oversleep (0 catch-up)', (ox0 + ox1) * 0.5, yTrack1 + trackH * 0.5);
    }

    // Draw individual 0.35 ms micro-slices (rendered 3 px crisp bars for visibility)
    var firstIdx = Math.floor(winStartMs / periodMs) - 1;
    var lastIdx = Math.ceil(nowMs / periodMs) + 1;
    for (var sIdx = firstIdx; sIdx <= lastIdx; sIdx++) {
      var stMs = sIdx * periodMs;
      if (hasOversleep && stMs >= oversleepStartMs && stMs < ovEndMs) {
        continue; // parked during oversleep
      }
      var sx = tx0 + ((stMs - winStartMs) / winMs) * tw;
      var barW = Math.max(3, (0.35 / winMs) * tw);
      ctx.fillStyle = P.emerald;
      ctx.fillRect(sx, yTrack1 + 6, barW, trackH - 12);
    }
    // Single calm 0.35 ms slice right after oversleep wakes (zero catch-up!)
    if (hasOversleep) {
      var wakeX = tx0 + ((ovEndMs - winStartMs) / winMs) * tw;
      ctx.fillStyle = P.cyan;
      ctx.fillRect(wakeX, yTrack1 + 5, 4, trackH - 10);
    }
    ctx.restore();

    // Track 2: Unpaced Sawtooth bursts (~42 ms spikes every 135 ms + massive 74 ms catch-up burst after oversleep!)
    ctx.save();
    ctx.beginPath();
    ctx.rect(tx0 + 1, yTrack2 + 1, tw - 2, trackH - 2);
    ctx.clip();

    var burstPeriod = 135.0;
    var bFirst = Math.floor(winStartMs / burstPeriod);
    var bLast = Math.ceil(nowMs / burstPeriod);
    for (var bIdx = bFirst; bIdx <= bLast; bIdx++) {
      var bst = bIdx * burstPeriod;
      if (hasOversleep && bst >= oversleepStartMs - 45 && bst < ovEndMs + 82) continue;
      var bx0 = tx0 + ((bst - winStartMs) / winMs) * tw;
      var bw = (42.0 / winMs) * tw;
      if (bx0 + bw <= tx0 + 2 || bx0 >= tx0 + tw - 2) continue;
      D.roundRect(ctx, bx0, yTrack2 + 5, bw, trackH - 10, 3);
      ctx.fillStyle = D.alphaColor(P.coral, 0.78);
      ctx.fill();
      if (bx0 >= tx0 + 4 && bx0 + bw <= tx0 + tw - 4) {
        ctx.font = '600 9.5px ' + FONT_MONO;
        ctx.fillStyle = P.white;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('42 ms burst', bx0 + bw * 0.5, yTrack2 + trackH * 0.5);
      }
    }

    if (hasOversleep) {
      var uox0 = tx0 + ((oversleepStartMs - winStartMs) / winMs) * tw;
      var uox1 = tx0 + ((ovEndMs - winStartMs) / winMs) * tw;
      ctx.fillStyle = D.alphaColor(P.amber, 0.16);
      ctx.fillRect(uox0, yTrack2 + 2, uox1 - uox0, trackH - 4);

      // Catch-up storm immediately after oversleep
      var catchW = (74.0 / winMs) * tw;
      D.roundRect(ctx, uox1, yTrack2 + 4, catchW, trackH - 8, 3);
      ctx.fillStyle = P.coral;
      ctx.fill();
      var lblX = M.clamp(uox1 + catchW * 0.5, tx0 + 68, tx0 + tw - 68);
      if (uox1 < tx0 + tw - 30 && uox1 + catchW > tx0 + 30) {
        ctx.font = '700 9.5px ' + FONT_MONO;
        ctx.fillStyle = P.white;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('74 ms CATCH-UP!', lblX, yTrack2 + trackH * 0.5);
      }
    }
    ctx.restore();

    // 11.1 ms VR frame budget callout width indicator at bottom-right
    var budW = (11.1 / winMs) * tw;
    var budY = yTrack2 + trackH + 6;
    ctx.strokeStyle = P.coral;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(tx0, budY);
    ctx.lineTo(tx0 + budW, budY);
    ctx.stroke();
    ctx.font = '600 9.5px ' + FONT_MONO;
    ctx.fillStyle = P.coral;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText('11.1 ms = 1 VR frame (90 Hz) | Pacer duty = 2.5%, max slice <= 0.380 ms', tx0 + budW + 8, budY);
    ctx.restore();
  }

  E.registerDemo({
    id: 8,
    slug: 'mod-8',
    shortTitle: 'Background Hindsight',
    title: '8. 5-Minute Non-Causal Hindsight (BackgroundReferenceEstimator)',
    subtitle: '50 Hz / 300 s non-causal smoother, 15 s free-run stride, 5.95 MiB arena & CooperativePacer flat-load',
    badge: 'BgRef',
    hasRealCapture: true,
    hasSandbox: true,
    defaultMode: 'real',
    autoPlay: true,
    durationSec: { real: 15.0, sandbox: 12.0 },
    controls: [
      {
        id: 'slotView',
        type: 'select',
        label: 'Slot Focus',
        modes: ['real'],
        default: 'lua',
        options: [
          { value: 'lua', label: 'L_UA Arm (0.70 deg)' },
          { value: 'lth', label: 'L_TH Leg (7.51 deg)' },
          { value: 'chest', label: 'CHEST (~1.2 deg)' },
          { value: 'all', label: 'All 3 Slots' }
        ]
      },
      {
        id: 'gapDurSec',
        type: 'slider',
        label: 'Quiet Gap Duration',
        modes: ['sandbox'],
        min: 30,
        max: 180,
        step: 5,
        default: 100,
        unit: 's'
      },
      {
        id: 'injectOversleep',
        type: 'button',
        label: 'Inject 60 ms OS Oversleep',
        modes: ['sandbox'],
        accent: 'amber',
        onClick: function (state) {
          state.oversleepStartMs = (state.pacerClockMs || 0) - 95;
          state.oversleepCount = (state.oversleepCount || 0) + 1;
        }
      }
    ],
    explainer: {
      physics: [
        'A causal live filter can only reason from the past, so across a quiet standing or sitting stretch it must hold its last estimate while gyro drift accumulates invisibly. BackgroundReferenceEstimator slides a 300 s (5-minute) 50 Hz ring buffer every 15.0 s free-run stride, running non-causal 4.2 Hz zero-phase zpSVF4, 7x7 Woodbury temporal body smoothing, and 7.5 s-bin circular-HMM arm recovery anchored symmetrically on both sides of quiet gaps.',
        'All buffers live inside a single lazy primitive arena (5.9526 <= 6.0 MiB, 0 B when disabled or < 6T, 0 B/tick ingest, 0 B/slice solve, every array < 512 KiB G1GC humongous threshold). Independent armEpochLeft/armEpochRight generations ensure a single-hand controller swap never wipes body (0..6) or opposite-arm authority.',
        'To keep VR frame pacing invisible on 90-144 Hz headsets, CooperativePacer slices background math into 0.35 ms quanta followed by 12.0 ms LockSupport.parkNanos parks under Windows EcoQoS (THREAD_PRIORITY_IDLE, non-V-Cache/E-core affinity) or Linux SCHED_IDLE. Because parkAndResetSlice resets sliceStartNs = afterParkNs on wake, OS oversleeps never trigger catch-up stutter bursts.'
      ],
      whatToWatch: [
        'In Real Capture (023041, 270..570 s), watch the shaded [330..430 s] quiet stretch stay rock-steady (HOLD, zero bleed-to-zero), then watch the 438.0 s BgRef publish collapse L_UA error from +21.3 deg to 0.70 deg MAE while Stock stays stuck at 21.10 deg.',
        'Switch Slot Focus to L_TH or All 3 Slots to verify simultaneous body + arm non-causal bridging.',
        'In Interactive Sandbox, sweep Quiet Gap Duration (30..180 s) and click Inject 60 ms OS Oversleep to contrast CooperativePacer (0 ms catch-up) against an unpaced sawtooth burst.'
      ],
      codeRefs: [
        'BackgroundReferenceEstimator.kt:20-29, 233-242, 478-663',
        'BackgroundWindow.kt:184-210, 284-404',
        'BackgroundBody.kt:20-22, 484-682',
        'BackgroundStraps.kt:554-659',
        'CooperativePacer.kt:22-344',
        'WindowsThreadScheduler.kt:501-519'
      ],
      links: [
        { label: 'Ch 4: Background Reference & Arms', href: '../design/04_background_reference_and_arms.md' },
        { label: 'Ch 5: Heading Actuator Fusion', href: '../design/05_actuator_spine_and_skeleton_output.md' },
        { label: 'Human Physics Guide', href: '../HUMAN_PHYSICS_GUIDE.md' }
      ]
    },
    init: function () {
      return { pacerClockMs: 260, oversleepStartMs: -1e9, oversleepCount: 0, lastT: 0 };
    },
    onReset: function (state) {
      state.pacerClockMs = 260;
      state.oversleepStartMs = -1e9;
      state.oversleepCount = 0;
      state.lastT = 0;
    },
    render: function (ctx, w, h, t, dt, state, api) {
      D.clear(ctx, w, h);
      state.lastT = t;
      // Advance continuous scrolling clock for CooperativePacer track (75 ms/s visual speed)
      state.pacerClockMs = (state.pacerClockMs || 260) + (isFinite(dt) && dt > 0 ? dt * 78.0 : 0);

      var pad = 10;
      var gap = 10;
      var mode = api.getMode();

      if (mode === 'real') {
        var bg = api.signals && api.signals.bgref_hindsight;
        if (!bg || !bg.t_s) {
          D.panel(ctx, pad, pad, w - pad * 2, h - pad * 2, 'BgRef Hindsight (023041)', 'Signal data unavailable');
          return;
        }
        var slotView = api.getControl('slotView') || 'lua';
        var frac = M.clamp(t / 15.0, 0, 1);
        var tCur = bg.t0_s + frac * (bg.t1_s - bg.t0_s);
        var q0 = (bg.markers && bg.markers.quiet_span_s && bg.markers.quiet_span_s[0]) || 330.0;
        var q1 = (bg.markers && bg.markers.quiet_span_s && bg.markers.quiet_span_s[1]) || 430.0;
        var pubT = (bg.markers && bg.markers.bgref_publish_t_s) || 438.0;

        var leftW = Math.round((w - pad * 2 - gap) * 0.66);
        var rightW = w - pad * 2 - gap - leftW;

        var yMin = -6;
        var yMax = 27;
        var titleStr = 'Real 5-Min BgRef Hindsight (023041, 270..570 s)';
        var legendItems;
        if (slotView === 'lua') {
          yMin = -5; yMax = 26;
          legendItems = [
            { label: 'Stock L_UA (21.10 deg post-pub)', color: P.coral, dash: [5, 3] },
            { label: 'alpha/v2 L_UA (0.70 deg post-pub)', color: P.emerald }
          ];
        } else if (slotView === 'lth') {
          yMin = -2; yMax = 22;
          legendItems = [
            { label: 'Stock L_TH (15.64 deg MAE)', color: P.stock, dash: [5, 3] },
            { label: 'alpha/v2 L_TH (7.51 deg MAE)', color: P.cyan }
          ];
        } else if (slotView === 'chest') {
          yMin = -4; yMax = 6;
          legendItems = [
            { label: 'Stock CHEST (1.10 deg MAE)', color: P.stock, dash: [5, 3] },
            { label: 'alpha/v2 CHEST (1.21 deg MAE)', color: P.amber }
          ];
        } else {
          yMin = -4; yMax = 26;
          legendItems = [
            { label: 'Stock L_UA', color: P.coral, dash: [5, 3] },
            { label: 'alpha/v2 L_UA', color: P.emerald },
            { label: 'alpha/v2 L_TH', color: P.cyan },
            { label: 'alpha/v2 CHEST', color: P.amber }
          ];
        }

        var bMain = D.panel(ctx, pad, pad, leftW, h - pad * 2, titleStr, 't = ' + tCur.toFixed(1) + ' s');
        D.drawLegend(ctx, bMain.x + 48, bMain.y + 1, legendItems, { maxW: bMain.w - 54, fontSize: 10 });

        var ax = D.axes(ctx, bMain, {
          xMin: bg.t0_s, xMax: bg.t1_s, yMin: yMin, yMax: yMax,
          xTicks: 6, yTicks: 5, yZeroLine: true,
          padTop: 22, padBottom: 30, padLeft: 46, padRight: 12,
          xLabel: 'Session time (s)', yLabel: 'Online - Ref yaw error (deg)'
        });

        D.drawSpanV(ctx, ax, q0, q1, 'Quiet Stretch (HOLD)', P.violet, { alpha: 0.14, yOffset: 16 });
        D.drawMarkerV(ctx, ax, pubT, 'BgRef Publish @ 438.0 s', P.emerald, { yOffset: Math.max(24, Math.round(ax.plot.h - 28)) });

        if (slotView === 'lua') {
          D.plotCurve(ctx, ax, bg.t_s, bg.lua_stock_err_deg, { color: P.coral, width: 2.1, dash: [5, 3] });
          D.plotCurve(ctx, ax, bg.t_s, bg.lua_shark_err_deg, { color: P.emerald, width: 2.6, fillAlpha: 0.10 });
        } else if (slotView === 'lth') {
          D.plotCurve(ctx, ax, bg.t_s, bg.lth_stock_err_deg, { color: P.stock, width: 2.1, dash: [5, 3] });
          D.plotCurve(ctx, ax, bg.t_s, bg.lth_shark_err_deg, { color: P.cyan, width: 2.5, fillAlpha: 0.10 });
        } else if (slotView === 'chest') {
          D.plotCurve(ctx, ax, bg.t_s, bg.chest_stock_err_deg, { color: P.stock, width: 2.0, dash: [5, 3] });
          D.plotCurve(ctx, ax, bg.t_s, bg.chest_shark_err_deg, { color: P.amber, width: 2.4 });
        } else {
          D.plotCurve(ctx, ax, bg.t_s, bg.lua_stock_err_deg, { color: P.coral, width: 1.8, dash: [5, 3] });
          D.plotCurve(ctx, ax, bg.t_s, bg.lth_stock_err_deg, { color: D.alphaColor(P.stock, 0.55), width: 1.4, dash: [3, 3] });
          D.plotCurve(ctx, ax, bg.t_s, bg.lua_shark_err_deg, { color: P.emerald, width: 2.4 });
          D.plotCurve(ctx, ax, bg.t_s, bg.lth_shark_err_deg, { color: P.cyan, width: 2.0 });
          D.plotCurve(ctx, ax, bg.t_s, bg.chest_shark_err_deg, { color: P.amber, width: 1.9 });
        }

        // Animated bidirectional non-causal bridge arrows across [330..430 s]
        var bridgeAlpha = tCur >= pubT ? 1.0 : (tCur >= q0 ? 0.55 : 0.30);
        var qx0 = ax.tx(q0);
        var qx1 = ax.tx(q1);
        var qMid = (qx0 + qx1) * 0.5;
        var ay = ax.plot.y + ax.plot.h * 0.44;
        var pulseR = 0.72 + 0.22 * (0.5 + 0.5 * Math.sin(t * 2.5));
        ctx.save();
        ctx.globalAlpha = bridgeAlpha;
        D.drawArrow(ctx, qx0 + 3, ay, M.lerp(qx0 + 3, qMid - 4, pulseR), ay, P.cyan, 2.0, 7);
        D.drawArrow(ctx, qx1 - 3, ay, M.lerp(qx1 - 3, qMid + 4, pulseR), ay, P.emerald, 2.0, 7);
        ctx.font = '600 9.5px ' + FONT_MONO;
        ctx.fillStyle = P.emerald;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        ctx.fillText('Non-causal bridge', qMid, ay - 4);
        ctx.restore();

        D.drawPlayhead(ctx, ax, tCur, tCur.toFixed(0) + 's', P.cyan);

        var phaseLabel = tCur < q0
          ? 'PRE-GAP: Building 5-min ring'
          : (tCur < pubT ? 'QUIET HOLD: 0 bleed-to-zero' : 'PUBLISHED @ 438s: L_UA 0.70 deg MAE');
        var phaseCol = tCur < q0 ? P.cyan : (tCur < pubT ? P.violet : P.emerald);

        var bRight = D.panel(ctx, pad + leftW + gap, pad, rightW, h - pad * 2, 'BgRef Memory & Pacing', 'alpha/v2 @ ebd6b198b');
        drawBgRefTelemetryCard(ctx, bRight, phaseLabel, phaseCol, (bg.stats && bg.stats.lua_post_pub_shark_deg) || 0.70);
        return;
      }

      // Interactive Sandbox mode (Module 8)
      var topH = Math.round((h - pad * 2 - gap) * 0.53);
      var botH = h - pad * 2 - gap - topH;
      var gapDurS = Number(api.getControl('gapDurSec')) || 100;

      var sTop = D.panel(ctx, pad, pad, w - pad * 2, topH,
        'Causal Live Filter vs 5-Min Non-Causal BgRef Bridge',
        'Quiet gap = ' + gapDurS.toFixed(0) + ' s (both-ends anchored)');
      var sBot = D.panel(ctx, pad, pad + topH + gap, w - pad * 2, botH,
        'CooperativePacer Flat-Load vs Unpaced Sawtooth Burst',
        state.oversleepCount > 0 ? ('OS Oversleep injected (' + state.oversleepCount + 'x) -> 0 catch-up') : 'Click button to inject 60 ms OS stall');
      drawHindsightSandbox(ctx, sTop, sBot, t, state, api);
    },
    getDynamicCard: function (state, api) {
      var mode = api.getMode();
      if (mode === 'real') {
        return {
          title: 'Real 023041 Hindsight Bridge & Arm HMM Publish',
          subtitle: '270..570 s | Quiet [330..430 s] | Publish @ 438.0 s',
          badge: 'REAL CAPTURE',
          accent: P.emerald,
          summary: 'Across 100 s of quiet standing/pausing, alpha/v2 holds CHEST (~1.2 deg) and L_TH (7.51 vs 15.64 deg Stock) without zero-bleed. Once post-gap arm motion enters the 5-minute window, BgRef publishes its circular-HMM arm solve at 438.0 s and collapses L_UA from +21.3 deg down to 0.70 deg post-publish MAE.',
          kv: [
            { k: 'L_UA Post-Pub MAE', v: '0.70 vs 21.10 deg' },
            { k: 'L_TH Full MAE', v: '7.51 vs 15.64 deg' },
            { k: 'Lazy Arena Size', v: '5.9526 <= 6.0 MiB' },
            { k: 'Alloc Ingest / Solve', v: '0 B/tick | 0 B/slice' }
          ]
        };
      }
      var gapDur = Number(api.getControl('gapDurSec')) || 100;
      var bgMidErr = (0.7 + 2.8 * Math.sqrt(gapDur / 100.0)).toFixed(1);
      return {
        title: 'Bidirectional Hindsight + Flat-Load CooperativePacer',
        subtitle: 'CooperativePacer.kt:274-343 | Zero catch-up on OS oversleep',
        badge: state.oversleepCount > 0 ? 'OVERSLEEP TESTED' : 'SANDBOX',
        accent: P.cyan,
        summary: 'Anchoring both ends of a ' + gapDur.toFixed(0) + ' s quiet gap holds mid-gap error near ' + bgMidErr + ' deg vs causal drift accumulation. CooperativePacer slices solves into 0.35 ms quanta with 12.0 ms EcoQoS parks and resets sliceStartNs = afterParkNs after any 60 ms OS oversleep so VR frame pacing stays flat.',
        kv: [
          { k: 'Quiet Gap', v: gapDur.toFixed(0) + ' s' },
          { k: 'Pacer Slice / Park', v: '0.35 ms / 12.0 ms' },
          { k: 'Duty / Warmed Max', v: '~2.5% / <= 0.380 ms' },
          { k: 'Oversleep Catch-Up', v: '0.00 ms (zero burst)' }
        ]
      };
    },
    getMetrics: function (state, api) {
      var mode = api.getMode();
      if (mode === 'real') {
        return [
          { label: 'L_UA Post-Pub MAE', value: '0.70 deg', note: 'vs 21.10 deg Stock', color: P.emerald },
          { label: 'Lazy Arena Ceiling', value: '5.9526 MiB', note: '<= 6.0 MiB (0 B off/<6T)', color: P.cyan },
          { label: 'Hot-Path Allocs', value: '0 B / 0 B', note: 'ingest / slice (Ref$=0)', color: P.emerald },
          { label: 'Cadence / HMM Bin', value: '15.0 s / 7.5 s', note: 'free-run, indep. armEpochs', color: P.violet }
        ];
      }
      var gapDur = Number(api.getControl('gapDurSec')) || 100;
      return [
        { label: 'Quiet Gap Width', value: gapDur.toFixed(0) + ' s', note: 'Inside 300 s window', color: P.violet },
        { label: 'Pacer Quantum', value: '0.35 ms', note: '12.0 ms LockSupport park', color: P.emerald },
        { label: 'VR 90 Hz Frame', value: '11.1 ms', note: '31x larger than slice', color: P.cyan },
        { label: 'OS Oversleep Burst', value: '0.00 ms', note: 'sliceStartNs = afterParkNs', color: P.amber }
      ];
    }
  });

  /* =========================================================================
   * MODULE 9: Rigid 3D Smooth Spine (M2c) & Downstream Order
   * ========================================================================= */

  // Build exact constant-arc-length 5-bone spine from headset down (pure SO(3) rotations!)
  // Returns joint points (head -> neck -> uChest -> chest -> waist -> hip) and exact total length
  function solveRigidSpine2D(headX, headY, pxPerCm, bowDeg, isStockStraight) {
    // Canonical 5 rigid spine bone lengths summing to exactly 59.994 cm
    var lensCm = [10.0, 12.0, 13.5, 12.5, 11.994];
    var angDegs;
    if (isStockStraight) {
      // Stock straight-stick FK: rigid chest stick tilted uniformly near chest angle
      // (upper chest & waist stay collinear, lifting pelvis vertically on deep bends!)
      var stickAng = bowDeg * 0.88;
      angDegs = [bowDeg * 0.45, stickAng, stickAng, stickAng, bowDeg * 0.72];
    } else {
      // M2c S-bow Cosserat spline: smooth monotonic PCHIP curvature distribution
      // upper thoracic rounds forward, lower lumbar transitions smoothly into pelvis!
      // Compliance weights [1.0, 1.0, 1.3, 1.2], neckKeep = 0.85
      angDegs = [
        bowDeg * 0.36,
        bowDeg * 0.78,
        bowDeg * 0.98,
        bowDeg * 0.80,
        bowDeg * 0.56
      ];
    }

    var pts = [{ x: headX, y: headY }];
    var cx = headX;
    var cy = headY;
    var totalCm = 0;
    for (var i = 0; i < lensCm.length; i++) {
      var L = lensCm[i];
      var rad = M.deg2rad(angDegs[i]);
      // Going downward from head: +Y is down on canvas, -X is backward (hips sit behind head during forward bow!)
      cx -= Math.sin(rad) * L * pxPerCm;
      cy += Math.cos(rad) * L * pxPerCm;
      pts.push({ x: cx, y: cy });
      totalCm += Math.hypot(pts[i + 1].x - pts[i].x, pts[i + 1].y - pts[i].y) / pxPerCm;
    }
    return { pts: pts, totalCm: totalCm, hip: pts[pts.length - 1] };
  }

  function drawSideSkeletonComparison(ctx, box, chestTilt, waistTilt, hipTilt, footLiftCm, hipLiftCm, spineLenCm, showStockGhost, subtitleBadge) {
    var floorY = box.y + box.h - 32;
    var pxPerCm = Math.min(box.w * 0.0056, (box.h - 68) / 168.0);
    var headX = box.x + box.w * 0.56;
    // Head drops smoothly during forward bow
    var bowFrac = M.clamp(chestTilt / 75.0, 0, 1.15);
    var headHeightCm = 152.0 - 24.0 * bowFrac * bowFrac;
    var headY = floorY - headHeightCm * pxPerCm;

    // M2c rigid Cosserat spine (anchored at HMD)
    var m2c = solveRigidSpine2D(headX, headY, pxPerCm, chestTilt, false);
    // Stock straight-stick spine (same HMD anchor!)
    var stock = solveRigidSpine2D(headX, headY, pxPerCm, chestTilt, true);

    // Override stock vertical hip shift to match real telemetry delta when available
    var hipShiftPx = isFinite(hipLiftCm) ? (hipLiftCm * pxPerCm) : (m2c.hip.y - stock.hip.y);
    var footShiftPx = isFinite(footLiftCm) ? (footLiftCm * pxPerCm) : hipShiftPx;

    // Legs (fixed rigid thigh + shin lengths)
    var thighCm = 42.0;
    var shinCm = 42.5;
    var kneeFlexRad = M.deg2rad(14.0 + 18.0 * bowFrac);
    var shinTiltRad = M.deg2rad(-6.0 - 8.0 * bowFrac);

    var mHipX = m2c.hip.x;
    var mHipY = m2c.hip.y;
    var mKneeX = mHipX + Math.sin(kneeFlexRad) * thighCm * pxPerCm;
    var mKneeY = mHipY + Math.cos(kneeFlexRad) * thighCm * pxPerCm;
    var mFootX = mKneeX + Math.sin(shinTiltRad) * shinCm * pxPerCm;
    var mFootY = floorY;
    // Re-adjust knee slightly so grounded M2c foot kisses floorY cleanly without stretching visual
    var dyLeg = mFootY - mHipY;
    if (dyLeg > 10) {
      var legSpan = Math.min((thighCm + shinCm - 0.5) * pxPerCm, Math.hypot(mFootX - mHipX, dyLeg));
      var midX = (mHipX + mFootX) * 0.5;
      var midY = (mHipY + mFootY) * 0.5;
      var perpH = Math.sqrt(Math.max(1, (thighCm * pxPerCm) * (thighCm * pxPerCm) - (legSpan * 0.5) * (legSpan * 0.5)));
      mKneeX = midX + perpH * 0.85;
      mKneeY = midY;
    }

    var sHipX = stock.hip.x;
    var sHipY = mHipY - Math.max(0, hipShiftPx);
    var sKneeX = mKneeX + (sHipX - mHipX) * 0.7;
    var sKneeY = mKneeY - Math.max(0, hipShiftPx) * 0.95;
    var sFootX = mFootX + (sHipX - mHipX) * 0.45;
    var sFootY = floorY - Math.max(0, footShiftPx);

    ctx.save();
    // Floor line & hatch ticks
    ctx.strokeStyle = P.axis;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(box.x + 12, floorY);
    ctx.lineTo(box.x + box.w - 12, floorY);
    ctx.stroke();

    ctx.strokeStyle = D.alphaColor(P.axis, 0.45);
    ctx.lineWidth = 1;
    for (var fx = box.x + 18; fx < box.x + box.w - 16; fx += 14) {
      ctx.beginPath();
      ctx.moveTo(fx, floorY);
      ctx.lineTo(fx - 6, floorY + 7);
      ctx.stroke();
    }
    ctx.font = '600 9.5px ' + FONT_MONO;
    ctx.fillStyle = P.muted;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText('FLOOR Y = 0 cm', box.x + 14, floorY + 8);

    // Stock straight-stick ghost (coral dashed)
    if (showStockGhost) {
      ctx.save();
      ctx.setLineDash([5, 3]);
      for (var si = 0; si < stock.pts.length - 1; si++) {
        var sp0 = stock.pts[si];
        var sp1 = stock.pts[si + 1];
        // Blend y smoothly to match real hip lift at pelvis
        var frac0 = si / (stock.pts.length - 1);
        var frac1 = (si + 1) / (stock.pts.length - 1);
        var yAdj0 = sp0.y + (sHipY - stock.hip.y) * frac0;
        var yAdj1 = sp1.y + (sHipY - stock.hip.y) * frac1;
        D.drawStickLimb(ctx, sp0.x, yAdj0, sp1.x, yAdj1, D.alphaColor(P.coral, 0.72), 3.6, P.coral);
      }
      D.drawStickLimb(ctx, sHipX, sHipY, sKneeX, sKneeY, D.alphaColor(P.coral, 0.65), 3.4, P.coral);
      D.drawStickLimb(ctx, sKneeX, sKneeY, sFootX, sFootY, D.alphaColor(P.coral, 0.65), 3.2, P.coral);
      // Floating foot stub
      ctx.beginPath();
      ctx.moveTo(sFootX, sFootY);
      ctx.lineTo(sFootX + 16, sFootY);
      ctx.strokeStyle = P.coral;
      ctx.lineWidth = 3.2;
      ctx.stroke();
      ctx.setLineDash([]);

      // Floating-foot vertical callout arrow when lift > 0.8 cm
      if (footLiftCm > 0.8) {
        var arrowX = Math.max(sFootX, mFootX) + 24;
        D.drawArrow(ctx, arrowX, floorY, arrowX, sFootY, P.coral, 1.8, 6);
        ctx.font = '700 10px ' + FONT_MONO;
        ctx.fillStyle = P.coral;
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText('+' + footLiftCm.toFixed(2) + ' cm float!', arrowX + 5, (floorY + sFootY) * 0.5);
      }
      ctx.restore();
    }

    // M2c Rigid Cosserat SO(3) skeleton (emerald/cyan solid)
    for (var mi = 0; mi < m2c.pts.length - 1; mi++) {
      var mp0 = m2c.pts[mi];
      var mp1 = m2c.pts[mi + 1];
      D.drawStickLimb(ctx, mp0.x, mp0.y, mp1.x, mp1.y, mi < 2 ? P.cyan : P.emerald, 5.2, P.white);
    }
    D.drawStickLimb(ctx, mHipX, mHipY, mKneeX, mKneeY, P.cyan, 4.6, P.white);
    D.drawStickLimb(ctx, mKneeX, mKneeY, mFootX, mFootY, P.cyan, 4.2, P.white);
    // Grounded foot
    ctx.beginPath();
    ctx.moveTo(mFootX, mFootY);
    ctx.lineTo(mFootX + 18, mFootY);
    ctx.strokeStyle = P.emerald;
    ctx.lineWidth = 4;
    ctx.lineCap = 'round';
    ctx.stroke();

    // HMD visor anchored at head
    ctx.beginPath();
    ctx.arc(headX, headY, 9.5, 0, Math.PI * 2);
    ctx.fillStyle = D.alphaColor(P.violet, 0.28);
    ctx.fill();
    ctx.strokeStyle = P.violet;
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.fillStyle = P.violet;
    ctx.fillRect(headX + 5, headY - 4, 7, 8);

    ctx.font = '600 9.5px ' + FONT_MONO;
    ctx.fillStyle = P.violet;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText('HMD Anchor', headX + 16, headY);

    // Legend top-left
    var leg = [{ label: 'M2c SO(3) Rigid', color: P.emerald }];
    if (showStockGhost) {
      leg.push({ label: 'Stock Straight Stick', color: P.coral, dash: [5, 3] });
    }
    D.drawLegend(ctx, box.x + 6, box.y + 2, leg, { maxW: box.w - 12, fontSize: 10 });

    if (subtitleBadge) {
      D.drawBadge(ctx, box.x + box.w - 6, box.y + box.h - 22, subtitleBadge, P.emerald, 'right');
    }
    ctx.restore();
  }

  function drawLateralLeanInset(ctx, x, y, w, h, leanDeg, showStockGhost) {
    ctx.save();
    D.roundRect(ctx, x, y, w, h, 7);
    ctx.fillStyle = 'rgba(8, 13, 25, 0.78)';
    ctx.fill();
    ctx.strokeStyle = P.panelBorder;
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.font = '600 9.5px ' + FONT_MONO;
    ctx.fillStyle = P.muted;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText('Back View (C-lean)', x + w * 0.5, y + 5);

    var bx = x + w * 0.5;
    var by = y + h - 18;
    var segH = (h - 46) / 5.0;

    // Stock straight side-lean ghost
    if (showStockGhost) {
      var stAng = M.deg2rad(leanDeg * 0.85);
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = D.alphaColor(P.coral, 0.7);
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(bx, by);
      ctx.lineTo(bx + Math.sin(stAng) * segH * 5, by - Math.cos(stAng) * segH * 5);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // M2c C-lean smooth compliance Hermite [1.0, 1.5, 0.35, 1.5]
    var fracs = [0.25, 0.52, 0.78, 0.96, 1.05];
    var cx = bx;
    var cy = by;
    for (var i = 0; i < fracs.length; i++) {
      var a = M.deg2rad(leanDeg * fracs[i]);
      var nx = cx + Math.sin(a) * segH;
      var ny = cy - Math.cos(a) * segH;
      D.drawStickLimb(ctx, cx, cy, nx, ny, P.cyan, 3.6, P.white);
      cx = nx;
      cy = ny;
    }

    ctx.font = '600 9.5px ' + FONT_MONO;
    ctx.fillStyle = P.cyan;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText(fmtSigned(leanDeg, 0) + ' deg', x + w * 0.5, y + h - 4);
    ctx.restore();
  }

  function drawDownstreamOrderDiagram(ctx, box, t, spineActive) {
    var x = box.x + 8;
    var w = box.w - 16;
    var steps = [
      {
        num: '5',
        title: 'applyAutoHeadingDownstream()',
        detail: 'setRotationRaw + recomputeExtendedModels + syncShoulders(false)',
        col: P.cyan,
        active: true
      },
      {
        num: '6',
        title: 'updateBones() -> Save Pre-Constraint',
        detail: '8 arm [32f] + 12 spine/lower [48f] (preConstraint*LocalRots)',
        col: P.violet,
        active: true
      },
      {
        num: '7',
        title: 'Pass-1 headBone.updateWithConstraints(false)',
        detail: 'Initial stock Constraint.kt TWIST_SWING enforcement',
        col: P.amber,
        active: true
      },
      {
        num: '9a',
        title: 'applySpineIk() -> AnalyticalSmoothSpine M2c',
        detail: spineActive
          ? 'Active: pure SO(3) Cosserat spline + Bone.setRotation(chest)'
          : 'Idle fast-exit (wSm < 1e-6): 0 bone writes',
        col: spineActive ? P.emerald : P.muted,
        active: spineActive
      },
      {
        num: '9b',
        title: 'Restore Pre-Pass-1 Lower Body & Arms',
        detail: 'Restores 12 lower + 8 arm rots -> prevents Constraint double-clamp',
        col: spineActive ? P.violet : P.muted,
        active: spineActive
      },
      {
        num: '9c',
        title: 'Gated Pass-2 updateWithConstraints(false)',
        detail: spineActive
          ? 'didSpineIkModifyBones() == true -> exact 1-pass eq (<=0.052 deg)'
          : 'SKIPPED (didSpineIkModifyBones == false): -7 us, -10 KB/tick',
        col: spineActive ? P.emerald : P.cyan,
        active: true
      }
    ];

    var availH = box.h - 26;
    var gapY = 9;
    var cardH = Math.floor((availH - gapY * (steps.length - 1)) / steps.length);
    var activeStepIdx = Math.floor((t * 1.4) % steps.length);

    ctx.save();
    for (var i = 0; i < steps.length; i++) {
      var st = steps[i];
      var cy = box.y + 2 + i * (cardH + gapY);
      var isLit = i === activeStepIdx;

      D.roundRect(ctx, x, cy, w, cardH, 7);
      ctx.fillStyle = isLit ? D.alphaColor(st.col, 0.18) : 'rgba(8, 13, 25, 0.72)';
      ctx.fill();
      ctx.strokeStyle = isLit ? st.col : D.alphaColor(st.col, st.active ? 0.55 : 0.25);
      ctx.lineWidth = isLit ? 1.8 : 1;
      ctx.stroke();

      // Step pill
      D.roundRect(ctx, x + 7, cy + Math.floor((cardH - 20) * 0.5), 26, 20, 4);
      ctx.fillStyle = D.alphaColor(st.col, 0.22);
      ctx.fill();
      ctx.font = '700 10px ' + FONT_MONO;
      ctx.fillStyle = st.col;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(st.num, x + 20, cy + cardH * 0.5 + 0.5);

      // Text lines
      var tx = x + 40;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.font = '700 11px ' + FONT_SANS;
      ctx.fillStyle = st.active ? P.text : P.muted;
      ctx.fillText(st.title, tx, cy + 5);

      ctx.font = '500 9.8px ' + FONT_MONO;
      ctx.fillStyle = st.active ? P.muted : D.alphaColor(P.muted, 0.7);
      ctx.fillText(st.detail, tx, cy + 21);

      // Connecting arrow to next step
      if (i < steps.length - 1) {
        var ax = x + 20;
        D.drawArrow(ctx, ax, cy + cardH + 1, ax, cy + cardH + gapY - 1, D.alphaColor(st.col, 0.7), 1.4, 5);
      }
    }

    D.drawBadge(
      ctx,
      box.x + box.w * 0.5,
      box.y + box.h - 20,
      spineActive
        ? 'Single-Pass Holonomy: 157.08 deg double-clamp -> <= 0.052 deg'
        : 'Spine Idle Gate: Pass-2 skipped (-6.6..7.4 us, -10,008 B/tick)',
      spineActive ? P.emerald : P.cyan,
      'center'
    );
    ctx.restore();
  }

  E.registerDemo({
    id: 9,
    slug: 'mod-9',
    shortTitle: 'Rigid 3D Smooth Spine',
    title: '9. Rigid 3D Smooth Spine (M2c) & Downstream Order',
    subtitle: '0.000000 mm stretch pure SO(3) Cosserat spine (S-bow + C-lean) & single-pass Constraint.kt holonomy',
    badge: 'Spine',
    hasRealCapture: true,
    hasSandbox: true,
    defaultMode: 'real',
    autoPlay: true,
    durationSec: { real: 12.0, sandbox: 10.0 },
    controls: [
      {
        id: 'bowDeg',
        type: 'slider',
        label: 'Forward Bow (S-bow)',
        modes: ['sandbox'],
        min: 0,
        max: 85,
        step: 1,
        default: 65,
        unit: 'deg'
      },
      {
        id: 'leanDeg',
        type: 'slider',
        label: 'Lateral Side-Lean (C-lean)',
        modes: ['sandbox'],
        min: -30,
        max: 30,
        step: 1,
        default: 15,
        unit: 'deg'
      },
      {
        id: 'showStockGhost',
        type: 'toggle',
        label: 'Show Stock Straight-Stick Ghost',
        modes: ['real', 'sandbox'],
        default: true,
        onLabel: 'Visible',
        offLabel: 'Hidden'
      }
    ],
    explainer: {
      physics: [
        'Stock SlimeVR forward kinematics hangs the skeleton down from the HMD along a straight torso stick. During deep forward bows (70.5 deg chest / 58.4 deg waist / 45.6 deg hip in 074153), that rigid stick lifts the pelvis (+6.62 cm) and floats the feet (+7.27 cm) off the floor. Earlier vertical-offset fixes (ClosedChain_v2_Y) stretched spine bones 82-99 mm and felt like an integrated spring, establishing Hard Law #1: pure SO(3) unit-quaternion rotations only (0.000000 mm bone stretch).',
        'AnalyticalSmoothSpine (M2c) replaces neural spines with a closed-form constant-arc-length 3D Cosserat spline combining a sagittal S-bow (monotone Fritsch-Carlson PCHIP, compliance [1.0, 1.0, 1.3, 1.2]) and a lateral C-lean (compliance Hermite [1.0, 1.5, 0.35, 1.5]), integrated via 2-point Gauss-Legendre quadrature with bottom-up C2 soft curvature limits and live FloorDamper.',
        'Downstream ordering is equally critical: running Pass-1 updateWithConstraints -> M2c -> Pass-2 updateWithConstraints without restoring pre-Pass-1 rotations causes non-idempotent Constraint.kt TWIST_SWING double-clamps up to 157.08 deg. Saving preConstraintArmLocalRots[32] (8 arm bones) and preConstraintSpineLowerLocalRots[48] (12 spine/lower bones) before Pass-1, restoring them after M2c, and gating Pass-2 on didSpineIkModifyBones() restores exact single-pass equivalence (<= 0.052 deg FP32 floor) while saving 6.6-7.4 us and 10,008 B/tick when idle.'
      ],
      whatToWatch: [
        'In Real Capture (074153, 74..86 s), watch t ~ 80.8 s (70.5 deg forward bow): Stock floats the left ankle +7.27 cm and lifts the hip +6.62 cm while M2c keeps feet grounded with spine length locked at 59.994 cm (0.0003 mm stretch).',
        'In Interactive Sandbox, sweep Forward Bow (0..85 deg) and Lateral Side-Lean (-30..+30 deg) to watch S-bow PCHIP + C-lean compliance deform rigidly at 0.000000 mm stretch.',
        'Drop Forward Bow and Side-Lean to 0 deg in Sandbox to watch step 9c switch to IDLE SKIP (didSpineIkModifyBones() == false).'
      ],
      codeRefs: [
        'AnalyticalSmoothSpine.kt:236-245, 516-937',
        'HumanSkeleton.kt:239, 249, 587-649, 1499-1884',
        'HeadingActuator.kt:1061-1120',
        'LegTweaks.kt:70-108, 404-668, 1243-1347'
      ],
      links: [
        { label: 'Ch 5: Actuator, Spine & Skeleton Output', href: '../design/05_actuator_spine_and_skeleton_output.md' },
        { label: 'Human Physics Guide', href: '../HUMAN_PHYSICS_GUIDE.md' },
        { label: 'System Architecture Index', href: '../README.md' }
      ]
    },
    init: function () {
      return { lastT: 0 };
    },
    onReset: function (state) {
      state.lastT = 0;
    },
    render: function (ctx, w, h, t, dt, state, api) {
      D.clear(ctx, w, h);
      state.lastT = t;
      var pad = 10;
      var gap = 10;
      var mode = api.getMode();
      var showStock = Boolean(api.getControl('showStockGhost'));

      if (mode === 'real') {
        var sp = api.signals && api.signals.smooth_spine;
        if (!sp || !sp.t_s) {
          D.panel(ctx, pad, pad, w - pad * 2, h - pad * 2, 'Smooth Spine M2c (074153)', 'Signal data unavailable');
          return;
        }
        var tCur = sp.t0_s + M.clamp(t, 0, sp.t1_s - sp.t0_s);
        var chTilt = M.sampleSeries(sp.t_s, sp.chest_tilt_deg, tCur);
        var waTilt = M.sampleSeries(sp.t_s, sp.waist_tilt_deg, tCur);
        var hpTilt = M.sampleSeries(sp.t_s, sp.hip_tilt_deg, tCur);
        var shF = M.sampleSeries(sp.t_s, sp.shark_foot_y_cm, tCur);
        var stF = M.sampleSeries(sp.t_s, sp.stock_foot_y_cm, tCur);
        var shH = M.sampleSeries(sp.t_s, sp.shark_hip_y_cm, tCur);
        var stH = M.sampleSeries(sp.t_s, sp.stock_hip_y_cm, tCur);
        var sLen = M.sampleSeries(sp.t_s, sp.shark_spine_len_cm, tCur);
        var footSaved = stF - shF;
        var hipSaved = stH - shH;

        var leftW = Math.round((w - pad * 2 - gap) * 0.42);
        var rightW = w - pad * 2 - gap - leftW;

        var bLeft = D.panel(
          ctx, pad, pad, leftW, h - pad * 2,
          'Side-View Rigid Spine (074153)',
          'bow=' + chTilt.toFixed(1) + ' deg | len=' + sLen.toFixed(3) + ' cm'
        );
        drawSideSkeletonComparison(
          ctx, bLeft, chTilt, waTilt, hpTilt,
          Math.max(0, footSaved), Math.max(0, hipSaved), sLen, showStock,
          'stretch: 0.0003 mm'
        );

        var topH = Math.round((h - pad * 2 - gap) * 0.52);
        var botH = h - pad * 2 - gap - topH;
        var rx = pad + leftW + gap;

        var bTop = D.panel(ctx, rx, pad, rightW, topH, 'Left Foot Height: M2c vs Stock (074153)', 'Peak lift saved: +7.27 cm');
        D.drawLegend(ctx, bTop.x + 48, bTop.y + 1, [
          { label: 'Stock Straight-Stick Foot Y (cm)', color: P.coral, dash: [5, 3] },
          { label: 'alpha/v2 M2c Foot Y (cm)', color: P.emerald }
        ], { maxW: bTop.w - 54, fontSize: 10 });
        var axF = D.axes(ctx, bTop, {
          xMin: sp.t0_s, xMax: sp.t1_s, yMin: -5, yMax: 25,
          xTicks: 6, yTicks: 5, yZeroLine: true,
          padTop: 22, padBottom: 26, padLeft: 46, padRight: 12,
          xLabel: 'Capture time (s)', yLabel: 'Foot Y (cm)'
        });
        D.drawSpanV(ctx, axF, 80.2, 81.6, '70.5 deg Bow', P.amber, { alpha: 0.14, yOffset: 16 });
        if (showStock) {
          D.plotCurve(ctx, axF, sp.t_s, sp.stock_foot_y_cm, { color: P.coral, width: 2.1, dash: [5, 3] });
        }
        D.plotCurve(ctx, axF, sp.t_s, sp.shark_foot_y_cm, { color: P.emerald, width: 2.5 });
        D.drawPlayhead(ctx, axF, tCur, tCur.toFixed(2) + 's', P.cyan);

        // Compute lift-saved series + flat spine length reference
        var footDiff = [];
        var hipDiff = [];
        for (var i = 0; i < sp.t_s.length; i++) {
          footDiff.push(sp.stock_foot_y_cm[i] - sp.shark_foot_y_cm[i]);
          hipDiff.push(sp.stock_hip_y_cm[i] - sp.shark_hip_y_cm[i]);
        }

        var bBot = D.panel(ctx, rx, pad + topH + gap, rightW, botH, 'Lift Eliminated (Stock - M2c) & Spine Rigidity', 'Spine = 59.994 cm (const)');
        D.drawLegend(ctx, bBot.x + 48, bBot.y + 1, [
          { label: 'Foot Lift Saved (cm)', color: P.coral },
          { label: 'Hip Lift Saved (cm)', color: P.cyan },
          { label: 'Bone Stretch (0.0003 mm)', color: P.emerald }
        ], { maxW: bBot.w - 54, fontSize: 10 });
        var axD = D.axes(ctx, bBot, {
          xMin: sp.t0_s, xMax: sp.t1_s, yMin: -1.5, yMax: 9.0,
          xTicks: 6, yTicks: 4, yZeroLine: true,
          padTop: 22, padBottom: 26, padLeft: 46, padRight: 12,
          xLabel: 'Capture time (s)', yLabel: 'Delta (cm)'
        });
        D.drawSpanV(ctx, axD, 80.2, 81.6, null, P.amber, { alpha: 0.10 });
        D.plotCurve(ctx, axD, sp.t_s, footDiff, { color: P.coral, width: 2.3, fillAlpha: 0.14 });
        D.plotCurve(ctx, axD, sp.t_s, hipDiff, { color: P.cyan, width: 2.0 });
        // Flat zero-stretch line
        D.plotCurve(ctx, axD, [sp.t0_s, sp.t1_s], [0, 0], { color: P.emerald, width: 1.8 });
        D.drawPlayhead(ctx, axD, tCur, '+' + Math.max(0, footSaved).toFixed(2) + 'cm', P.white);
        return;
      }

      // Interactive Sandbox mode (Module 9)
      var bowDeg = Number(api.getControl('bowDeg'));
      if (!isFinite(bowDeg)) bowDeg = 65;
      var leanDeg = Number(api.getControl('leanDeg'));
      if (!isFinite(leanDeg)) leanDeg = 15;
      var spineActive = bowDeg > 3 || Math.abs(leanDeg) > 2;

      var sLeftW = Math.round((w - pad * 2 - gap) * 0.47);
      var sRightW = w - pad * 2 - gap - sLeftW;

      // Analytic Stock straight-stick lift vs M2c Cosserat curve
      var bowRad = M.deg2rad(bowDeg);
      var synthLiftCm = Math.max(0, 9.6 * Math.pow(Math.sin(bowRad), 1.7));
      var bSLeft = D.panel(
        ctx, pad, pad, sLeftW, h - pad * 2,
        'M2c 3D Cosserat Spine Sandbox (S-bow + C-lean)',
        '59.994 cm | 0.000000 mm stretch'
      );
      drawSideSkeletonComparison(
        ctx, bSLeft, bowDeg, bowDeg * 0.80, bowDeg * 0.62,
        synthLiftCm, synthLiftCm * 0.91, 59.994, showStock,
        'stretch: 0.000000 mm'
      );

      // Compact Back View inset for lateral C-lean in top-left corner of left panel
      var insetW = Math.min(116, Math.round(bSLeft.w * 0.28));
      var insetH = Math.min(148, Math.round(bSLeft.h * 0.38));
      drawLateralLeanInset(ctx, bSLeft.x + 8, bSLeft.y + 26, insetW, insetH, leanDeg, showStock);

      var bSRight = D.panel(
        ctx, pad + sLeftW + gap, pad, sRightW, h - pad * 2,
        'HumanSkeleton Downstream Order & Pass-2 Gate',
        spineActive ? 'didSpineIkModifyBones() = true' : 'didSpineIkModifyBones() = false'
      );
      drawDownstreamOrderDiagram(ctx, bSRight, t, spineActive);
    },
    getDynamicCard: function (state, api) {
      var mode = api.getMode();
      if (mode === 'real') {
        return {
          title: 'Real 074153 Deep Forward Bow (70.5 deg Chest)',
          subtitle: 'AnalyticalSmoothSpine.kt (M2c) vs Stock Straight-Stick FK',
          badge: 'REAL CAPTURE',
          accent: P.emerald,
          summary: 'At 70.5 deg chest / 58.4 deg waist / 45.6 deg hip flexion, Stock straight-stick FK lifts the pelvis +6.62 cm and floats the ankle +7.27 cm off the floor. M2c curves smoothly across 5 rigid spine bones using pure SO(3) Rodrigues rotations with 0.0003 mm max stretch (59.994 cm total).',
          kv: [
            { k: 'Foot Lift Saved', v: '+7.27 cm' },
            { k: 'Pelvis Lift Saved', v: '+6.62 cm' },
            { k: 'Total Spine Length', v: '59.994 cm (locked)' },
            { k: 'Max Bone Stretch', v: '0.0003 mm (FP32 floor)' }
          ]
        };
      }
      var bowDeg = Number(api.getControl('bowDeg')) || 0;
      var leanDeg = Number(api.getControl('leanDeg')) || 0;
      var spineActive = bowDeg > 3 || Math.abs(leanDeg) > 2;
      var synthLiftCm = Math.max(0, 9.6 * Math.pow(Math.sin(M.deg2rad(bowDeg)), 1.7));
      return {
        title: spineActive
          ? 'M2c Active: Pure SO(3) + Single-Pass Constraint Equivalence'
          : 'M2c Idle Fast-Exit: Pass-2 Constraints Skipped',
        subtitle: 'preConstraintArmLocalRots[32] (8 bones) + preConstraintSpineLowerLocalRots[48] (12 bones)',
        badge: spineActive ? 'SO(3) ACTIVE' : 'IDLE SKIP',
        accent: spineActive ? P.emerald : P.cyan,
        summary: spineActive
          ? 'S-bow (' + bowDeg.toFixed(0) + ' deg) and C-lean (' + fmtSigned(leanDeg, 0) + ' deg) save ~' + synthLiftCm.toFixed(1) + ' cm of straight-stick lift at exact 0.000000 mm bone stretch. Restoring all 12 lower-body and 8 arm pre-Pass-1 rotations before Pass-2 eliminates 157.08 deg Constraint.kt double-clamps.'
          : 'When upright (wSm < 1e-6), M2c writes zero bones and didSpineIkModifyBones() returns false, skipping Pass-2 updateWithConstraints to save 6.6-7.4 us and 10,008 B/tick.',
        kv: [
          { k: 'Forward S-Bow / C-Lean', v: bowDeg.toFixed(0) + ' / ' + fmtSigned(leanDeg, 0) + ' deg' },
          { k: 'Bone Stretch', v: '0.000000 mm' },
          { k: 'Saved Pre-Pass-1', v: '8 arm + 12 spine/lower' },
          { k: 'Pass-2 Gate', v: spineActive ? 'RUN (<=0.052 deg eq)' : 'SKIP (-7 us, -10 KB)' }
        ]
      };
    },
    getMetrics: function (state, api) {
      var mode = api.getMode();
      if (mode === 'real') {
        return [
          { label: 'Foot Lift Eliminated', value: '+7.27 cm', note: '074153 @ 70.5 deg bow', color: P.emerald },
          { label: 'Pelvis Lift Saved', value: '+6.62 cm', note: 'vs Stock straight-stick', color: P.cyan },
          { label: 'Spine Bone Length', value: '59.994 cm', note: '0.0003 mm max stretch', color: P.emerald },
          { label: 'Supine Lying Gate', value: 'gNotLying = 0', note: '0 interference on 100657', color: P.violet }
        ];
      }
      var bowDeg = Number(api.getControl('bowDeg')) || 0;
      var leanDeg = Number(api.getControl('leanDeg')) || 0;
      var spineActive = bowDeg > 3 || Math.abs(leanDeg) > 2;
      return [
        { label: 'Bone-Length Stretch', value: '0.000000 mm', note: 'Hard Law #1: pure SO(3)', color: P.emerald },
        { label: 'S-Bow / C-Lean', value: bowDeg.toFixed(0) + ' / ' + fmtSigned(leanDeg, 0) + ' deg', note: 'PCHIP + compliance Hermite', color: P.cyan },
        { label: 'Pass-1 Save Buffers', value: '8 + 12 rots', note: '0 B/tick pre-allocated', color: P.violet },
        { label: 'Pass-2 Constraints', value: spineActive ? '1-Pass Eq' : 'Idle Skip', note: spineActive ? '<= 0.052 deg holonomy' : '-6.6..7.4 us, -10 KB', color: P.amber }
      ];
    }
  });
})();

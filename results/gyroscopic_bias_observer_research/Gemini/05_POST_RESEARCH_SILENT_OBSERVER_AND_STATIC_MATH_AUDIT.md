# 05. Post-Research Audit: Silent Observer Prototype & Static-Only Pure-Math Completeness

- **Date:** 2026-12-15
- **Audited Revisions (Read-Only):**
  - Shipping server baseline: `SlimeVR-Server alpha/v2 @ c022b153c` (`SeatedLyingDriftEstimator.kt`, `HeadingActuator.kt`)
  - Workbench baseline: `SHARK main @ dcb86d3` ([Gemini Archive](README.md), [ChatGPT Archive](../ChatGPT/README.md))
  - Frozen ChatGPT post-research silent-observer prototype and validation archive (built on `SlimeVR-Server @ bf8715616`, `SHARK @ ca68b1c`; `194` JVM runs, `120,628` block rows, `1,184` score rows, `184` event rows)
- **Verification Basis:** Line-by-line code forensics over the prototype patches (`QuietLegObserver.kt`, actuator handoff amendment) vs Gemini Channel B ([03_SHADOW_OBSERVER_AND_ARCHITECTURE_PROPOSAL.md](03_SHADOW_OBSERVER_AND_ARCHITECTURE_PROPOSAL.md)), independent Python verification over all validation CSVs, block logs, synthetic injection/fixture scripts, and raw `.slimebin` `40 ms` angular speeds, plus exact equation-level simulation of shipping `SeatedLyingDriftEstimator.kt @ c022b153c`.

---

## Executive Verdict

### 1. Why ChatGPT's Silent Observer Prototype Failed - Unified Verdict vs Gemini Channel B

**Deployment call:** We **agree 100%** with ChatGPT's decision to leave its prototype silent and **NOT** ship it.

**Why it failed (exact separation):** ChatGPT's validation harness (`inject.py`, `fixture.py`, `metrics.py`) is algebraically clean and byte-verified (`56/56` silent parity, `<= 1.31e-5 deg` rotation / `<= 3.90e-6 m/s^2` accel transport). Its near-zero net win was **NOT** caused by broken injection math, nor does it prove a theorem against all classical estimators. Instead, it is an exact **50/50 split** between:

1. **Five concrete prototype implementation/wiring flaws + 3x test-pool dilution** that crippled the prototype's own attenuation duty cycle down to **`10.5% - 12.0%`** even on calm `031027` (`24/24` stop/reverse vetoes killed early by single-fidget or RLS-decay `ev = -2` invalidations; dead `15 s` vs 3-block vote-release race; STFT post-veto censoring + invalidation on reversals; 6-block horizon making Gemini's flagship `031027 L_TH` `+0.54 dpm` VQF lock mathematically unreachable; architectural placement bug after `outOnlineDeltaDeg7` causing the `+2.270 deg` jump; and `2/3` of the held-out pool actively fidgeting with `entry_dpm = 0` on `7/12` slots).
2. **Three genuine physical & control walls** that apply equally to **BOTH** ChatGPT's prototype and Gemini's earlier offline Channel B ([03_SHADOW_OBSERVER_AND_ARCHITECTURE_PROPOSAL.md](03_SHADOW_OBSERVER_AND_ARCHITECTURE_PROPOSAL.md)):
   - **Exact `w || g` matched chair-swivel vs bias-stop identity:** A single-IMU leg-only observer cannot distinguish a `+3 -> 0 dpm` VQF lock from `+3 dpm` continuing bias plus `-3 dpm` chair swivel (`0.000000 deg` quaternion difference, `<= 2.59e-4 m/s^2` accel), causing `-3.91 deg/leg` false withholding on `swivel`/`gaze` controls.
   - **Entry-error cancellation trap:** Because `SeatedLyingDriftEstimator` lags behind during a cold start or ramp, stopping a stale rate reduces *incremental* drift on `4/4` legs while worsening *short-horizon* absolute MAE until error crosses zero at `~5+ min`.
   - **Warm `ICM-45686` stillness sparsity & tiny headroom:** `14,963` fidget-rejected vs `3,893` admitted leg blocks across 8 clean sessions; total `noSeat` headroom across 8 clean clips is only `4.5417 -> 4.4695 deg`.

**Unified conclusion:**
- On **warm calibrated `ICM-45686`**, a standalone legs-only Kill-Only Silent Observer is **genuinely marginal and NOT worth shipping**: even after fixing all 5 prototype bugs, the rare long-sit VQF-lock upside (`031027`) is too narrow relative to the `w || g` slow-chair-swivel hazard and short-sit entry-error trade-off.
- On **`2x-10x` / thermal-warmup / VQF-lock IMUs (`BMI270`, `BNO085`, cold startup)**, the non-stationarity problem is real and large (`+17..+33.5 deg` false pull on `+5 -> 0 dpm` rest-lock; `+15.8 deg` overshoot on `2x` thermal warmup), **but the right classical fix is NOT bolting an external veto wrapper onto a calcified `TAU_FORGET_S = 3600 s` RLS - it is fixing precision calcification, the `10.0 dpm` STFT cliff, and STFT reversal censoring directly inside `SeatedLyingDriftEstimator` itself.**

---

### 2. Pure-Math Completeness on Static-Only Data

- **Shipping `SeatedLyingDriftEstimator.kt @ c022b153c` ALREADY solves steady `2x-10x` (`+2..+9.5 dpm`) quiet-sit bias directly from `blk5` alone** (zero `SVF4` anchors needed), cutting `5 min` seated drift by **`76.0% - 88.9%`** (`10 min` by **`82.9% - 93.5%`**), while intentionally deadbanding warm `ICM-45686` (`<= 0.60 dpm`).
- **Pure-math static-only DSP, windowing, and multi-tracker static arrays ARE genuinely exhausted:** Boxcar is uniquely zero-net-sway cancelling (integration-by-parts); Hann (`-2.63 dpm` flip & `+14.55 dB` gap collapse), Lag-2 Hadamard (`0.25 Hz` `1.633x` resonance), `EMD/VMD/SSA/ICA` (`< 0.03 Hz` overlap), `200 Hz` oversampling (`0.11%` colored-clutter CRLB), and static multi-tracker arrays (`w || g` Laplacian `0.000`, `rank <= 2` on `100%` of 5-min quiet pairs, `rank <= 3` co-tilt nullspace, 3-DOF torso wall) are all proven closed (see [01_PHYSICAL_LIMITS_AND_LITERATURE.md](01_PHYSICAL_LIMITS_AND_LITERATURE.md) and [LESSONS_LEARNED.md](../../../LESSONS_LEARNED.md)).
- **Only TWO genuinely open classical math angles remain** - both targeting **`2x-10x` / thermal-warmup / `BMI270` / `BNO085`**, NOT warm `ICM-45686`:
  1. **Inside `SeatedLyingDriftEstimator` (static / non-stationary):** Fix the 4 code-verified ceilings in `c022b153c` (bounded-precision directional random-walk `Q_b` to stop `a = 43..70 dpm^-2` calcification and Huber lock-in on VQF rest-lock / thermal warmup, raise `STFT_CONST_BIAS_MAX_DPM` above `10.0 dpm`, and decouple STFT step-censoring on reversals) - strictly under a dual gate (`0` harm on warm `ICM-45686` + matched-turn vs bias-stop control).
  2. **Nikki's two-anchor bracketed quiet-interval variant (motion-bracketed, NOT static-only):** Recorded in the post-research follow-up note (item 4) and [LESSONS_LEARNED.md](../../../LESSONS_LEARNED.md) Sec 27 (Allan-SNR deadband `SNR > 2.5..4.0`, `~2.2 dpm` floor). Genuinely untested in closed loop; uses bracketing `BgRef` motion anchors (separating already-unapplied lag, posture `g_pcb`, and resets) to cover `3-10 dpm` active-kneel / fidgety gaps where `blk5 = 0`, while holding warm `ICM-45686` (`-0.04` gap-to-gap correlation) at `0.00 deg`.
- **Hard ML vs Classical Physics Boundary:**
  - **Wall Type B (Algebraic Blind Spots):** `w || g` chair swivel vs common bias, bias stop vs matched opposite turn, dead-still 3-DOF torso twist, unexcited orthogonal `b_perp`, and lying shoulder concealment. **NO algorithm - neither classical math NOR any ML/neural network - can break Wall Type B** from current fused quaternions + accel without a new physical observable (`BMM350` stationary differential mag, IMU die temperature `T_die`, or raw chip gyro + firmware VQF rest-lock flag).
  - **Wall Type A (Biological Clutter Floor, `0.1-0.8 dpm` warm `ICM-45686`):** Classical math is already at the colored-clutter CRLB. ML can only attempt posture/waveform habit priors (carrying `TinyOri`/`RigidPIP` cross-wearer lounging risk) and still cannot cross Wall Type B.

---

## Part 1: Forensic Audit of ChatGPT's Silent Observer Prototype

### 1.1 Exact Prototype Mechanics vs Gemini Offline Channel B

ChatGPT implemented `QuietLegObserver.kt` (`190 L`, `0 B/tick` alloc, sign- and unit-correct) strictly on **legs `slots 3..6`** in **Kill-Only** mode (omitting torso `0..2`, arms `7..8`, and Gemini's Stage 2 `M3LO+CNF` Confirm-First carry-in).

| Mechanism | Gemini Offline Channel B ([03](03_SHADOW_OBSERVER_AND_ARCHITECTURE_PROPOSAL.md)) | ChatGPT Prototype (`QuietLegObserver.kt`) | Forensic Classification |
|---|---|---|---|
| **Architecture & Slots** | Stage 1 `LIVE+K2_3W` (Kill-Only) + Stage 2 `M3LO+CNF` (Confirm-First); slots `0..6`. | **Kill-Only only**; **legs `3..6` only**. | Intentional narrowing. (Explains `0` delta on constant `+1/+2/+3 dpm` runs.) |
| **Block Admission** | `blk5` (`>= 107/125` wireless fill, `<= 12`-bin gaps). | Post-quiet, post-slouch, **post-STFT**, AND **`125/125` exact fill** (`nFresh == 125 && nG == 125`); any miss calls `invalidate()`. | **Over-narrowing + Censoring Bug** (breaks wireless/BNO085 & censors reversals). |
| **Forecast `r` (`H1`)** | Live shrunk `estDriftDpm` (`sd_est`). | Raw unshrunk `dot(g_bar, xCur_prev)` from pre-solve snapshot at prior block (`2`-block / `10 s` lag; 1st block unscored). | Valid anti-leakage fix, adds `+5 s` mandatory dead-time after every reset. |
| **Scale & CUSUM** | Fixed `V = 1.0`, unclipped infinite-horizon pooled `S_kill >= 2.0`, re-enable `>= 3.0`, no expiry. | `V = 1.0 + v` (`g^T aInv3x3 g`), clipped `[-1, +1]`, **6-block (`30 s`) max-suffix**, separate `zero`/`reverse`, **`15.0 s` expiry**. | **6-block cap + `(1 + v)` kills low/moderate VQF locks** (`|r| < 0.93..1.19 dpm` unreachable). |
| **Consistency Gate** | None. | `consistent(raw, ref)`: `|raw - ref| <= max(0.60, |ref|/3)` checked every tick against live-updating `xCur`. | **Self-invalidating closed-loop bug** (ordinary RLS decay cancels active vetoes mid-event). |
| **Actuator Layer** | Inside `SeatedLyingDriftEstimator` (causal). | Scales `outDeltaAppliedDeg[3..6]` **AFTER** copying `outOnlineDeltaDeg7`. | **Architectural wiring bug** (causes `+2.270 deg` `clearBackgroundDelta` jump & `blendBody` pull-back). |

### 1.2 Five Concrete Implementation / Wiring Flaws Found

1. **Self-Invalidating RLS Decay Loop (`QuietLegObserver.kt:338-339, 361, 415-419`):** `QuietLegObserver` freezes `reference = raw_0` while `SeatedLyingDriftEstimator` keeps assimilating the new `0` or `-r` blocks into `xCur`. As soon as RLS pulls `raw` down by `33%` (e.g. `+2.0 -> +1.33` or `+3.0 -> +2.0 dpm`), `!consistent(raw, reference)` calls `invalidate()`, immediately snapping `weight: 0 -> 1`, wiping CUSUM, and leaking full wrong-direction correction for `15+ s` while re-arming. This directly caused `PairProbe.java`'s three separate suppression events and two intervening cancellations on `+2 -> -2 dpm`.
2. **Single-Fidget `ev = -2` Invalidation + `15 s` Re-Arming Wall (`QuietLegObserver.kt:358-366, 399-402`):** Any single rejected `blk=1` fidget, partial `4.92 s` block, `dt > 40 ms` tick, or `nFresh < 125` increments `epoch`, snaps `weight = 1.0`, clears scores, and requires **3 uninterrupted `5.00 s` blocks** (`blk2` warm -> `blk3 s0=1` -> `blk3 s0=2`, `>= 15 s`) to re-fire. Across all `24` triggers on `031027` `stop` (`11`) and `reverse` (`13`), **`24/24` were killed by `ev = -2` (`0` smooth `ev = -1` releases)**, slashing attenuation duty cycle to **`12.0%`** (`130.5 / 1,087.9 s`, `2.43 / 24.25 deg`) on `stop` and **`10.5%`** (`77.0 / 731.9 s`) on `reverse`, leaving `031027 L_TH` un-vetoed for **`190 s` straight** after a single fidget at `1468.33 s`, and preventing the lone eligible held-out leg (`032604 L_TH`) from firing (`7/10` admitted blocks wasted as `blk=2` warm blocks).
3. **`15.0 s` Expiry vs 3-Block Vote-Release Race (`QuietLegObserver.kt:362, 433, 454`, `SeatedLyingDriftEstimator.kt:903, 1327, 1343`):** Clipped `releaseScore >= 3.0` needs `>= 3` blocks (`15.0 s`), but `step()` checks `now - lastAgainst > 15.0` **before** `integrateBins() -> close()` closes block #3. On any real `160-200 Hz` recording where `remaining > 0` or FP64 `dt` sum exceeds `15.0` by 1 ULP, `invalidate()` fires before block #3 scores - making smooth vote-release dead code (`SilentObserverTest.kt:546` had to use binary-exact `64 Hz` to test it).
4. **STFT Post-Veto Censoring + Hard Invalidation (`SeatedLyingDriftEstimator.kt:910-930, 1090-1109`):** On `+-3 dpm` reversals (`|wyBlkMean| > 2.0 dpm`), the `6 dpm` transition inside the `60 s` STFT ring pushes `halfDiff` (`4..6 > 3.5 dpm`) and `ratioDcAcPost > 0.40`, tripping STFT veto. Because `observer.close()` runs post-STFT and treats `!admitted` as `invalidate()`, STFT both censors **`9` consecutive blocks (`+55.0 s`, `12.49 -> 67.49 s`)** on the noiseless `flip`/`spin` fixture AND wipes any active veto. (On noisy real `031027 reverse`, AC leg noise kept `denom > 1` so `3/4` legs avoided STFT censoring and triggered faster than `stop`: `29.69 s` vs `51.91 s`.)
5. **6-Block (`30 s`) Horizon + `(1 + v)` Floor & Architectural `online` vs `applied` Wiring Bug:**
   - Reaching `2.0` in 6 blocks requires mean `LLR >= 0.333/block` -> `|r| >= sqrt(0.5705 * (1 + v))` = **`0.755 dpm`** at `v = 0` and **`0.93..1.19 dpm`** at typical `v = 0.5..1.5 dpm^2`. Gemini's flagship real VQF lock (`031027 L_TH`, `+0.54 dpm`, caught in `132 s` by infinite-horizon CUSUM) is mathematically unreachable (`031027 L_TH longSit`: `noSeat` saved `-3.033 deg` while active withheld `0.00497 deg` for `1.01 s`; only `149 / 3,893 = 3.83%` of clean Eq0 leg blocks were scored).
   - Applying causal `QuietLegObserver` suppression *after* copying `outOnlineDeltaDeg7` (`SeatedLyingDriftEstimator.kt:1316-1331`) disguised a purely causal seated suppression as a `BgRef` delta (`applied - online`). That directly caused (a) the `+2.270 deg` jump in `clearBackgroundDelta()` (`online.copyInto(applied)`), (b) a hidden live-replay bug where `blendBody()` (`liveMean[k] = online[k]`) pulls `applied` back toward unsuppressed `online` on stand-up, and (c) the separate handoff amendment's `0.284 deg` residual (its 3rd array `legFallback` diverges from `applied` through nonlinear `proposal()` and unboosted vs boosted `fastStep()` at `HeadingActuator.kt:1165`). Suppressing upstream of `outOnlineDeltaDeg7` fixes all three at `0.000 deg` while preserving [CHECKLIST.md](../../../engineering_review/CHECKLIST.md) `L1.11`.

---

## Part 2: Forensic Audit of the Validation Matrix

### 2.1 Why the Primary 3-Recording Eq0 Table Barely Budged

Direct Python verification over the validation CSVs, block logs, and raw `.slimebin` `40 ms` angular speed (`imu.raw_rot`) explains every number in the headline table:

| Profile (Eq0 `after`, `300 s`, 3 clips) | Paired `twMean` MAE (`base -> active`) | `common` Delta | Elig / Det (`12` slots) | Vetoes | `blk3` Scored | Atten (`s`) | Withdrawn (`deg`) | Exact Root Cause |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `one` (`+/-1 dpm`) | `6.533 -> 6.533` (`-0.0004`) | `0.000000` | `0 / 0` | `0` | `31` | `0.0` | `0.000` | Negative control: Kill-Only legitimately took `0` actions; `-0.0004` is clean-run `0.004967/12` pairing offset. |
| `two` (`+/-2 dpm`) | `12.732 -> 12.731` (`-0.0004`) | `0.000000` | `0 / 0` | `0` | `80` | `0.0` | `0.000` | Negative control (`0` actions; `SeatedLyingDriftEstimator` already tracks `+2 dpm`). |
| `continue` (`+/-3 dpm`) | `18.846 -> 18.846` (`-0.0004`) | `0.000000` | `5 / 0` | `0` | `77` | `0.0` | `0.000` | Negative control (`0` false triggers on calm `031027` where `|r|` reached `3.15 dpm`). |
| `warm` (`4 -> 0.5 exp`) | `14.105 -> 14.111` (`+0.0063`) | `+0.0067` | `0 / 0` | `1` | `80` | `5.0` | `0.091` | `1` brief `5 s` veto (`031027 L_SH`); RLS tracks slow decay without crossing `2.0` score. |
| `warm2` (`8 -> 1.0 exp`) | `27.942 -> 27.941` (`-0.0004`) | `0.000000` | `0 / 0` | `0` | `80` | `0.0` | `0.000` | `0` actions in `after`; in `late` (`2101..2361 s`), `R_SH` lost `+1.038 deg` via entry-error cancellation. |
| `stop` (`+/-3 -> 0`) | `12.069 -> 12.125` (`+0.0567`) | `+0.0569` | `5 / 4` | `11` | `65` | `130.5` | `2.431` | **3x dilution (`004611`/`032604` fidgeting)** + **`12%` duty cycle (`ev=-2`)** + **entry-error cancellation** (`\|change\|` improved `5.92->5.31` on `4/4` `031027` legs; `L_TH late` won `-2.183 deg` after crossing zero). |
| `reverse` (`+/-3 -> -/+3`) | `6.553 -> 6.519` (`-0.0335`) | `-0.0336` | `5 / 4` | `13` | `39` | `77.0` | `1.736` | **3x dilution** + **`10.5%` duty cycle (`ev=-2`)** + veto-only (`w in [0,1]`) cannot flip sign (`031027 L_TH` won `-0.521 deg`, other 3 legs crossed zero later). |

- **Raw physical verification of the 2 inert held-out clips:**
  - `004611 [30..630.3 s]`: raw `40 ms` leg `|w|` median **`2.85..4.58 dps`** (`p90 = 13.2..17.6 dps`), so `463/480` (`96.5%`) `blk5` blocks were legitimately rejected by `wxz < 1.2 dps`, giving **`0.0 s` offered** and **`0` scored**.
  - `032604 [800..1402.7 s]`: raw `40 ms` leg `|w|` median **`2.44..7.55 dps`** (`p90 = 19.5..59.2 dps`), `429/481` (`89.2%`) rejected, `3/4` legs had `entry_dpm = 0.00`, and the lone eligible leg (`L_TH`, `+0.88 dpm`) had `7/10` admitted blocks wasted as `blk=2` epoch-reset warm blocks.
  - Thus **100% of primary-window vetoes (`24/24`) came from calm `031027` (`med |w| = 0.23..0.59 dps`) alone**, immediately dividing any effect by `3` in the pooled table.
- **Controlled `100 Hz` fixture & 17 turn controls:**
  - All fixture numbers are 100% verified: exact `w || g` single-IMU identity (`fixture` stop vs `swivel`/`gaze` matched turn -> identical `12.49 s` lag, `-4.411 -> -0.501 deg`, `swivel`/`gaze` exit `3.786 -> 7.696 deg`), entry-error cancellation (`fixture` time-mean `1.123 -> 1.827 deg` despite `|chg| 4.411 -> 0.501 deg`), and 9-block STFT censoring on noiseless `flip`/`spin` (`+55.0 s`).
  - Across 8 clean Eq0 sessions (`94,209` valid leg-seconds): `14,963` rej / `3,893` adm / `149` scored (`3.83%`) / `6` triggers (`22.44/8,766.9 s`, `0.0837 deg` max offset, `ref_MAE 4.5417 -> 4.5414` vs `noSeat 4.4695`). Across 17 frozen turn intervals (`43` traces): only `6/43` traces (`29.97 s`) had offered steps and **`0` scored** (missing safety coverage, not proof of turn safety).

---

## Part 3: Pure-Math Completeness Audit of Static-Only Data (`SeatedLyingDriftEstimator.kt @ c022b153c`)

### 3.1 What Shipping `SeatedLyingDriftEstimator.kt @ c022b153c` Already Achieves

Exact equation-level audit corrects an important misconception: **shipping `SeatedLyingDriftEstimator` does NOT need `SVF4` anchors to track `2x-10x` quiet-sit bias.** `accumulateStaticBias` (`L964-996`) updates `b_pcb` directly from `blk5` (`0.1528 dpm^-2` per `5 s` block), `wySubRmsDps < 0.90 dps` (`54 dpm`) passes all rates up to `18 dpm`, and `isStationaryConstantBias` (`L891-898`) explicitly exempts steady DC bias up to `10.0 dpm` from STFT slow-turn veto:

| Regime (Exact `SeatedLyingDriftEstimator.kt @ c022b153c`, `0.25 Hz` breathing, zero `SVF4`) | `blk5` Admitted | STFT Vetoes | `5 min` True vs Residual (`Cut`) | `10 min` Residual (`Cut`) | Behavior |
|---|---:|---:|---:|---:|---|
| **Warm `ICM-45686` (`0.1-0.6 dpm`)** | `120/120` | `0` | `0%` cut | `0%` cut | Intentionally deadbanded by `DB_FLOOR_DPM = 0.60`. |
| **Warm `ICM-45686` (`0.8 / 1.0 dpm`)** | `120/120` | `0` | `4.0->2.96` (`25.9%`) / `5.0->2.82` (`43.7%`) | `33.7%` / `53.2%` | Conservative shrinkage near clutter floor. |
| **Constant `+2.0 dpm` (`2x`)** | `120/120` | `0` | `10.00 -> 2.40 deg` (**`76.0%`**) | `3.42 deg` (**`82.9%`**) | Cleanly tracked from `blk5` alone. |
| **Constant `+5.0 dpm` (`5x`)** | `120/120` | `0` | `25.00 -> 2.96 deg` (**`88.2%`**) | `3.64 deg` (**`92.7%`**) | Cleanly tracked (`isStationaryConstantBias = true`). |
| **Constant `+8.0 dpm` (`8x`)** | `120/120` | `0` | `40.00 -> 4.45 deg` (**`88.9%`**) | `5.20 deg` (**`93.5%`**) | Cleanly tracked (`isStationaryConstantBias = true`). |
| **Constant `+9.5 dpm` (`9.5x`)** | `120/120` | `0` | `47.50 -> 5.34 deg` (**`88.8%`**) | `6.16 deg` (**`93.5%`**) | Cleanly tracked (`98.6-99.6%` steady-state unshrunk). |
| **Constant `+10.5 / +15.0 dpm`** | **`3/120`** | **`117`** | `52.5->28.18` (`46.3%`) / `75.0->46.69` (`37.7%`) | `46.0%` / `37.3%` | **Hard STFT cliff (`L112, L892`):** `97.5%` vetoed after `20 s`. |
| **VQF rest-lock (`+5 -> 0` / `+8 -> 0 dpm` after `5-10 m`)** | `120/120` | `0` | **`+17.0..+22.8` / `+31.1 deg` FALSE pull** | **`+25.8..+33.5` / `+49.6 deg`** | **Precision calcification (`tau=3600 s`) + Huber `3.5 dpm` lock-in.** |
| **Thermal warmup (`1x: 4->0.5` / `2x: 8->1 dpm`, `tau=300 s`)** | `240/240` | `0` | Good first `5 m` (`-0.26 / -1.43 deg`) | `20 m` rem `-10.55 / -26.34 deg` | **Late overshoot `[10..20 m]`: `+6.27 deg` (`1x`) / `+15.83 deg` (`2x`).** |
| **Bias reversal (`+3 -> -3 dpm`)** | `9` vetoed | `9` | `45 s` blindfold (`+2.82 -> +2.64 dpm`) | Slow recovery | **`60 s` STFT step-censoring (`halfDiff > 3.5`, `ratioDcAcPost > 0.40`).** |
| **Active kneel / fidgety sit (`blk5 = 0`) & upright `HOLD`** | `0` | `0` | **`0.00 deg` applied** | **`0.00 deg` applied** | **`recentStatic <= 360 s` (`L196, L1255`) & `seatedPosture` lock.** |

### 3.2 Five-Axis Completeness Audit: Exhausted vs Open Pure-Math Angles

1. **Single-channel static DSP / windowing (EXHAUSTED):**
   - Uniform `5 s` boxcar is mathematically *uniquely* zero-net-angle sway-cancelling (integration-by-parts); any `<= 10 s` taper reaching `-31 dB` over `[0.20, 0.40] Hz` (Hann) flips non-periodic sway (`232252 WAIST +2.646 -> -2.632 dpm`) and suffers `+14.55 dB` stopband collapse on a single permitted `12`-bin (`0.48 s`) wireless gap.
   - Lag-2 Hadamard resonates (`1.633x`, `5.4x` RLS variance) with `0.25 Hz` breathing aliased to `0.05 Hz`.
   - Single-channel decompositions (`EMD`, `VMD`, `SSA`, `CiSSA`, wavelets, `ICA`, `SOBI`) cannot separate `< 0.03 Hz` DC gyro bias from slow turns; `10 -> 200 Hz` adds `< 0.11%` under colored `< 0.5 Hz` biological clutter.
2. **Multi-tracker static array coherence (EXHAUSTED for absolute yaw):**
   - Exact `w || g` chair-swivel nullspace (`0.000` Laplacian eigenvalue); rigid co-tilt pairs have `rank <= 3` (`b_A - C b_B` 3-DOF nullspace); `100%` of real 5-min quiet pairs have `rank <= 2` (`eig2/eig1 = 0.0036`); staggered `blk5` (`1.12 s`) flips rate signs (`+5.56 -> -8.74 dpm`); real differential torso twist (`0.98..12.53 deg`) swamps `0.2-1.0 dpm` bias (ChatGPT's earlier quiet-drift study: `2.148` HOLD vs `2.069..2.220 dpm` across 56 pair-minutes). Can only serve as limited FDI without blame attribution (`84.4%` ambiguous).
3. **OPEN CLASSICAL DIRECTION A - Fixing Non-Stationarity Inside `SeatedLyingDriftEstimator` (`2x-10x` / thermal / VQF-lock):**
   - Rather than shortening global scalar `TAU_FORGET_S` (which erases multi-posture 3D `b_pcb` memory and regressed Stage 3B `ER-RLS` `41.55 -> 43.80 deg`), use **directional process noise / bounded per-axis precision (`P_{k|k-1} = P_{k-1} + Q_b dt`, capping `a_obs` strictly along actively measured `g_pcb` while keeping unmeasured orthogonal axes slow)**, align `STFT_CONST_BIAS_MAX_DPM` (`10.0`) with `CAP_RATE_DPM`/`BLK_MAX_WY_ABS_DPM`, and decouple STFT step-censoring on reversals.
   - **Mandatory gate if ever tested:** `0` harm on warm `ICM-45686` AND explicit evaluation of the matched-turn (`swivel`/`gaze`) vs bias-stop trade-off (since any faster forgetting trades bias-stop speed against slow-swivel absorption).
4. **OPEN CLASSICAL DIRECTION B - Nikki's Two-Anchor Bracketed Quiet-Interval Variant (Motion-Bracketed, NOT Static-Only):**
   - Recorded in ChatGPT's post-research follow-up note (item 4) and [LESSONS_LEARNED.md](../../../LESSONS_LEARNED.md) Sec 27 (Allan-SNR deadbanded anchor-to-anchor 3D PCB bias, `SNR > 2.5..4.0`, `~2.2 dpm` rate floor).
   - **Why it is genuinely untested in closed loop:** Shipping `feedSvfAnchors` uses noisy `Svf4` (not `BgRef`), Huber-crushes `> 6 deg` gap drifts (`SVF_HUBER_DELTA_DEG = 6.0`), loses `b_pcb` precision to `b_walk` collinearity during walking (`0.03 dpm^-2` over `6 min`), and blocks application during `blk5 = 0` kneels (`recentStatic <= 360 s`).
   - **Honest regime expectation:** Near-zero upside on warm `ICM-45686` (`-0.04` gap-to-gap correlation; ChatGPT's peak-selection study removing `023041` left `2/679` calls, both losses), **genuinely promising** on `3-10 dpm` (`BMI270` / cold) IMUs across active kneels and fidgety sits where `blk5 = 0`.
5. **Unbreakable Wall Type B vs Statistical Wall Type A (Where Neither Math Nor ML Can Cross):**
   - **Wall Type B (Algebraic Nullspaces - NEITHER classical math NOR ML/neural models can break from current fused-quat + accel streams):**
     1. Steady `w || g` chair swivel vs common-mode gyro bias (`dg/dt = 0`, `a_c ~ 1.7e-8..4.2e-7 m/s^2`).
     2. VQF rest-lock stop (`+b -> 0`) vs matched opposite turn (`+b` bias + `-b` swivel): bit-identical post-fusion IMU rotations.
     3. Dead-still 3-DOF torso/spine twist (zero instantaneous rotational equality across `HIP -> WAIST -> CHEST`).
     4. Unexcited orthogonal 3D PCB axis (`b_perp`, 2D nullspace perpendicular to `g_pcb`).
     5. One-way lying shoulder-concealment (`5 deg` / `17 mm` scapular shift hides `10 deg` chest yaw to `< 1 mm`).
     - *Only new physical observables break Wall Type B:* **`BMM350` stationary differential magnetometer hold**, **IMU die-temperature `T_die(t)` feedforward**, or **firmware VQF rest-lock event flag + raw chip gyro**.
   - **Wall Type A (Biological Clutter Floor - `0.1-0.8 dpm` warm `ICM-45686`):**
     - Classical math sits at the colored-clutter CRLB. An ML/neural model cannot break Wall Type B, and inside Wall Type A can only attempt posture/waveform habit priors - carrying the exact cross-wearer lounging generalization risk already observed in `TinyOri` and `RigidPIP`.

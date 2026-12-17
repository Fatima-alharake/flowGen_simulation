/* FlowSR Static Web App — Client-Side ONNX Runtime Web Inference */

const MODEL_PATHS = {
  cvae_physics_tuned_real: "models/cvae_physics_tuned_real.onnx",
  cvae_baseline: "models/cvae_baseline.onnx",
  unet_baseline: "models/unet_baseline.onnx",
};

const sessionCache = {};
let samplesData = [];
let currentSample = null;
let lastResult = null;

// DOM Elements
const sampleSelect = document.getElementById("sampleSelect");
const fileUpload = document.getElementById("fileUpload");
const modelSelect = document.getElementById("modelSelect");
const fieldMode = document.getElementById("fieldMode");
const mcGroup = document.getElementById("mcGroup");
const mcSlider = document.getElementById("mcSlider");
const mcValue = document.getElementById("mcValue");
const runBtn = document.getElementById("runBtn");
const statusText = document.getElementById("statusText");

// Colorbar gradients
const VIRIDIS_STOPS = [
  [68, 1, 84],
  [59, 82, 139],
  [33, 145, 140],
  [94, 201, 98],
  [253, 231, 37],
];

const RDBU_STOPS = [
  [5, 48, 97],
  [67, 147, 195],
  [247, 247, 247],
  [214, 96, 77],
  [103, 0, 31],
];

function sampleColormap(t, stops) {
  const clamped = Math.max(0, Math.min(1, t));
  const scaled = clamped * (stops.length - 1);
  const idx = Math.floor(scaled);
  const frac = scaled - idx;
  const c0 = stops[idx];
  const c1 = stops[Math.min(idx + 1, stops.length - 1)];
  return [
    Math.round(c0[0] + frac * (c1[0] - c0[0])),
    Math.round(c0[1] + frac * (c1[1] - c0[1])),
    Math.round(c0[2] + frac * (c1[2] - c0[2])),
  ];
}

function setColorbarCSS(el, stops) {
  const cssStops = stops.map((c, i) => `rgb(${c[0]},${c[1]},${c[2]}) ${(i / (stops.length - 1)) * 100}%`);
  el.style.background = `linear-gradient(to right, ${cssStops.join(", ")})`;
}

// Box-Muller standard normal
function randn() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

// PyTorch-compatible bicubic interpolation (align_corners=False, a=-0.75)
function cubicWeight(x) {
  const a = -0.75;
  const ax = Math.abs(x);
  if (ax <= 1.0) {
    return (a + 2.0) * ax * ax * ax - (a + 3.0) * ax * ax + 1.0;
  } else if (ax < 2.0) {
    return a * ax * ax * ax - 5.0 * a * ax * ax + 8.0 * a * ax - 4.0 * a;
  }
  return 0.0;
}

function bicubicUpsample(field, c, h, w, scale = 4) {
  const outH = h * scale;
  const outW = w * scale;
  const out = new Float32Array(c * outH * outW);

  const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

  for (let ch = 0; ch < c; ch++) {
    const inOff = ch * h * w;
    const outOff = ch * outH * outW;
    for (let oy = 0; oy < outH; oy++) {
      const sy = (oy + 0.5) / scale - 0.5;
      const iy = Math.floor(sy);
      const fy = sy - iy;
      const wy = [cubicWeight(fy + 1), cubicWeight(fy), cubicWeight(fy - 1), cubicWeight(fy - 2)];

      for (let ox = 0; ox < outW; ox++) {
        const sx = (ox + 0.5) / scale - 0.5;
        const ix = Math.floor(sx);
        const fx = sx - ix;
        const wx = [cubicWeight(fx + 1), cubicWeight(fx), cubicWeight(fx - 1), cubicWeight(fx - 2)];

        let val = 0.0;
        for (let m = 0; m < 4; m++) {
          const yy = clamp(iy + m - 1, 0, h - 1);
          let rowVal = 0.0;
          for (let n = 0; n < 4; n++) {
            const xx = clamp(ix + n - 1, 0, w - 1);
            rowVal += field[inOff + yy * w + xx] * wx[n];
          }
          val += rowVal * wy[m];
        }
        out[outOff + oy * outW + ox] = val;
      }
    }
  }
  return out;
}

// Compute scalar 2D field from [2, H, W]
function extractScalarField(data, h, w, mode) {
  const n = h * w;
  const out = new Float32Array(n);
  if (mode === "vx") {
    for (let i = 0; i < n; i++) out[i] = data[i];
  } else if (mode === "vy") {
    for (let i = 0; i < n; i++) out[i] = data[n + i];
  } else if (mode === "mag") {
    for (let i = 0; i < n; i++) {
      const u = data[i];
      const v = data[n + i];
      out[i] = Math.sqrt(u * u + v * v);
    }
  } else if (mode === "vort") {
    for (let y = 0; y < h; y++) {
      const ym = Math.max(0, y - 1);
      const yp = Math.min(h - 1, y + 1);
      const dy = yp - ym || 1;
      for (let x = 0; x < w; x++) {
        const xm = Math.max(0, x - 1);
        const xp = Math.min(w - 1, x + 1);
        const dx = xp - xm || 1;
        const dvdx = (data[n + y * w + xp] - data[n + y * w + xm]) / dx;
        const dudy = (data[yp * w + x] - data[ym * w + x]) / dy;
        out[y * w + x] = dvdx - dudy;
      }
    }
  }
  return out;
}

function minMax(arr) {
  let mn = Infinity, mx = -Infinity;
  for (let i = 0; i < arr.length; i++) {
    if (arr[i] < mn) mn = arr[i];
    if (arr[i] > mx) mx = arr[i];
  }
  return [mn, mx];
}

function renderFieldToCanvas(canvas, scalar, h, w, stops, vmin, vmax) {
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(w, h);
  const range = vmax - vmin || 1e-8;
  for (let i = 0; i < h * w; i++) {
    const t = (scalar[i] - vmin) / range;
    const [r, g, b] = sampleColormap(t, stops);
    img.data[i * 4] = r;
    img.data[i * 4 + 1] = g;
    img.data[i * 4 + 2] = b;
    img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function computeMetrics(pred, target, h, w) {
  const n = pred.length;
  let mse = 0, normDiff = 0, normTgt = 0;
  let mx = -Infinity, mn = Infinity;
  for (let i = 0; i < n; i++) {
    const d = pred[i] - target[i];
    mse += d * d;
    normDiff += d * d;
    normTgt += target[i] * target[i];
    if (target[i] > mx) mx = target[i];
    if (target[i] < mn) mn = target[i];
  }
  mse /= n;
  const rmse = Math.sqrt(mse);
  const relL2 = Math.sqrt(normDiff) / (Math.sqrt(normTgt) + 1e-8);
  const dataRange = Math.max(mx - mn, 1e-8);
  const psnr = 20 * Math.log10(dataRange) - 10 * Math.log10(mse + 1e-12);

  // Vorticity correlation
  const vp = extractScalarField(pred, h, w, "vort");
  const vt = extractScalarField(target, h, w, "vort");
  let mp = 0, mt = 0;
  for (let i = 0; i < vp.length; i++) { mp += vp[i]; mt += vt[i]; }
  mp /= vp.length;
  mt /= vt.length;
  let num = 0, dp = 0, dt = 0;
  for (let i = 0; i < vp.length; i++) {
    const a = vp[i] - mp;
    const b = vt[i] - mt;
    num += a * b;
    dp += a * a;
    dt += b * b;
  }
  const vortCorr = num / (Math.sqrt(dp * dt) + 1e-8);
  return { rmse, relL2, psnr, vortCorr };
}

async function getSession(modelKey) {
  if (sessionCache[modelKey]) return sessionCache[modelKey];
  statusText.textContent = `Loading ONNX model (${modelKey})…`;
  const session = await ort.InferenceSession.create(MODEL_PATHS[modelKey], {
    executionProviders: ["wasm"],
  });
  sessionCache[modelKey] = session;
  return session;
}

async function runInference() {
  if (!currentSample) return;
  runBtn.disabled = true;
  const modelKey = modelSelect.value;
  const isCvae = modelKey.startsWith("cvae");
  const [c, hLr, wLr] = currentSample.lr_shape;
  const lrArr = new Float32Array(currentSample.lr);

  try {
    const session = await getSession(modelKey);
    statusText.textContent = `Running ${modelKey} on ${hLr}×${wLr} → ${hLr * 4}×${wLr * 4}…`;
    const t0 = performance.now();

    const hHr = hLr * 4;
    const wHr = wLr * 4;
    const outSize = c * hHr * wHr;
    let predMean = new Float32Array(outSize);
    let predStd = null;

    if (!isCvae) {
      const xTensor = new ort.Tensor("float32", lrArr, [1, c, hLr, wLr]);
      const res = await session.run({ x_lr: xTensor });
      predMean.set(res.pred.data);
    } else {
      const nMc = parseInt(mcSlider.value, 10);
      const latentC = 16;
      // Batch all N_mc samples in one ONNX call
      const batchedLr = new Float32Array(nMc * c * hLr * wLr);
      const batchedEps = new Float32Array(nMc * latentC * hLr * wLr);
      for (let b = 0; b < nMc; b++) {
        batchedLr.set(lrArr, b * lrArr.length);
      }
      for (let i = 0; i < batchedEps.length; i++) {
        batchedEps[i] = randn();
      }
      const xTensor = new ort.Tensor("float32", batchedLr, [nMc, c, hLr, wLr]);
      const epsTensor = new ort.Tensor("float32", batchedEps, [nMc, latentC, hLr, wLr]);
      const res = await session.run({ x_lr: xTensor, eps: epsTensor });
      const allSamples = res.pred.data;

      predStd = new Float32Array(outSize);
      for (let i = 0; i < outSize; i++) {
        let sum = 0;
        for (let b = 0; b < nMc; b++) {
          sum += allSamples[b * outSize + i];
        }
        const mean = sum / nMc;
        predMean[i] = mean;
        let sq = 0;
        for (let b = 0; b < nMc; b++) {
          const d = allSamples[b * outSize + i] - mean;
          sq += d * d;
        }
        predStd[i] = Math.sqrt(sq / nMc);
      }
    }

    const elapsedMs = performance.now() - t0;
    const bicubic = bicubicUpsample(lrArr, c, hLr, wLr, 4);

    lastResult = {
      lr: lrArr,
      hLr,
      wLr,
      bicubic,
      pred: predMean,
      std: predStd,
      hr: currentSample.hr ? new Float32Array(currentSample.hr) : null,
      hHr,
      wHr,
      elapsedMs,
    };

    renderAll();
    statusText.textContent = `Done (${elapsedMs.toFixed(0)} ms in browser WASM).`;
  } catch (err) {
    console.error(err);
    statusText.textContent = `Error: ${err.message}`;
  } finally {
    runBtn.disabled = false;
  }
}

function renderAll() {
  if (!lastResult) return;
  const { lr, hLr, wLr, bicubic, pred, std, hr, hHr, wHr, elapsedMs } = lastResult;
  const mode = fieldMode.value;
  const isDiv = mode !== "mag";
  const stops = isDiv ? RDBU_STOPS : VIRIDIS_STOPS;

  const sLr = extractScalarField(lr, hLr, wLr, mode);
  const sBic = extractScalarField(bicubic, hHr, wHr, mode);
  const sPred = extractScalarField(pred, hHr, wHr, mode);
  const sHr = hr ? extractScalarField(hr, hHr, wHr, mode) : null;

  // Shared color scale across Bicubic, Pred, and HR for fair visual comparison
  let [vmin, vmax] = sHr ? minMax(sHr) : minMax(sPred);
  if (isDiv) {
    const absMax = Math.max(Math.abs(vmin), Math.abs(vmax)) || 1e-6;
    vmin = -absMax;
    vmax = absMax;
  }

  const [lrMin, lrMax] = minMax(sLr);
  renderFieldToCanvas(document.getElementById("canvasLr"), sLr, hLr, wLr, stops, isDiv ? -Math.max(Math.abs(lrMin), Math.abs(lrMax)) : lrMin, isDiv ? Math.max(Math.abs(lrMin), Math.abs(lrMax)) : lrMax);
  document.getElementById("dimsLr").textContent = `${hLr}×${wLr}`;
  document.getElementById("minLr").textContent = lrMin.toFixed(2);
  document.getElementById("maxLr").textContent = lrMax.toFixed(2);
  setColorbarCSS(document.getElementById("cbLr"), stops);

  renderFieldToCanvas(document.getElementById("canvasBic"), sBic, hHr, wHr, stops, vmin, vmax);
  document.getElementById("dimsBic").textContent = `${hHr}×${wHr}`;
  document.getElementById("minBic").textContent = vmin.toFixed(2);
  document.getElementById("maxBic").textContent = vmax.toFixed(2);
  setColorbarCSS(document.getElementById("cbBic"), stops);

  renderFieldToCanvas(document.getElementById("canvasPred"), sPred, hHr, wHr, stops, vmin, vmax);
  document.getElementById("dimsPred").textContent = `${hHr}×${wHr}`;
  document.getElementById("minPred").textContent = vmin.toFixed(2);
  document.getElementById("maxPred").textContent = vmax.toFixed(2);
  setColorbarCSS(document.getElementById("cbPred"), stops);

  const cardHr = document.getElementById("cardHr");
  const cardErr = document.getElementById("cardErr");
  if (sHr) {
    cardHr.classList.remove("hidden");
    cardErr.classList.remove("hidden");

    renderFieldToCanvas(document.getElementById("canvasHr"), sHr, hHr, wHr, stops, vmin, vmax);
    document.getElementById("dimsHr").textContent = `${hHr}×${wHr}`;
    document.getElementById("minHr").textContent = vmin.toFixed(2);
    document.getElementById("maxHr").textContent = vmax.toFixed(2);
    setColorbarCSS(document.getElementById("cbHr"), stops);

    const err = new Float32Array(hHr * wHr);
    for (let i = 0; i < err.length; i++) err[i] = Math.abs(sPred[i] - sHr[i]);
    const [eMin, eMax] = minMax(err);
    renderFieldToCanvas(document.getElementById("canvasErr"), err, hHr, wHr, VIRIDIS_STOPS, 0, eMax);
    document.getElementById("dimsErr").textContent = `${hHr}×${wHr}`;
    document.getElementById("minErr").textContent = "0.00";
    document.getElementById("maxErr").textContent = eMax.toFixed(3);
    setColorbarCSS(document.getElementById("cbErr"), VIRIDIS_STOPS);

    const mPred = computeMetrics(pred, hr, hHr, wHr);
    const mBic = computeMetrics(bicubic, hr, hHr, wHr);

    document.getElementById("mTime").textContent = `${elapsedMs.toFixed(0)} ms`;
    document.getElementById("mRmse").textContent = mPred.rmse.toFixed(4);
    document.getElementById("mRmseSub").textContent = `Bicubic: ${mBic.rmse.toFixed(4)}`;
    document.getElementById("mPsnr").textContent = `${mPred.psnr.toFixed(2)} dB`;
    document.getElementById("mPsnrSub").textContent = `Bicubic: ${mBic.psnr.toFixed(2)} dB`;
    document.getElementById("mRelL2").textContent = mPred.relL2.toFixed(4);
    document.getElementById("mRelL2Sub").textContent = `Bicubic: ${mBic.relL2.toFixed(4)}`;
    document.getElementById("mVort").textContent = mPred.vortCorr.toFixed(3);
    document.getElementById("mVortSub").textContent = `Bicubic: ${mBic.vortCorr.toFixed(3)}`;
  } else {
    cardHr.classList.add("hidden");
    cardErr.classList.add("hidden");
    document.getElementById("mTime").textContent = `${elapsedMs.toFixed(0)} ms`;
    document.getElementById("mRmse").textContent = "N/A";
    document.getElementById("mRmseSub").textContent = "No HR ground truth";
    document.getElementById("mPsnr").textContent = "N/A";
    document.getElementById("mPsnrSub").textContent = "Custom LR input";
    document.getElementById("mRelL2").textContent = "N/A";
    document.getElementById("mRelL2Sub").textContent = "—";
    document.getElementById("mVort").textContent = "N/A";
    document.getElementById("mVortSub").textContent = "—";
  }

  const cardUnc = document.getElementById("cardUnc");
  if (std) {
    cardUnc.classList.remove("hidden");
    const n = hHr * wHr;
    const uncMag = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      uncMag[i] = Math.sqrt(0.5 * (std[i] * std[i] + std[n + i] * std[n + i]));
    }
    const [, uMax] = minMax(uncMag);
    renderFieldToCanvas(document.getElementById("canvasUnc"), uncMag, hHr, wHr, VIRIDIS_STOPS, 0, uMax);
    document.getElementById("dimsUnc").textContent = `${hHr}×${wHr}`;
    document.getElementById("minUnc").textContent = "0.00";
    document.getElementById("maxUnc").textContent = uMax.toFixed(3);
    setColorbarCSS(document.getElementById("cbUnc"), VIRIDIS_STOPS);
  } else {
    cardUnc.classList.add("hidden");
  }
}

// Parse .npy buffer (v1/v2 float32 or float64)
function parseNpy(buffer) {
  const view = new DataView(buffer);
  const magic = String.fromCharCode(...new Uint8Array(buffer, 0, 6));
  if (magic !== "\x93NUMPY") throw new Error("Invalid .npy file");
  const major = view.getUint8(6);
  const headerLen = major === 1 ? view.getUint16(8, true) : view.getUint32(8, true);
  const headerOffset = major === 1 ? 10 : 12;
  const headerStr = new TextDecoder().decode(new Uint8Array(buffer, headerOffset, headerLen));
  const descrMatch = headerStr.match(/'descr':\s*'([^']+)'/);
  const shapeMatch = headerStr.match(/'shape':\s*\(([^)]+)\)/);
  if (!descrMatch || !shapeMatch) throw new Error("Unsupported .npy header");

  const descr = descrMatch[1];
  const shape = shapeMatch[1]
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean)
    .map((s) => parseInt(s, 10));

  const dataOffset = headerOffset + headerLen;
  let floatData;
  if (descr === "<f4" || descr === "|f4") {
    floatData = new Float32Array(buffer, dataOffset);
  } else if (descr === "<f8") {
    const f64 = new Float64Array(buffer, dataOffset);
    floatData = Float32Array.from(f64);
  } else {
    throw new Error(`Unsupported dtype ${descr}; expected float32 (<f4) or float64 (<f8).`);
  }

  let lr = floatData;
  let lrShape = shape;
  if (shape.length === 3 && shape[2] === 2 && shape[0] !== 2) {
    // [H, W, 2] -> [2, H, W]
    const [h, w] = shape;
    const transposed = new Float32Array(2 * h * w);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        transposed[y * w + x] = floatData[(y * w + x) * 2];
        transposed[h * w + y * w + x] = floatData[(y * w + x) * 2 + 1];
      }
    }
    lr = transposed;
    lrShape = [2, h, w];
  } else if (shape.length !== 3 || shape[0] !== 2) {
    throw new Error(`Expected shape [2, H, W] or [H, W, 2], got [${shape.join(", ")}]`);
  }
  return { id: "custom_npy", label: "Custom .npy", lr_shape: lrShape, lr: Array.from(lr), hr: null };
}

fileUpload.addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    if (file.name.endsWith(".npy")) {
      const buf = await file.arrayBuffer();
      currentSample = parseNpy(buf);
    } else {
      const text = await file.text();
      const obj = JSON.parse(text);
      if (!obj.lr || !obj.lr_shape) throw new Error("JSON must contain 'lr' and 'lr_shape': [2, H, W]");
      currentSample = obj;
    }
    statusText.textContent = `Loaded custom file: ${file.name} (${currentSample.lr_shape.join("×")})`;
    await runInference();
  } catch (err) {
    statusText.textContent = `Upload error: ${err.message}`;
  }
});

sampleSelect.addEventListener("change", () => {
  currentSample = samplesData[parseInt(sampleSelect.value, 10)];
  runInference();
});

modelSelect.addEventListener("change", () => {
  mcGroup.style.display = modelSelect.value.startsWith("cvae") ? "flex" : "none";
  runInference();
});

fieldMode.addEventListener("change", renderAll);
mcSlider.addEventListener("input", () => {
  mcValue.textContent = mcSlider.value;
});
runBtn.addEventListener("click", runInference);

async function init() {
  try {
    statusText.textContent = "Loading sample velocity fields…";
    const resp = await fetch("samples/samples.json");
    const data = await resp.json();
    samplesData = data.samples;
    samplesData.forEach((s, i) => {
      const opt = document.createElement("option");
      opt.value = i;
      opt.textContent = s.label;
      sampleSelect.appendChild(opt);
    });
    currentSample = samplesData[0];
    mcGroup.style.display = modelSelect.value.startsWith("cvae") ? "flex" : "none";
    await runInference();
  } catch (err) {
    console.error(err);
    statusText.textContent = `Init error: ${err.message} (Serve via HTTP, e.g. python -m http.server)`;
  }
}

init();

/* ========================================================================
   1. 颜色空间转换：sRGB <-> LAB
   ======================================================================== */

function rgbToLab(r, g, b) {
  function toLinear(c) {
    c = c / 255;
    return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  }
  const rl = toLinear(r), gl = toLinear(g), bl = toLinear(b);

  const x = rl * 0.4124564 + gl * 0.3575761 + bl * 0.1804375;
  const y = rl * 0.2126729 + gl * 0.7151522 + bl * 0.0721750;
  const z = rl * 0.0193339 + gl * 0.1191920 + bl * 0.9503041;

  const Xn = 0.95047, Yn = 1.0, Zn = 1.08883;
  function f(t) {
    return t > 0.008856 ? Math.cbrt(t) : (7.787 * t + 16 / 116);
  }
  const fx = f(x / Xn), fy = f(y / Yn), fz = f(z / Zn);

  const L = 116 * fy - 16;
  const A = 500 * (fx - fy);
  const B = 200 * (fy - fz);
  return [L, A, B];
}

function labToRgb(L, A, B) {
  const Xn = 0.95047, Yn = 1.0, Zn = 1.08883;
  const fy = (L + 16) / 116;
  const fx = fy + A / 500;
  const fz = fy - B / 200;
  function finv(t) {
    const t3 = t * t * t;
    return t3 > 0.008856 ? t3 : (t - 16 / 116) / 7.787;
  }
  const x = Xn * finv(fx);
  const y = Yn * finv(fy);
  const z = Zn * finv(fz);

  let rl = x * 3.2404542 + y * -1.5371385 + z * -0.4985314;
  let gl = x * -0.9692660 + y * 1.8760108 + z * 0.0415560;
  let bl = x * 0.0556434 + y * -0.2040259 + z * 1.0572252;

  function toSrgb(c) {
    c = c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
    return Math.min(255, Math.max(0, Math.round(c * 255)));
  }
  return [toSrgb(rl), toSrgb(gl), toSrgb(bl)];
}

/* ========================================================================
   2. K-means 手写实现
   ======================================================================== */

function squaredDist(a, b) {
  const dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
  return dx * dx + dy * dy + dz * dz;
}

function kmeansPlusPlusInit(points, k) {
  const centers = [];
  const n = points.length;
  centers.push(points[Math.floor(Math.random() * n)].slice());

  const distSq = new Float64Array(n).fill(Infinity);

  for (let c = 1; c < k; c++) {
    let sum = 0;
    for (let i = 0; i < n; i++) {
      const d = squaredDist(points[i], centers[centers.length - 1]);
      if (d < distSq[i]) distSq[i] = d;
      sum += distSq[i];
    }
    let r = Math.random() * sum;
    let idx = 0;
    for (let i = 0; i < n; i++) {
      r -= distSq[i];
      if (r <= 0) { idx = i; break; }
    }
    centers.push(points[idx].slice());
  }
  return centers;
}

function kmeans(points, k, maxIter) {
  maxIter = maxIter || 25;
  const n = points.length;
  let centers = kmeansPlusPlusInit(points, k);
  let assignments = new Int32Array(n);

  for (let iter = 0; iter < maxIter; iter++) {
    let changed = false;

    for (let i = 0; i < n; i++) {
      let best = 0, bestDist = Infinity;
      for (let c = 0; c < k; c++) {
        const d = squaredDist(points[i], centers[c]);
        if (d < bestDist) { bestDist = d; best = c; }
      }
      if (assignments[i] !== best) { changed = true; }
      assignments[i] = best;
    }

    const sums = Array.from({ length: k }, () => [0, 0, 0]);
    const counts = new Array(k).fill(0);
    for (let i = 0; i < n; i++) {
      const c = assignments[i];
      sums[c][0] += points[i][0];
      sums[c][1] += points[i][1];
      sums[c][2] += points[i][2];
      counts[c]++;
    }
    for (let c = 0; c < k; c++) {
      if (counts[c] > 0) {
        centers[c] = [sums[c][0] / counts[c], sums[c][1] / counts[c], sums[c][2] / counts[c]];
      } else {
        centers[c] = points[Math.floor(Math.random() * n)].slice();
        changed = true;
      }
    }

    if (!changed) break;
  }

  const counts = new Array(k).fill(0);
  for (let i = 0; i < n; i++) counts[assignments[i]]++;

  let sse = 0;
  for (let i = 0; i < n; i++) {
    sse += squaredDist(points[i], centers[assignments[i]]);
  }

  return { centers, assignments, counts, sse };
}

function kmeansBest(points, k, maxIter, restarts) {
  restarts = restarts || 8;
  let best = null;
  for (let r = 0; r < restarts; r++) {
    const result = kmeans(points, k, maxIter);
    if (!best || result.sse < best.sse) {
      best = result;
    }
  }
  return best;
}

/* ========================================================================
   3. 图片像素提取
   ======================================================================== */

const workCanvas = document.getElementById('workCanvas');
const workCtx = workCanvas.getContext('2d', { willReadFrequently: true });
const rebuildCanvas = document.getElementById('rebuildCanvas');
const rebuildCtx = rebuildCanvas.getContext('2d');
const MAX_DIM = 220;

function extractPixels(img) {
  let w = img.naturalWidth, h = img.naturalHeight;
  const scale = Math.min(1, MAX_DIM / Math.max(w, h));
  w = Math.max(1, Math.round(w * scale));
  h = Math.max(1, Math.round(h * scale));

  workCanvas.width = w;
  workCanvas.height = h;
  workCtx.drawImage(img, 0, 0, w, h);

  const data = workCtx.getImageData(0, 0, w, h).data;
  const pixelsRgb = [];
  for (let i = 0; i < data.length; i += 4) {
    if (data[i + 3] < 10) continue;
    pixelsRgb.push([data[i], data[i + 1], data[i + 2]]);
  }
  return pixelsRgb;
}

/* ========================================================================
   4. 主流程与全新机制
   ======================================================================== */

const state = {
  k: 5,
  imgId: '06',
  chartType: 'bar',
  colorSpace: 'rgb',
  customImgUrl: null,
  isShowingRebuild: false 
};

let currentPixelsRgb = null;
let lastColors = null, lastCounts = null;
let lastRebuildImageData = null; // 未做高亮处理的"干净"重建图，悬浮结束后用它还原
let lastAssignments = null;      // 每个采样像素所属的原始 clusterId
let lastOrder = null;            // 排序索引 -> 原始 clusterId 的映射（因为色块是按占比从大到小排的）
let chart = null;
const statusLabel = document.getElementById('statusLabel');
const swatchList = document.getElementById('swatchList');
const swatchHint = document.getElementById('swatchHint');
const sourceImg = document.getElementById('sourceImg');
const bgBlur = document.getElementById('bgBlur');
const imgSwitchContainer = document.getElementById('imgSwitchContainer');
const imageDisplayTitle = document.getElementById('imageDisplayTitle');
const exportImgBtn = document.getElementById('exportImgBtn');

function rgbCss([r, g, b]) {
  return `rgb(${Math.round(r)},${Math.round(g)},${Math.round(b)})`;
}

function rgbToHex([r, g, b]) {
  const toHex = (c) => Math.round(c).toString(16).padStart(2, '0');
  return `#${toHex(r)}${toHex(g)}${toHex(b)}`.toUpperCase();
}

function updateImageVisibility() {
  if (state.isShowingRebuild) {
    sourceImg.style.display = 'none';
    rebuildCanvas.style.display = 'block';
    imageDisplayTitle.textContent = '聚类重建图';
    exportImgBtn.style.display = 'inline-block'; // 需求3：展示重建图时，显示导出按钮
    swatchList.classList.add('interactive');
    swatchHint.textContent = '这里可以查看每个聚类颜色的区域';
  } else {
    sourceImg.style.display = 'block';
    rebuildCanvas.style.display = 'none';
    imageDisplayTitle.textContent = '原图';
    exportImgBtn.style.display = 'none'; // 需求3：隐藏导出按钮
    swatchList.classList.remove('interactive');
    swatchHint.textContent = '点击上方图片，切换到聚类重建图';
  }
}

imgSwitchContainer.addEventListener('click', () => {
  state.isShowingRebuild = !state.isShowingRebuild;
  updateImageVisibility();
});

// 需求3：导出按钮功能实现
exportImgBtn.addEventListener('click', (e) => {
  e.stopPropagation(); // 阻止冒泡，避免触发容器的图片状态切换
  if (!rebuildCanvas) return;
  
  const link = document.createElement('a');
  link.download = `rebuild_k${state.k}_${Date.now()}.png`;
  link.href = rebuildCanvas.toDataURL('image/png');
  link.click();
});

function runClustering() {
  if (!currentPixelsRgb || currentPixelsRgb.length === 0) return;
  statusLabel.textContent = '聚类计算中…';

  let featurePoints;
  if (state.colorSpace === 'lab') {
    featurePoints = currentPixelsRgb.map(([r, g, b]) => rgbToLab(r, g, b));
  } else {
    featurePoints = currentPixelsRgb;
  }

  setTimeout(() => {
    const { centers, assignments, counts } = kmeansBest(featurePoints, state.k, 25, 8);

    const displayColors = centers.map(c =>
      state.colorSpace === 'lab' ? labToRgb(c[0], c[1], c[2]) : c
    );

    const order = displayColors.map((_, i) => i).sort((a, b) => counts[b] - counts[a]);
    const sortedColors = order.map(i => displayColors[i]);
    const sortedCounts = order.map(i => counts[i]);

    lastColors = sortedColors;
    lastCounts = sortedCounts;
    lastAssignments = assignments;
    lastOrder = order;
    renderChart(sortedColors, sortedCounts);
    renderSwatches(sortedColors, sortedCounts);
    
    drawRebuildImage(displayColors, assignments);

    statusLabel.textContent = `K=${state.k}，采样了${currentPixelsRgb.length}个像素点`;
  }, 30);
}

function drawRebuildImage(displayColors, assignments) {
  const w = workCanvas.width;
  const h = workCanvas.height;
  rebuildCanvas.width = w;
  rebuildCanvas.height = h;
  
  const imgData = rebuildCtx.createImageData(w, h);
  let pixelIndex = 0;
  
  for (let i = 0; i < imgData.data.length; i += 4) {
    const clusterId = assignments[pixelIndex];
    if (clusterId !== undefined && displayColors[clusterId]) {
      const color = displayColors[clusterId];
      imgData.data[i]     = Math.round(color[0]);
      imgData.data[i + 1] = Math.round(color[1]);
      imgData.data[i + 2] = Math.round(color[2]);
      imgData.data[i + 3] = 255;
    } else {
      imgData.data[i + 3] = 0;
    }
    pixelIndex++;
  }
  rebuildCtx.putImageData(imgData, 0, 0);
  lastRebuildImageData = imgData; // 缓存一份"干净版"，供悬浮高亮效果结束后还原
}

/* 悬浮色块 -> 给重建图中对应颜色区域的边缘描黑线（其余像素保持原样，不做变暗处理） */

// 连通域检测 + 面积过滤：K-means 是逐像素独立分类的，纹理复杂的区域经常产生大量
// "椒盐状"的孤立小碎块（一两个像素就自成一类），如果对这些碎块也逐个描边，画面会
// 变得密密麻麻很难看。这里先把目标类簇拆成一个个连通块，只保留面积够大的块，
// 孤立的小噪点直接忽略、不画线。
function filterSmallComponents(mask, w, h, minSize) {
  const n = w * h;
  const visited = new Uint8Array(n);
  const keep = new Uint8Array(n);
  const stack = [];

  for (let start = 0; start < n; start++) {
    if (!mask[start] || visited[start]) continue;

    stack.length = 0;
    stack.push(start);
    visited[start] = 1;
    const comp = [start];

    while (stack.length) {
      const idx = stack.pop();
      const x = idx % w, y = (idx / w) | 0;
      if (x > 0 && mask[idx - 1] && !visited[idx - 1]) { visited[idx - 1] = 1; stack.push(idx - 1); comp.push(idx - 1); }
      if (x < w - 1 && mask[idx + 1] && !visited[idx + 1]) { visited[idx + 1] = 1; stack.push(idx + 1); comp.push(idx + 1); }
      if (y > 0 && mask[idx - w] && !visited[idx - w]) { visited[idx - w] = 1; stack.push(idx - w); comp.push(idx - w); }
      if (y < h - 1 && mask[idx + w] && !visited[idx + w]) { visited[idx + w] = 1; stack.push(idx + w); comp.push(idx + w); }
    }

    if (comp.length >= minSize) {
      for (const idx of comp) keep[idx] = 1;
    }
  }
  return keep;
}

function applyClusterOutline(sortedIndex) {
  if (!lastRebuildImageData || !lastAssignments || !lastOrder) return;
  const targetClusterId = lastOrder[sortedIndex];
  const w = rebuildCanvas.width, h = rebuildCanvas.height;
  const n = w * h;

  // 1. 构建目标类簇的像素掩码：这个像素是不是属于当前悬浮的类簇
  let mask = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    mask[i] = (lastAssignments[i] === targetClusterId) ? 1 : 0;
  }

  // 1.5 过滤掉孤立的小碎块，只保留面积足够大的连通区域用来描边
  //     阈值按图片总像素数的比例算，图片越大阈值也相应放大
  const minComponentSize = Math.max(5, Math.round(n * 0.0006));
  mask = filterSmallComponents(mask, w, h, minComponentSize);

  // 2. 找边界像素：自己属于目标类簇，但上下左右有邻居不属于（或已经到图片边缘）
  const boundary = new Uint8Array(n);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      if (!mask[idx]) continue;
      const left  = x > 0 ? mask[idx - 1] : 0;
      const right = x < w - 1 ? mask[idx + 1] : 0;
      const up    = y > 0 ? mask[idx - w] : 0;
      const down  = y < h - 1 ? mask[idx + w] : 0;
      if (!left || !right || !up || !down) boundary[idx] = 1;
    }
  }

  // 3. 膨胀一圈，让线条粗一点，图片被放大展示时依然清晰可见
  const boundaryThick = new Uint8Array(n);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      if (boundary[idx]) { boundaryThick[idx] = 0.1; continue; }
      const left  = x > 0 ? boundary[idx - 1] : 0;
      const right = x < w - 1 ? boundary[idx + 1] : 0;
      const up    = y > 0 ? boundary[idx - w] : 0;
      const down  = y < h - 1 ? boundary[idx + w] : 0;
      if (left || right || up || down) boundaryThick[idx] = 1;
    }
  }

  // 4. 在"干净版"重建图基础上，只把边界像素涂黑，其余像素原样保留
  const src = lastRebuildImageData.data;
  const out = rebuildCtx.createImageData(w, h);
  const dst = out.data;
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    if (boundaryThick[i]) {
      dst[o] = 0; dst[o + 1] = 0; dst[o + 2] = 0; dst[o + 3] = 255;
    } else {
      dst[o] = src[o]; dst[o + 1] = src[o + 1]; dst[o + 2] = src[o + 2]; dst[o + 3] = src[o + 3];
    }
  }
  rebuildCtx.putImageData(out, 0, 0);
}

function clearClusterHighlight() {
  if (!lastRebuildImageData) return;
  rebuildCtx.putImageData(lastRebuildImageData, 0, 0);
}

function renderSwatches(colors, counts) {
  const total = counts.reduce((a, b) => a + b, 0);
  swatchList.innerHTML = '';
  colors.forEach((c, i) => {
    const pct = ((counts[i] / total) * 100).toFixed(1);
    const el = document.createElement('div');
    el.className = 'swatch';
    el.innerHTML = `<span class="dot" style="background:${rgbCss(c)}"></span>类${i + 1} · ${pct}%`;

    // 只有当前已经在"聚类重建图"状态时，悬浮色块才描边；原图状态下不做任何反应，
    // 避免用户只是想看看色块占比时，图片被意外切走
    el.addEventListener('mouseenter', () => {
      if (!state.isShowingRebuild) return;
      applyClusterOutline(i);
    });
    el.addEventListener('mouseleave', () => {
      if (!state.isShowingRebuild) return;
      clearClusterHighlight();
    });

    swatchList.appendChild(el);
  });
}

function renderChart(colors, counts) {
  const categories = colors.map((_, i) => `类簇${i + 1}`);
  const colorStrs = colors.map(rgbCss);
  const hexStrs = colors.map(rgbToHex);

  let option;
  if (state.chartType === 'bar') {
    option = {
      tooltip: {
        trivialTop: true,
        formatter: (p) => {
          const idx = p.dataIndex;
          return `${p.name}<br/>颜色值：${colorStrs[idx]} (${hexStrs[idx]})<br/>像素数量：${p.value}`;
        }
      },
      grid: { left: 20, right: 24, top: 44, bottom: 30, containLabel: true },
      xAxis: { type: 'category', data: categories, axisTick: { show: false } },
      yAxis: { type: 'value', name: '像素数量', nameLocation: 'end', nameGap: 16 },
      series: [{
        type: 'bar',
        data: counts.map((v, i) => ({
          value: v,
          itemStyle: { color: colorStrs[i], borderRadius: [4, 4, 0, 0] }
        })),
        barWidth: '55%'
      }]
    };
  } else {
    // 需求4：显式强制饼图字体颜色为深色，并使线条清晰，解决颜色淡看不清文本的问题
    option = {
      tooltip: { 
        formatter: (p) => {
          const idx = p.dataIndex;
          return `${p.name}<br/>颜色值：${colorStrs[idx]} (${hexStrs[idx]})<br/>像素数量：${p.value}（${p.percent}%）`;
        } 
      },
      series: [{
        type: 'pie',
        radius: ['35%', '70%'],
        avoidLabelOverlap: true,
        label: { 
          formatter: '{b}\n{d}%', 
          fontSize: 12,
          color: '#26241f', // 强制指定文字为深黑色，不再跟从浅颜色扇区
          fontWeight: '500'
        },
        labelLine: {
          lineStyle: {
            color: '#cfccc0' // 强制引导线为清晰的浅灰褐色，不随扇区变淡变白
          }
        },
        data: categories.map((name, i) => ({
          name,
          value: counts[i],
          itemStyle: { color: colorStrs[i] }
        }))
      }]
    };
  }
  chart.setOption(option, true);
}

function loadImageAndCluster() {
  if (!chart) {
    statusLabel.textContent = 'ECharts 未加载成功，无法渲染图表';
    return;
  }
  statusLabel.textContent = '图片加载中…';
  
  let imgSrc = '';
  if (state.imgId === 'custom') {
    if (!state.customImgUrl) {
      statusLabel.textContent = '请先选择一张本地图片';
      return;
    }
    imgSrc = state.customImgUrl;
  } else {
    imgSrc = `images/${state.imgId}.jpg`;
  }
  
  state.isShowingRebuild = false;
  updateImageVisibility();

  sourceImg.src = imgSrc;
  
  sourceImg.onload = () => {
    try {
      bgBlur.style.backgroundImage = `url(${imgSrc})`;
      currentPixelsRgb = extractPixels(sourceImg);
      runClustering();
    } catch (err) {
      console.error(err);
      statusLabel.textContent = '无法读取图片像素数据，请检查是否用本地服务器打开页面';
    }
  };
  sourceImg.onerror = () => {
    statusLabel.textContent = state.imgId === 'custom' 
      ? '自定义图片读取错误' 
      : `图片加载失败：images/${state.imgId}.jpg`;
  };
}

/* ========================================================================
   5. 其他交互绑定
   ======================================================================== */

const kRange = document.getElementById('kRange');
const kValueLabel = document.getElementById('kValueLabel');
kRange.addEventListener('input', () => {
  state.k = parseInt(kRange.value, 10);
  kValueLabel.textContent = state.k;
});
kRange.addEventListener('change', () => {
  runClustering();
});

const imgSelect = document.getElementById('imgSelect');
const fileInput = document.getElementById('fileInput');
const reuploadBtn = document.getElementById('reuploadBtn');

imgSelect.addEventListener('change', (e) => {
  state.imgId = e.target.value;
  if (state.imgId === 'custom') {
    reuploadBtn.style.display = 'inline-flex';
    fileInput.click();
  } else {
    reuploadBtn.style.display = 'none';
    loadImageAndCluster();
  }
});

// "自定义图片"仍处于选中状态、想重新换一张时，点这个独立按钮拉起文件选择框，
// 不再监听 select 本身的 click（那样会导致每次打开下拉框都被劫持，无法选别的选项）
reuploadBtn.addEventListener('click', () => {
  fileInput.click();
});

fileInput.addEventListener('change', (e) => {
  const file = e.target.files[0];
  if (!file) {
    if (!state.customImgUrl) {
      imgSelect.value = '06';
      state.imgId = '06';
      reuploadBtn.style.display = 'none';
    }
    // 需求1：即使用户取消，也清除掉value值，确保下次点击同名或重新点击生效
    fileInput.value = ''; 
    return;
  }
  if (state.customImgUrl) {
    URL.revokeObjectURL(state.customImgUrl);
  }
  state.customImgUrl = URL.createObjectURL(file);
  loadImageAndCluster();
  
  // 需求1核心：清空文件框的内部状态值，这样连续选择同一张图也会完美触发 change
  fileInput.value = ''; 
});

function bindSegGroup(id, onChange) {
  const group = document.getElementById(id);
  group.querySelectorAll('.seg-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      group.querySelectorAll('.seg-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      onChange(btn.dataset.value);
    });
  });
}

bindSegGroup('chartTypeGroup', (val) => {
  state.chartType = val;
  if (lastColors && lastCounts) {
    renderChart(lastColors, lastCounts);
  } else {
    runClustering();
  }
});

bindSegGroup('colorSpaceGroup', (val) => {
  state.colorSpace = val;
  runClustering();
});

window.addEventListener('resize', () => { if (chart) chart.resize(); });

/* ========================================================================
   6. 初始化
   ======================================================================== */

try {
  if (typeof echarts === 'undefined') {
    throw new Error('echarts 未定义');
  }
  chart = echarts.init(document.getElementById('chart'));
  loadImageAndCluster();
} catch (err) {
  console.error(err);
  statusLabel.textContent = 'ECharts 加载失败';
}

/* ========================================================================
   7. AI 配色和谐度分析
   ======================================================================== */

const AI_API_BASE = 'https://api.openai-proxy.org/v1/chat/completions';
const AI_MODEL = 'gpt-4o-mini'; 
const AI_KEY_STORAGE = 'color_harmony_ai_api_key';

const aiCheckBtn = document.getElementById('aiCheckBtn');
const aiPopover = document.getElementById('aiPopover');

function getStoredAiKey() {
  return localStorage.getItem(AI_KEY_STORAGE) || '';
}
function saveAiKey(key) {
  localStorage.setItem(AI_KEY_STORAGE, key);
}

function renderAiKeyForm(prefillMsg) {
  aiPopover.innerHTML = `
    ${prefillMsg ? `<div class="ai-status-line">${prefillMsg}</div>` : ''}
    <div>请输入 CloseAI（或其他兼容平台）的 API Key：</div>
    <input type="password" id="aiKeyInput" placeholder="sk-xxxxxxxx">
    <div class="ai-btn-row">
      <button id="aiKeySaveBtn">保存并检测</button>
    </div>
  `;
  aiPopover.classList.add('open');
  document.getElementById('aiKeySaveBtn').addEventListener('click', () => {
    const key = document.getElementById('aiKeyInput').value.trim();
    if (!key) return;
    saveAiKey(key);
    runAiHarmonyCheck();
  });
}

function renderAiLoading() {
  aiPopover.innerHTML = `<div class="ai-status-line">正在请求 AI 分析当前 ${lastColors.length} 种颜色…</div>`;
  aiPopover.classList.add('open');
}

function renderAiResult(colors, text) {
  const dots = colors.map(c => `<span style="background:${rgbCss(c)}"></span>`).join('');
  aiPopover.innerHTML = `
    <div class="ai-result-swatches">${dots}</div>
    <div>${text}</div>
    <div class="ai-btn-row">
      <button class="ai-secondary" id="aiRecheckBtn">重新检测</button>
      <button class="ai-secondary" id="aiChangeKeyBtn">更换 Key</button>
    </div>
  `;
  aiPopover.classList.add('open');
  document.getElementById('aiRecheckBtn').addEventListener('click', runAiHarmonyCheck);
  document.getElementById('aiChangeKeyBtn').addEventListener('click', () => renderAiKeyForm());
}

function renderAiError(message) {
  aiPopover.innerHTML = `
    <div class="ai-status-line" style="color:#b3401f;">请求失败：${message}</div>
    <div class="ai-btn-row">
      <button id="aiRetryBtn">重试</button>
      <button class="ai-secondary" id="aiChangeKeyBtn2">更换 Key</button>
    </div>
  `;
  aiPopover.classList.add('open');
  document.getElementById('aiRetryBtn').addEventListener('click', runAiHarmonyCheck);
  document.getElementById('aiChangeKeyBtn2').addEventListener('click', () => renderAiKeyForm());
}

async function runAiHarmonyCheck() {
  if (!lastColors || lastColors.length === 0) {
    renderAiError('还没有聚类结果，请先等待左侧计算完成');
    return;
  }
  const apiKey = getStoredAiKey();
  if (!apiKey) {
    renderAiKeyForm();
    return;
  }

  renderAiLoading();

  const colorList = lastColors
    .map((c, i) => `c${i + 1}: rgb(${Math.round(c[0])}, ${Math.round(c[1])}, ${Math.round(c[2])})`)
    .join('，');
  const userPrompt =
    `以下是从一张图片聚类得到的 ${lastColors.length} 个主色调（颜色均值），用 RGB 表示：${colorList}。你现在是一个配色的专家，判断这几个颜色搭配在一起是否和谐，先给一个简短结论，再用一句话说明理由。`;
  try {
    const resp = await fetch(AI_API_BASE, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${apiKey}`
      },
      body: JSON.stringify({
        model: AI_MODEL,
        messages: [{ role: 'user', content: userPrompt }]
      })
    });

    if (!resp.ok) {
      const errText = await resp.text();
      if (resp.status === 401 || resp.status === 403) {
        renderAiKeyForm('Key 无效或已过期，请重新输入');
        return;
      }
      throw new Error(`HTTP ${resp.status}：${errText.slice(0, 120)}`);
    }

    const data = await resp.json();
    const answer = data.choices && data.choices[0] && data.choices[0].message
      ? data.choices[0].message.content.trim()
      : '未获取到有效回复，请重试';

    renderAiResult(lastColors, answer);
  } catch (err) {
    console.error(err);
    renderAiError(err.message || '网络请求异常');
  }
}

aiCheckBtn.addEventListener('click', () => {
  const isOpen = aiPopover.classList.contains('open');
  if (isOpen) {
    aiPopover.classList.remove('open');
    return;
  }
  if (getStoredAiKey()) {
    runAiHarmonyCheck();
  } else {
    renderAiKeyForm();
  }
});

document.addEventListener('click', (e) => {
  if (!aiPopover.contains(e.target) && !aiCheckBtn.contains(e.target)) {
    aiPopover.classList.remove('open');
  }
});

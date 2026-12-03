const BLUE = '#1362a2';
const GREEN = '#14734e';
const RED = '#a73724';
export const TRAIN_FLOOR = 1e-8;
const TEST_FLOOR = 0.01;
const short = value => Number(value.toPrecision(4)).toString();
const pct = fraction => (100 * fraction).toFixed(1) + '%';

export function logPosition(value, floor, ceiling, top, bottom) {
  const span = Math.log10(ceiling / floor);
  return bottom - Math.log10(Math.max(value, floor) / floor) / span * (bottom - top);
}

export function describeRegime(p, data, level) {
  const n = data.n_train;
  if (p <= data.signal_features) {
    return ['a', 'Too few features',
      p < data.signal_features ? 'Some signal is hidden.' : 'All signal features are visible.',
      'More features expose more signal.'];
  }
  if (p <= n) {
    return ['b', p === n ? 'At the interpolation threshold' : 'Approaching interpolation',
      p === n ? 'Median test error peaks here.'
        : 'Training error approaches zero.',
      'Weakly constrained weights can amplify noise.'];
  }
  if (p <= 46) {
    return ['c', 'Beyond interpolation',
      'Median test error falls from the threshold peak.',
      `There are ${p - n} independent directions that leave the fit unchanged.`];
  }
  const from = level.points.find(point => point.p === 46).median_test_mse;
  const to = level.points.find(point => point.p === p).median_test_mse;
  return ['d', 'Generalization after interpolation',
    `At ${p} features, median test MSE ${to > from ? 'rises' : 'falls'} from ${short(from)} to ${short(to)} compared with 46.`,
    'The balance of signal loss and noise amplification depends on the setup.'];
}

function drawChart(document, chart, graph, data, level, selected, showMean, showFull, lastFeature) {
  const width = Math.max(chart.clientWidth || 320, 250);
  const height = chart.clientHeight || 410;
  const left = 56;
  const right = width - 17;
  const testTop = 46;
  const testBottom = Math.round(height * .57);
  const trainTop = testBottom + 44;
  const trainBottom = height - 49;
  const points = showFull ? level.points : level.points.slice(0, level.points.indexOf(selected) + 1);
  const xMin = level.points[0].p;
  const xMax = level.points.at(-1).p;
  const x = p => left + (p - xMin) / (xMax - xMin) * (right - left);
  const maxKey = showMean ? 'mean_test_mse' : 'q75_test_mse';
  const testMaximum = Math.max(...data.levels.flatMap(group => group.points.map(point => point[maxKey])),
    ...data.levels.flatMap(group => group.points.map(point => point.q75_test_mse)));
  const testPower = Math.ceil(Math.log10(testMaximum));
  const testY = value => logPosition(value, TEST_FLOOR, 10 ** testPower, testTop, testBottom);
  const trainY = value => logPosition(value, TRAIN_FLOOR, 10, trainTop, trainBottom);
  chart.setAttribute('viewBox', `0 0 ${width} ${height}`);
  graph.replaceChildren();

  function add(tag, attributes, label) {
    const element = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
    if (label !== undefined) element.textContent = label;
    graph.append(element);
    return element;
  }

  function line(x1, y1, x2, y2, stroke, extra = {}) {
    return add('line', { x1, y1, x2, y2, stroke, ...extra });
  }

  function label(x, y, message, extra = {}) {
    add('text', { x, y, ...extra }, message);
  }

  function grid(exponents, project) {
    for (const exponent of exponents) {
      const value = 10 ** exponent;
      const y = project(value);
      line(left, y, right, y, '#dce6e6');
      label(left - 7, y + 4, value < .001 || value >= 10000 ? `1e${exponent}` : String(value),
        { 'text-anchor': 'end' });
    }
  }

  label(left, 15, 'Test MSE · log scale', { class: 'dd-axis-title' });
  label(left, trainTop - 14, 'Training MSE · log scale', { class: 'dd-axis-title' });
  grid(Array.from({ length: testPower + 3 }, (_, i) => i - 2), testY);
  grid([0, -2, -4, -6, -8], trainY);

  const coordinates = (group, key, project) =>
    group.map(point => `${x(point.p)},${project(point[key])}`).join(' ');
  const upper = coordinates(points, 'q75_test_mse', testY);
  const lower = coordinates([...points].reverse(), 'q25_test_mse', testY);
  add('polygon', { points: `${upper} ${lower}`, fill: '#cde1f3', 'fill-opacity': '.8', 'data-series': 'middle-half' });

  const thresholdX = x(data.n_train);
  const atThreshold = selected.p === data.n_train;
  for (const [top, bottom] of [[testTop, testBottom], [trainTop, trainBottom]]) {
    if (atThreshold) {
      add('rect', { x: thresholdX - 9, y: top, width: 18, height: bottom - top,
        fill: RED, 'fill-opacity': '.12', class: 'dd-threshold-highlight' });
    }
    line(thresholdX, top, thresholdX, bottom, RED,
      { 'stroke-dasharray': '4 3', 'stroke-width': atThreshold ? 2.5 : 1.8,
        'data-guide': 'threshold', 'data-p': data.n_train });
    const marker = line(x(selected.p), top, x(selected.p), bottom, '#182329',
      { 'stroke-dasharray': selected.p === data.n_train ? '1 7' : '2 3',
        'stroke-width': 1.5, 'data-guide': 'selected', 'data-p': selected.p });
    const motion = document.defaultView.matchMedia?.('(prefers-reduced-motion: reduce)');
    if (lastFeature !== undefined && lastFeature !== selected.p && motion && !motion.matches) {
      const offset = x(lastFeature) - x(selected.p);
      marker.animate?.([{ transform: `translateX(${offset}px)` }, { transform: 'translateX(0)' }],
        { duration: 120, easing: 'ease-out' });
    }
  }
  label(thresholdX + 5, 33, `Threshold · ${data.n_train}`);

  function series(key, project, color, dash = 'none') {
    add('polyline', { points: coordinates(points, key, project), fill: 'none', stroke: color,
      'stroke-width': 2, 'stroke-dasharray': dash, 'data-series': key });
    for (const point of points) {
      const cx = x(point.p);
      const cy = project(point[key]);
      const isSelected = point.p === selected.p;
      if (isSelected) add('circle', { cx, cy, r: 9, fill: color, 'fill-opacity': '.22' });
      add('circle', { cx, cy, r: isSelected ? 6 : 2, fill: color,
        stroke: isSelected ? 'white' : 'none', 'stroke-width': isSelected ? 1.8 : 0,
        'data-point': key, 'data-p': point.p, 'data-mse': point[key] });
    }
  }

  series('median_test_mse', testY, BLUE);
  if (showMean) series('mean_test_mse', testY, RED, '6 4');
  series('median_train_mse', trainY, GREEN);
  const ticks = width < 360 ? [xMin, data.n_train, 80, xMax] : [xMin, 20, data.n_train, 60, 80, 100, xMax];
  for (const p of ticks) {
    label(x(p), trainBottom + 17, String(p), { 'text-anchor': 'middle' });
  }
  label((left + right) / 2, height - 11, 'Number of model features', { 'text-anchor': 'middle' });
}

export function mountDoubleDescent(document, data) {
  const get = id => document.getElementById(id);
  const count = get('dd-count');
  const noise = get('dd-noise');
  const mean = get('dd-mean-toggle');
  const full = get('dd-full-toggle');
  const chart = get('dd-chart');
  const graph = get('dd-graph');
  const counts = data.levels[0].points.map(point => point.p);
  const jump = { a: counts[0], b: data.n_train, c: 46, d: counts.at(-1) };
  count.max = String(counts.length - 1);
  let index = Number(count.value);
  let lastFeature;

  function current() {
    const level = data.levels.find(group => group.noise_sd === Number(noise.value));
    return [level, level.points[index]];
  }

  function redraw() {
    const [level, selected] = current();
    drawChart(document, chart, graph, data, level, selected, mean.checked, full.checked, lastFeature);
    lastFeature = selected.p;
  }

  function update() {
    const [level, selected] = current();
    const p = selected.p;
    const n = data.n_train;
    const [stage, title, observed, mechanism] = describeRegime(p, data, level);
    const relationship = p < n ? 'fewer features than' : p === n ? 'as many features as' : 'more features than';
    get('dd-count-value').value = String(p);
    count.setAttribute('aria-valuetext', `${p} features`);
    for (const key of Object.keys(jump)) {
      get(`dd-stage-${key}`).setAttribute('aria-current', key === stage ? 'step' : 'false');
    }
    get('dd-note').setAttribute('data-threshold', String(p === n));
    get('dd-threshold-insight').hidden = p !== n;
    get('dd-threshold-values').textContent = p === n
      ? `Noise SD ${level.noise_sd} · Median training MSE ${short(selected.median_train_mse)} · Median test MSE ${short(selected.median_test_mse)}`
      : '';
    get('dd-regime').textContent = title;
    get('dd-relationship').textContent = `${p} features · ${n} training observations · ${relationship} training observations.`;
    get('dd-observed').textContent = observed;
    get('dd-mechanism').textContent = mechanism;
    get('dd-train').textContent = short(selected.median_train_mse);
    get('dd-median').textContent = short(selected.median_test_mse);
    get('dd-interval').textContent = `${short(selected.q25_test_mse)}–${short(selected.q75_test_mse)}`;
    get('dd-mean-key').hidden = !mean.checked;
    get('dd-mean-stat').hidden = !mean.checked;
    get('dd-tail-note').hidden = !mean.checked;
    get('dd-mean-value').textContent = mean.checked ? short(selected.mean_test_mse) : '';
    get('dd-tail-note').textContent = mean.checked
      ? `At ${n} features, three trials contribute ${pct(level.top_three_share_at_threshold)} of summed test MSE.`
      : '';
    get('dd-raw').textContent = `p = ${p}, noise SD ${level.noise_sd}. Median training MSE ${selected.median_train_mse}. ` +
      `Median test MSE ${selected.median_test_mse}. Middle half ${selected.q25_test_mse} to ${selected.q75_test_mse}.` +
      (mean.checked ? ` Mean test MSE ${selected.mean_test_mse}.` : '');
    const visibility = full.checked ? 'All measured feature counts are shown.' : `Measurements through ${p} features are shown.`;
    get('dd-chart-description').textContent = `${visibility} Interpolation threshold at ${n} features. Selected ${p} features at noise SD ${level.noise_sd}. ` +
      `Median training MSE ${short(selected.median_train_mse)}, median test MSE ${short(selected.median_test_mse)}, ` +
      `middle half ${short(selected.q25_test_mse)} to ${short(selected.q75_test_mse)}.` +
      (mean.checked ? ` Mean test MSE ${short(selected.mean_test_mse)}.` : '');
    redraw();
  }

  count.addEventListener('input', () => {
    const candidate = Number(count.value);
    if (Number.isInteger(candidate) && candidate >= 0 && candidate < counts.length) index = candidate;
    else count.value = String(index);
    update();
  });
  noise.addEventListener('change', update);
  mean.addEventListener('change', update);
  full.addEventListener('change', update);
  for (const [key, p] of Object.entries(jump)) {
    get(`dd-stage-${key}`).addEventListener('click', () => {
      index = counts.indexOf(p);
      count.value = String(index);
      update();
    });
  }

  const demo = data.null_demo;
  get('dd-null-setup').textContent = `Example at ${demo.p} features, noise SD ${demo.noise_sd}, seed ${demo.seed}.`;
  get('dd-null-min-norm').textContent = short(demo.minimum_norm);
  get('dd-null-alt-norm').textContent = short(demo.alternative_norm);
  get('dd-null-min-train').textContent = short(demo.minimum_train_mse);
  get('dd-null-alt-train').textContent = short(demo.alternative_train_mse);
  get('dd-null-difference').textContent = `Mean squared difference between held-out predictions ${short(demo.test_prediction_difference_mse)}.`;

  function selectNullFit() {
    const alternative = get('dd-null-alt').checked;
    get('dd-null-min-row').setAttribute('data-selected', String(!alternative));
    get('dd-null-alt-row').setAttribute('data-selected', String(alternative));
    get('dd-null-selection').textContent = alternative
      ? `The norm grows to ${short(demo.alternative_norm)} while training error stays near zero.`
      : `The shortest weight vector that fits has norm ${short(demo.minimum_norm)}.`;
  }
  get('dd-null-min').addEventListener('change', selectNullFit);
  get('dd-null-alt').addEventListener('change', selectNullFit);
  selectNullFit();

  get('dd-interactive').hidden = false;
  get('dd-loading').hidden = true;
  update();
  new document.defaultView.ResizeObserver(redraw).observe(chart);
}

export async function loadDoubleDescent(document, fetcher = fetch) {
  try {
    const response = await fetcher(new URL('./double-descent.json', import.meta.url));
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    mountDoubleDescent(document, await response.json());
  } catch (error) {
    document.getElementById('dd-interactive').hidden = true;
    const status = document.getElementById('dd-loading');
    status.hidden = false;
    status.textContent = 'The simulation results were unavailable. Open this page through a web server to load the chart.';
    console.error('Double descent visualization:', error);
  }
}

if (typeof document !== 'undefined') loadDoubleDescent(document);

import { createModel, DOMAIN, metrics, referenceWinner, trainingErrors } from './interpolation.mjs';

const SVG_NS = 'http://www.w3.org/2000/svg';
const PLOT_GRID = Array.from({ length: 601 }, (_, i) => i / 600);
const OBSERVATION_LIMIT = 2;
const OBSERVATION_STEP = 0.05;

function drawChart(document, chart, layers, points, model, alpha, revealed) {
  const width = chart.clientWidth || 320;
  const height = chart.clientHeight || 260;
  const left = 39;
  const right = width - 19;
  const top = 16;
  const bottom = height - 45;
  const grid = [...new Set([...PLOT_GRID, ...model.nodes])].sort((a, b) => a - b);
  const curves = [
    { name: 'baseline', values: grid.map(model.baseline), color: '#1362a2', dash: 'none' },
    { name: 'alternative', values: grid.map(t => model.alternative(t, alpha)), color: '#a73724', dash: '6 5' },
  ];
  if (revealed) {
    curves.unshift({ name: 'truth', values: grid.map(t => Math.sin(DOMAIN * t)), color: '#14734e', dash: '1 5' });
  }
  const peak = Math.max(1, ...curves.flatMap(curve => curve.values.map(Math.abs)));
  const tickStep = Math.ceil(peak * 1.12 / 1.5) / 2;
  const limit = 3 * tickStep;
  const x = t => left + t * (right - left);
  const y = value => top + (limit - value) / (2 * limit) * (bottom - top);

  layers.replaceChildren();
  function add(name, attributes, label) {
    const element = document.createElementNS(SVG_NS, name);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
    if (label !== undefined) element.textContent = label;
    layers.append(element);
  }

  function line(x1, y1, x2, y2, stroke) {
    add('line', { x1, y1, x2, y2, stroke });
  }

  for (let i = -3; i <= 3; i++) {
    const tick = i * tickStep;
    line(left, y(tick), right, y(tick), i === 0 ? '#8a9999' : '#dde6e6');
    add('text', { x: left - 6, y: y(tick) + 4, 'text-anchor': 'end', 'font-size': 12 }, tick);
  }
  for (const [t, label] of [[0, '0'], [.25, 'π/2'], [.5, 'π'], [.75, '3π/2'], [1, '2π']]) {
    line(x(t), top, x(t), bottom, '#dde6e6');
    add('text', { x: x(t), y: bottom + 17, 'text-anchor': 'middle', 'font-size': 12 }, label);
  }
  add('text', { x: x(.5), y: bottom + 35, 'text-anchor': 'middle', 'font-size': 13 }, 'x (radians)');
  add('text', { x: 5, y: top + 5, 'font-size': 13 }, 'y');

  for (const { name, values, color, dash } of curves) {
    const path = grid.map((t, i) => `${i ? 'L' : 'M'}${x(t).toFixed(2)},${y(values[i]).toFixed(2)}`).join(' ');
    add('path', { 'data-curve': name, d: path, fill: 'none', stroke: color,
      'stroke-width': 2.5, 'stroke-dasharray': dash, 'stroke-linecap': 'round' });
  }
  points.forEach((point, i) => {
    const value = model.observations[i];
    point.setAttribute('transform', `translate(${x(model.nodes[i])} ${y(value)})`);
    point.setAttribute('aria-valuenow', value);
    point.setAttribute('aria-valuetext', value.toFixed(2));
  });
  return 2 * limit / (bottom - top);
}

export function mountVisualization(document) {
  const get = id => document.getElementById(id);
  const alphaInput = get('alpha');
  const countInput = get('count');
  const chart = get('chart');
  const curves = get('chart-curves');
  const pointLayer = get('chart-points');
  const challenge = get('challenge');
  const result = get('challenge-result');
  const baselineChoice = get('predict-baseline');
  const alternativeChoice = get('predict-alternative');
  const revealElements = ['truth-key', 'test-heading', 'baseline-test', 'alternative-test', 'test-explanation'];
  const format = value => value === 0 ? '0' : value.toExponential(3);
  let model;
  let points = [];
  let revealed = false;
  let unitsPerPixel;
  let drag;

  function redraw() {
    unitsPerPixel = drawChart(document, chart, curves, points, model, Number(alphaInput.value), revealed);
  }

  function update() {
    const alpha = Number(alphaInput.value);
    const count = model.nodes.length;
    get('alpha-value').value = alpha.toFixed(1);
    get('count-value').value = count;
    get('chart-description').textContent =
      `Both curves pass through all ${count} training points. Wiggle strength is ${alpha}.` +
      (revealed ? ' The chosen sine reference is visible.' : '');
    const errors = trainingErrors(model, alpha);
    get('baseline-train').textContent = format(errors.baselineTrain);
    get('alternative-train').textContent = format(errors.alternativeTrain);
    for (const id of revealElements) get(id).hidden = !revealed;
    redraw();
  }

  function restart() {
    revealed = false;
    challenge.reset();
    result.textContent = '';
    get('baseline-test').textContent = '—';
    get('alternative-test').textContent = '—';
    update();
  }

  function setObservation(index, value) {
    const bounded = Math.max(-OBSERVATION_LIMIT, Math.min(OBSERVATION_LIMIT, value));
    if (bounded === model.observations[index]) return;
    const observations = [...model.observations];
    observations[index] = bounded;
    model = createModel(observations.length, observations);
    restart();
  }

  function endDrag(event) {
    if (drag?.pointerId !== event.pointerId) return;
    drag.point.removeAttribute('data-dragging');
    drag = undefined;
  }

  function createPoint(t, index) {
    const point = document.createElementNS(SVG_NS, 'g');
    point.setAttribute('class', 'point');
    point.setAttribute('tabindex', '0');
    point.setAttribute('role', 'slider');
    point.setAttribute('aria-label', `Training point ${index + 1}, x ${(t * DOMAIN).toFixed(2)} radians`);
    point.setAttribute('aria-orientation', 'vertical');
    point.setAttribute('aria-valuemin', -OBSERVATION_LIMIT);
    point.setAttribute('aria-valuemax', OBSERVATION_LIMIT);
    for (const [className, radius] of [['point-hit', 14], ['point-dot', 5]]) {
      const circle = document.createElementNS(SVG_NS, 'circle');
      circle.setAttribute('r', radius);
      circle.setAttribute('class', className);
      point.append(circle);
    }
    point.addEventListener('pointerdown', event => {
      if (drag || event.button !== 0) return;
      event.preventDefault();
      point.focus();
      point.setPointerCapture(event.pointerId);
      point.setAttribute('data-dragging', '');
      // Keep drag sensitivity constant even when the visible y-axis rescales.
      drag = { point, pointerId: event.pointerId, clientY: event.clientY,
        start: model.observations[index], unitsPerPixel };
    });
    point.addEventListener('pointermove', event => {
      if (drag?.point !== point || drag.pointerId !== event.pointerId) return;
      const value = drag.start + (drag.clientY - event.clientY) * drag.unitsPerPixel;
      setObservation(index, value);
    });
    for (const event of ['pointerup', 'pointercancel', 'lostpointercapture']) {
      point.addEventListener(event, endDrag);
    }
    point.addEventListener('keydown', event => {
      const current = model.observations[index];
      const step = event.shiftKey ? 5 * OBSERVATION_STEP : OBSERVATION_STEP;
      const values = {
        ArrowUp: current + step, ArrowRight: current + step,
        ArrowDown: current - step, ArrowLeft: current - step,
        Home: -OBSERVATION_LIMIT, End: OBSERVATION_LIMIT,
      };
      if (!Object.hasOwn(values, event.key)) return;
      event.preventDefault();
      setObservation(index, values[event.key]);
    });
    return point;
  }

  function resetData() {
    if (drag) {
      const { point, pointerId } = drag;
      endDrag({ pointerId });
      if (point.hasPointerCapture(pointerId)) point.releasePointerCapture(pointerId);
    }
    const count = Number(countInput.value);
    model = createModel(count);
    if (points.length !== count) {
      points = model.nodes.map(createPoint);
      pointLayer.replaceChildren(...points);
    }
    restart();
  }

  challenge.addEventListener('submit', event => {
    event.preventDefault();
    const prediction = baselineChoice.checked ? 'baseline' : alternativeChoice.checked ? 'alternative' : null;
    if (!prediction) return;
    const errors = metrics(model, Number(alphaInput.value));
    get('baseline-test').textContent = format(errors.baselineTest);
    get('alternative-test').textContent = format(errors.alternativeTest);
    get('test-count').textContent = errors.testCount.toLocaleString('en');
    const winner = referenceWinner(errors.baselineTest, errors.alternativeTest);
    if (winner === 'tie') {
      result.textContent = 'Tie against the sine reference.';
    } else {
      const label = winner === 'baseline' ? 'Baseline' : 'Alternative';
      const feedback = prediction === winner ? 'Your prediction was correct.' : 'Your prediction was incorrect.';
      result.textContent = `${label} fits sine better here. ${feedback}`;
    }
    revealed = true;
    update();
  });
  alphaInput.addEventListener('input', restart);
  countInput.addEventListener('input', resetData);
  get('reset-data').addEventListener('click', resetData);
  get('reset-wiggle').addEventListener('click', () => {
    alphaInput.value = alphaInput.defaultValue;
    restart();
  });
  resetData();
  const observer = new document.defaultView.ResizeObserver(redraw);
  observer.observe(chart);
}

if (typeof document !== 'undefined') mountVisualization(document);

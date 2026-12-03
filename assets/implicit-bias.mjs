import { optimize, predict, RUNS, STEPS, TRAINING } from './gradient-descent.mjs';
import { evaluateWorld, WORLDS } from './generalization.mjs';

const SVG_NS = 'http://www.w3.org/2000/svg';
const COLORS = ['#1362a2', '#a73724'];

function draw(document, plot, histories, step) {
  const width = plot.clientWidth || 320;
  const height = 265;
  const left = 46;
  const right = width - 29;
  const top = 23;
  const bottom = height - 50;
  const x = w3 => left + ((w3 + .15) / 2.05) * (right - left);
  const y = mean => bottom - ((mean + .1) / 1.28) * (bottom - top);
  const layer = document.createElementNS(SVG_NS, 'g');

  function add(name, attributes, label) {
    const element = document.createElementNS(SVG_NS, name);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
    if (label !== undefined) element.textContent = label;
    layer.append(element);
  }

  add('line', { x1: left, x2: right, y1: bottom, y2: bottom, stroke: '#829494' });
  add('line', { x1: left, x2: left, y1: top, y2: bottom, stroke: '#829494' });
  for (const tick of [0, .5, 1, 1.5]) {
    add('text', { x: x(tick), y: bottom + 17, 'text-anchor': 'middle' }, tick);
  }
  for (const tick of [0, .5, 1]) {
    add('text', { x: left - 8, y: y(tick) + 4, 'text-anchor': 'end' }, tick);
  }
  add('text', { x: left, y: 14 }, 'Mean training prediction');
  add('text', { x: (left + right) / 2, y: height - 10, 'text-anchor': 'middle' }, 'w₃ (unseen prediction)');
  add('line', { x1: left, x2: right, y1: y(1), y2: y(1),
    stroke: '#267657', 'stroke-width': 2, 'stroke-dasharray': '5 4' });
  add('text', { x: right, y: y(1) - 7, 'text-anchor': 'end', fill: '#185739' }, 'Exact-fit line');

  histories.forEach((history, i) => {
    const positions = history.slice(0, step + 1).map(({ weights, predictions }) =>
      [x(weights[2]), y((predictions[0] + predictions[1]) / 2)]);
    const [cx, cy] = positions.at(-1);
    add('polyline', { points: positions.map(position => position.join(',')).join(' '),
      fill: 'none', stroke: COLORS[i], 'stroke-width': 3, 'stroke-dasharray': i ? '6 4' : 'none' });
    const [startX, startY] = positions[0];
    add('circle', { cx: startX, cy: startY, r: 4, fill: 'white', stroke: COLORS[i], 'stroke-width': 2 });
    if (i === 0) add('circle', { cx, cy, r: 6, fill: COLORS[i], stroke: 'white' });
    else add('rect', { x: cx - 5, y: cy - 5, width: 10, height: 10, fill: COLORS[i], stroke: 'white' });
    add('text', { x: cx, y: cy + 23, 'text-anchor': 'middle', fill: COLORS[i], 'font-weight': 700 },
      `${i === 0 ? 'A' : 'B'} · ${fixed(history[step].unseen)}`);
  });
  plot.querySelector('g')?.remove();
  plot.append(layer);
}

const fixed = value => (Math.abs(value) < .0005 ? 0 : value).toFixed(3);
const weightVector = weights => `(${weights.map(fixed).join(', ')})`;
const weightLabels = ['w₁', 'w₂', 'w₃'];
const DEMO_WEIGHTS = [0.5, 1, 0.5];

function renderNeuron(get) {
  const example = get('gd-example-1').checked ? 1 : 0;
  const { x: inputs, y: target } = TRAINING[example];
  const weights = DEMO_WEIGHTS;
  const prediction = fixed(predict(weights, inputs));
  inputs.forEach((value, i) => {
    get(`gd-input-${i}`).textContent = String(value);
    const edge = get(`gd-edge-${i}`);
    edge.setAttribute('data-active', String(value !== 0));
    edge.setAttribute('stroke-width', value === 0 ? 1.5 : 2.5 + Math.abs(weights[i] * value) * 1.5);
    get(`gd-edge-weight-${i}`).textContent = `${weightLabels[i]} = ${fixed(weights[i])}`;
  });
  const active = inputs.map((value, i) => value === 1 ? i : -1).filter(i => i !== -1);
  get('gd-sum-expression').textContent = `ŷ = ${active.map(i => weightLabels[i]).join(' + ')}`;
  get('gd-sum-values').textContent = active.map(i => `(${fixed(weights[i])})`).join(' + ');
  get('gd-neuron-output').textContent = prediction;
  get('gd-neuron-prediction').textContent = prediction;
  get('gd-neuron-target').textContent = String(target);
  get('gd-neuron-description').textContent =
    `Example ${example + 1}. Inputs (${inputs.join(', ')}), ` +
    `weights ${weightVector(weights)}, prediction ${prediction}, target ${target}.`;
}

function renderExactFit(get) {
  const t = Number(get('gd-fit').value);
  const weights = [1 - t, 1 - t, t];
  get('gd-fit-value').value = t.toFixed(2);
  get('gd-fit-weights').textContent = weightVector(weights);
  TRAINING.forEach(({ x, y }, i) => {
    const prediction = predict(weights, x);
    get(`gd-fit-prediction-${i}`).textContent = String(prediction);
    get(`gd-fit-error-${i}`).textContent = String((prediction - y) ** 2);
  });
}

export function mountImplicitBias(document, timing = document.defaultView) {
  const get = id => document.getElementById(id);
  const plot = get('gd-plot');
  const slider = get('gd-step');
  const rate = get('gd-rate');
  const train = get('gd-train');
  const fit = get('gd-fit');
  const reveal = get('gd-reveal');
  const previous = get('gd-previous');
  const next = get('gd-next');
  const stages = [1, 2, 3, 4, 5].map(i => get(`gd-stage-${i}`));
  let stage = 1;
  let histories;
  let step = 0;
  let timer = null;
  let started = false;
  let completed = false;
  let selectedWorld = null;

  function stop() {
    if (timer !== null) timing.clearInterval(timer);
    timer = null;
  }

  function updateNavigation() {
    previous.disabled = stage === 1;
    next.hidden = stage === stages.length;
    next.disabled = (stage === 3 && !completed) || (stage === 4 && selectedWorld === null);
  }

  function renderTraining() {
    slider.value = String(step);
    slider.disabled = !started;
    get('gd-step-value').value = `${step} / ${STEPS}`;
    train.textContent = started ? 'Replay' : 'Train';
    histories.forEach((history, i) => {
      const state = history[step];
      get(`gd-weights-${i}`).textContent = weightVector(state.weights);
      get(`gd-mse-${i}`).textContent = state.mse.toExponential(2);
      get(`gd-error-meter-${i}`).value = state.mse;
    });
    const message = timer !== null ? 'Training both runs…'
      : completed ? 'Both runs reached near-zero training error.'
      : started ? 'Inspect a step or replay to finish training.'
      : 'Train both runs to continue.';
    const status = get('gd-training-status');
    if (status.textContent !== message) status.textContent = message;
    updateNavigation();
  }

  function renderOutcome() {
    reveal.hidden = selectedWorld === null;
    if (selectedWorld === null) return;

    const world = WORLDS[selectedWorld];
    const finals = histories.map(history => history[STEPS]);
    const { rows, mse } = evaluateWorld(world, finals.map(state => state.weights));
    const winner = mse[0] < mse[1] ? 0 : 1;
    const formatError = error => error > 0 && error < .001 ? error.toExponential(2) : fixed(error);
    get('gd-world-name').textContent = world.name;
    get('gd-world-coefficients').textContent = `w* = (${world.thirds.map(n => `${n}/3`).join(', ')})`;
    finals.forEach((state, i) => {
      get(`gd-final-weights-${i}`).textContent = weightVector(state.weights);
      get(`gd-final-train-${i}`).textContent = formatError(state.mse);
      get(`gd-test-mse-${i}`).textContent = formatError(mse[i]);
      get(`gd-score-${i}`).setAttribute('data-winner', String(i === winner));
      get(`gd-winner-${i}`).hidden = i !== winner;
    });
    const testRows = rows.map(({ input, target, predictions }) => {
      const row = document.createElement('tr');
      const label = document.createElement('th');
      label.setAttribute('scope', 'row');
      label.textContent = `(${input.join(', ')})`;
      row.append(label);
      [target, ...predictions].forEach((value, i) => {
        const cell = document.createElement('td');
        if (i > 0) cell.setAttribute('class', i === 1 ? 'gd-run-a' : 'gd-run-b');
        cell.textContent = fixed(value);
        row.append(cell);
      });
      return row;
    });
    get('gd-test-rows').replaceChildren(...testRows);
    get('gd-world-result').textContent = `${RUNS[winner].name} has lower test error in World ${selectedWorld === 0 ? 'A' : 'B'}.`;
  }

  function renderPaths() {
    if (stage !== 5) return;
    const endings = histories.map(history => history[STEPS]);
    get('gd-plot-description').textContent = 'Both runs reach a mean training prediction of 1. ' +
      endings.map((state, i) => `${RUNS[i].name} ends at w₃ ${fixed(state.unseen)}.`).join(' ');
    draw(document, plot, histories, STEPS);
  }

  function showStage(value, focus = true) {
    stage = value;
    stages.forEach((panel, i) => { panel.hidden = i + 1 !== stage; });
    get('gd-progress').textContent = `Step ${stage} of ${stages.length}`;
    updateNavigation();
    if (stage === 4) renderOutcome();
    if (stage === 5) renderPaths();
    if (focus) get(`gd-heading-${stage}`).focus();
  }

  function resetTraining() {
    stop();
    step = 0;
    started = false;
    completed = false;
    selectedWorld = null;
    get('gd-world-0').checked = false;
    get('gd-world-1').checked = false;
    reveal.hidden = true;
    get('gd-test-rows').replaceChildren();
    for (const id of ['gd-world-result', 'gd-world-name', 'gd-world-coefficients', 'gd-test-mse-0', 'gd-test-mse-1']) {
      get(id).textContent = '';
    }
    histories = RUNS.map(run => optimize(run.initial, Number(rate.value)));
    renderTraining();
  }

  function restart(focus = true) {
    get('gd-example-0').checked = true;
    get('gd-example-1').checked = false;
    get('gd-training-details').open = false;
    get('gd-math-details').open = false;
    fit.value = '0';
    rate.value = '0.4';
    resetTraining();
    renderNeuron(get);
    renderExactFit(get);
    showStage(1, focus);
  }

  for (const id of ['gd-example-0', 'gd-example-1']) {
    get(id).addEventListener('change', () => renderNeuron(get));
  }
  fit.addEventListener('input', () => renderExactFit(get));
  for (const [id, value] of [['gd-fit-start', '0'], ['gd-fit-end', '1']]) {
    get(id).addEventListener('click', () => {
      fit.value = value;
      renderExactFit(get);
    });
  }

  rate.addEventListener('change', resetTraining);
  slider.max = String(STEPS);
  slider.addEventListener('input', () => {
    if (!started) return;
    stop();
    step = Number(slider.value);
    if (step === STEPS) completed = true;
    renderTraining();
  });
  train.addEventListener('click', () => {
    stop();
    started = true;
    step = 0;
    if (timing.matchMedia?.('(prefers-reduced-motion: reduce)').matches) {
      step = STEPS;
      completed = true;
    } else {
      timer = timing.setInterval(() => {
        step += 1;
        if (step === STEPS) {
          stop();
          completed = true;
        }
        renderTraining();
      }, 65);
    }
    renderTraining();
  });

  WORLDS.forEach((_, i) => {
    const input = get(`gd-world-${i}`);
    input.addEventListener('change', () => {
      if (stage !== 4 || !completed || !input.checked) return;
      selectedWorld = i;
      renderOutcome();
      updateNavigation();
    });
  });
  previous.addEventListener('click', () => {
    if (!previous.disabled) showStage(stage - 1);
  });
  next.addEventListener('click', () => {
    if (!next.disabled && !next.hidden) showStage(stage + 1);
  });
  get('gd-restart').addEventListener('click', () => restart());

  restart(false);
  const observer = new timing.ResizeObserver(renderPaths);
  observer.observe(plot);
}

if (typeof document !== 'undefined') mountImplicitBias(document);

export const DOMAIN = 2 * Math.PI;
export const TEST_GRID = Array.from({ length: 4096 }, (_, i) => (i + 0.5) / 4096);

function product(t, nodes) {
  return nodes.reduce((value, node) => value * (t - node), 1);
}

function maxProductMagnitude(nodes) {
  let maximum = 0;
  for (let i = 1; i < nodes.length; i++) {
    let left = nodes[i - 1];
    let right = nodes[i];

    // The log derivative decreases from +infinity to -infinity in each gap.
    // Its unique zero is the maximum of |product| in that gap.
    for (let step = 0; step < 48; step++) {
      const mid = (left + right) / 2;
      const slope = nodes.reduce((sum, node) => sum + 1 / (mid - node), 0);
      if (slope > 0) left = mid;
      else right = mid;
    }
    maximum = Math.max(maximum, Math.abs(product((left + right) / 2, nodes)));
  }
  return maximum;
}

export function createModel(count, values) {
  // Work with t = x / (2π) to keep products and interpolation weights scaled.
  const nodes = Array.from({ length: count }, (_, i) => i / (count - 1));
  const observations = values ? [...values] : nodes.map(t => Math.sin(DOMAIN * t));
  const weights = nodes.map((t, i) => (
    1 / nodes.reduce((value, node, j) => i === j ? value : value * (t - node), 1)
  ));
  const scale = maxProductMagnitude(nodes);

  function baseline(t) {
    let numerator = 0;
    let denominator = 0;
    for (let i = 0; i < count; i++) {
      if (t === nodes[i]) return observations[i];
      const term = weights[i] / (t - nodes[i]);
      numerator += term * observations[i];
      denominator += term;
    }
    return numerator / denominator;
  }

  const wiggle = t => product(t, nodes) / scale;
  // This construction illustrates solution ambiguity. Neither curve is
  // presented as evidence of a particular learning algorithm's implicit bias.
  const alternative = (t, alpha) => baseline(t) + alpha * wiggle(t);

  return { nodes, observations, baseline, wiggle, alternative };
}

const sine = t => Math.sin(DOMAIN * t);

export function meanSquaredError(grid, predict, target = sine) {
  const sum = grid.reduce((total, t, i) => total + (predict(t) - target(t, i)) ** 2, 0);
  return sum / grid.length;
}

export function trainingErrors(model, alpha) {
  const observation = (_, i) => model.observations[i];
  return {
    baselineTrain: meanSquaredError(model.nodes, model.baseline, observation),
    alternativeTrain: meanSquaredError(model.nodes, t => model.alternative(t, alpha), observation),
  };
}

export function metrics(model, alpha) {
  const test = TEST_GRID.filter(t => !model.nodes.includes(t));
  return {
    ...trainingErrors(model, alpha),
    baselineTest: meanSquaredError(test, model.baseline),
    alternativeTest: meanSquaredError(test, t => model.alternative(t, alpha)),
    testCount: test.length,
  };
}

export function referenceWinner(baseline, alternative) {
  const tolerance = 1e-12 + 1e-9 * Math.max(baseline, alternative);
  if (Math.abs(baseline - alternative) <= tolerance) return 'tie';
  return baseline < alternative ? 'baseline' : 'alternative';
}

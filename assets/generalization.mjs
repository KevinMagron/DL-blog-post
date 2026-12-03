import { predict, UNSEEN } from './gradient-descent.mjs';

// These rules are deliberately the analytical limits of the two training runs.
// The worlds share training examples and differ only in their unseen targets.
export const WORLDS = [
  { name: 'World A · minimum-norm rule', thirds: [1, 1, 2] },
  { name: 'World B · alternative rule', thirds: [-2, -2, 5] },
];
export const TEST_INPUTS = [UNSEEN, [1, 0, 0], [1, 1, 0], [1, 1, 1]];

export function evaluateWorld(world, learnedWeights) {
  const truth = world.thirds.map(numerator => numerator / 3);
  const rows = TEST_INPUTS.map(input => ({
    input,
    target: predict(truth, input),
    predictions: learnedWeights.map(weights => predict(weights, input)),
  }));
  const mse = learnedWeights.map((_, i) => rows.reduce((sum, row) =>
    sum + (row.predictions[i] - row.target) ** 2, 0) / rows.length);
  return { rows, mse };
}

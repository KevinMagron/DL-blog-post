export const TRAINING = [
  { x: [1, 0, 1], y: 1 },
  { x: [0, 1, 1], y: 1 },
];
export const UNSEEN = [0, 0, 1];
export const RUNS = [
  { name: 'Run A', initial: [0, 0, 0] },
  { name: 'Run B', initial: [-1, -1, 1] },
];
export const STEPS = 64;

export function predict(weights, input) {
  return input.reduce((sum, coordinate, i) => sum + coordinate * weights[i], 0);
}

function trainingState(weights) {
  const predictions = TRAINING.map(example => predict(weights, example.x));
  const residuals = predictions.map((prediction, i) => prediction - TRAINING[i].y);
  const mse = residuals.reduce((sum, residual) => sum + residual ** 2, 0) / TRAINING.length;
  return { weights, predictions, residuals, mse, loss: mse / 2, unseen: predict(weights, UNSEEN) };
}

export function optimize(initial, rate, steps = STEPS) {
  const history = [trainingState([...initial])];
  for (let step = 0; step < steps; step++) {
    const { weights, residuals } = history[step];
    // ∇L = Xᵀ(Xw − y) / n. Updates lie in the row space of X,
    // preserving the component along the null direction (−1, −1, 1).
    const next = weights.map((weight, j) => {
      const gradient = TRAINING.reduce((sum, example, i) =>
        sum + example.x[j] * residuals[i], 0) / TRAINING.length;
      return weight - rate * gradient;
    });
    history.push(trainingState(next));
  }
  return history;
}

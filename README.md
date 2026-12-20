# Neural Networks From Scratch → PyTorch CNN

Builds a neural network from first principles — forward pass,
backprop, optimizers, all in raw NumPy — before touching PyTorch,
then finishes with a PyTorch CNN on Fashion-MNIST.

## Why NumPy before PyTorch

From the project's decision log: building forward pass and backprop
by hand first means PyTorch's autograd stops being a black box —
it's automating exactly the derivative bookkeeping that gets done
manually here first. Same approach as doing gradient descent from
scratch before reaching for scikit-learn.

## The throughline (this is the part worth saying out loud in an interview)

This week isn't a set of disconnected topics — each piece is a
direct extension of something already covered:

- A single neuron (`neuron.py`) **is** logistic regression — same
  equation, same sigmoid, same gradient descent, just reframed.
- Backprop (`backprop.py`) is gradient descent extended via the
  chain rule to handle multiple stacked layers instead of one
  equation.
- Vanishing gradients are the same bias-variance-style tradeoff as
  every other complexity knob: depth adds representational power
  but creates its own failure mode (gradients shrinking to
  near-zero) — same shape of problem, new mechanism.
- Softmax + cross-entropy generalizes sigmoid + log-loss from 2
  classes to N, which is why they're always paired.
- Adam (`optimizers.py`) is momentum plus plain gradient descent,
  made adaptive per-parameter — an extension of the same
  update-the-weights-downhill idea, not a different algorithm.
- The CNN (`day4_week4_pytorch_cnn.py`) solves the same
  curse-of-dimensionality problem KNN runs into on image data — too
  many parameters, not enough structure — by sharing parameters
  (convolution) instead of reducing dimensions.
- Confusion-matrix evaluation (`cnn_evaluation.py`) is precision/recall
  run once per class, not new math.

## Structure

- `neuron.py` → `backprop.py` → `optimizers.py` → `pytorch_basics.py` → `day4_week4_pytorch_cnn.py` → `cnn_evaluation.py`
- `day1_week4_forward_pass.py` through `day5_week4_cnn_evaluation.py` are the day-by-day build log matching the above
- Supporting plots: `training_loss_curve.png`, `optimizer_comparison.png`, `linearity_collapse_proof.png`, `before_after_training.png`, `cnn_confusion_matrix.png`, `misclassified_examples.png`

## Results

Final model: a PyTorch CNN on Fashion-MNIST, evaluated with a full
confusion matrix and misclassified-example inspection rather than
accuracy alone (`cnn_confusion_matrix.png`, `misclassified_examples.png`).

## Running it

```bash
git clone https://github.com/ansharoraiitd/neural-networks
pip install -r requirements.txt
python day1_week4_forward_pass.py   # numpy from-scratch sequence
python day4_week4_pytorch_cnn.py    # PyTorch CNN
python cnn_evaluation.py            # confusion matrix + misclassified examples
```

## Tech stack

Python · NumPy · PyTorch · Matplotlib

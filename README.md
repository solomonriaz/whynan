# whynan

**Finds out why training blew up, by replaying it and changing one thing at a time.**

```python
step = whynan.watch(step, model, optimizer)  # one line; then train as before
```

Four hundred steps later, the loss is NaN. Instead of a stack trace you get this
([`examples/house_prices.py`](examples/house_prices.py), unedited output):

<!-- example -->
```
step 412 failed: the loss is NaN

Cause: the data. Example 17 of batch 412 breaks the step; everything else works on the same weights.

First bad number
  log of -1
  house_prices.py:17  loss = F.mse_loss(model(features).squeeze(1), torch.log(price))

Experiments (597 steps replayed)
  FAIL nothing changed                                      fails again; 113 of 113 losses identical to the last bit
  ok   other batches, same weights                          3 of 3 work
  FAIL this batch, weights from the start of the recording  fails too
  ok   this batch with a replacement for example 17         works
  ok   skipping step 412                                    survives all 124 steps
  FAIL clipping gradients at 0.14, their median             fails again
  FAIL a tenth of the learning rate                         fails again

Try: look at that example, and guard the operation above against such input.
```
<!-- /example -->

The usual tools tell you *where* a NaN appeared. They leave you to guess why: is it the data, the learning rate,
half precision, or were the weights already ruined long before? Those are questions about what would have happened
otherwise, so `whynan` finds out. It keeps enough history to run the last hundred steps again, exactly as
they were. Then it runs them with one thing changed, over and over, until it knows what makes the failure
go away and what does not.

```bash
pip install git+https://github.com/solomonriaz/whynan
```

## What it can tell you

| verdict | what it rests on |
|---|---|
| **the data**, down to the example | other batches work on the same weights; this one works once those examples are swapped for others |
| **the data, with a delay** | one batch ruined the weights steps before anything showed, and another batch in its place would not have |
| **the random numbers** | the same batch on the same weights works with other draws of dropout or augmentation |
| **an optimizer setting** | it is out of range, such as momentum above 1, and the same steps survive once it is back in range |
| **the learning rate** | it jumped at one step, and any other batch does the same damage there |
| **half precision** | the same steps survive in float32 |
| **unstable optimisation** | no single batch is to blame, and a lower learning rate or clipping prevents it |
| **something outside the step** | the replay does not fail: between two steps, somebody else changed the weights |
| **not found** | nothing it tried helps, and it says so |

It also traces the failing step operation by operation, through the backward pass and the optimizer, to the first
number that went bad, and names the line of *your* code behind it. A `-inf` that a mask put there on purpose is
not blamed for what a later operation makes of it.

When it is done, the model and the optimizer are back in the state they were in before the failure. You can catch
`whynan.TrainingFailed`, skip `report.culprit`, and carry on.

## Does it work?

[`benchmark/`](benchmark) breaks training runs on purpose: a small GPT, a convolutional network and a regression,
each with a known fault planted at a random step. The rules were written with ten kinds of fault at hand. Then they
were frozen ([`f9e37a4`](../../commit/f9e37a4)), nine new kinds were written, and those were diagnosed once:

<!-- held-out -->
| what was broken | runs | cause named | right step | right examples |
|---|---:|---:|---:|---:|
| constant feature | 5 | 5 of 5 | 5 of 5 |  |
| twins | 5 | 5 of 5 | 5 of 5 | 5 of 5 |
| label out of range | 5 | 5 of 5 | 5 of 5 | 5 of 5 |
| flipped bit | 11 | 11 of 11 | 11 of 11 |  |
| damaged optimizer state | 15 | 15 of 15 | 0 of 15 |  |
| confident mistake | 5 | 5 of 5 | 5 of 5 | 5 of 5 |
| wrong schedule from some step on | 7 | 7 of 7 | 5 of 7 |  |
| momentum above one | 15 | 5 of 15 |  |  |
| temperature in half precision | 10 | 10 of 10 |  |  |
| **all held-out faults** | **78** | **68 of 78** | **36 of 53** | **15 of 15** |
<!-- /held-out -->

It never named a wrong cause. In the ten runs it missed, where the optimizer's momentum had been set above 1, it
answered "not found". Steps that are off are off by one: a damaged optimizer only shows in the loss of the
step after next. Since that run, three things have changed: how reports word that case, the search for the first bad number, which had
pointed at a gradient where an infinite loss came first, and a new experiment for settings no optimizer can work with
(momentum or betas of 1 or more, a negative learning rate, epsilon or weight decay): it replays the steps with those
settings back in range.

<!-- since -->
On the current code, the same faults get the right cause in 78 of 78 runs and a wrong one in 0. That is no longer a test on unseen faults: the missed runs are what prompted the new experiment.
<!-- /since -->

<!-- dev -->
On the 10 kinds of fault used while writing the rules, it names the cause in 99 of 99 runs.
<!-- /dev -->

**Cost.** Watching adds 1% or less to a training step ([`benchmark/overhead.py`](benchmark/overhead.py); models of 7M and 27M
parameters, a laptop GPU, a snapshot every 100 steps). It does read the loss after every step, which waits for the
GPU. If you log the loss anyway, that changes nothing. A recording holds up to two snapshots of weights, gradients and
optimizer state, and the batches since the older one: 880 MB for the larger model, whose weights take 110 MB. A
diagnosis takes as long as a few hundred to a few thousand training steps.

## Using it

```python
step = whynan.watch(
    step,  # takes a batch; does forward, backward and update; returns the loss
    model,
    optimizer,
    also=[scheduler, scaler],  # whatever else the step changes and has a state_dict
    every=100,  # steps between snapshots: at least this many can be replayed
    spike=100,  # optional: a loss this many times the recent median is a failure too
    on_failure="record",  # on a cluster: write a file instead of diagnosing on the spot
)
report = whynan.load("whynan-step412.pt", step, model, optimizer)  # ... and examine it on your own machine
```

The random state of Python, NumPy and PyTorch, the learning rate and the other optimizer settings are recorded
with every step, so they may change between steps.

## Limits

* The step has to be a function of the batch, the model, the optimizer and what is listed in `also`. If it
  depends on something else, such as a counter in a closure, the replay will not match. `whynan` notices and says so, but
  it cannot go further.
* Replays are exact where the hardware is. Some GPU operations add numbers in varying order. The report states how many
  losses were reproduced to the last bit.
* One process. With distributed training, every rank would have to replay together. That is not implemented.
* The faults in the benchmark are synthetic, and the models small. If it gives you a wrong answer on a real run, the
  recording made by `on_failure="record"` is exactly what I would like to see.

## Related work

[DeepLocalize](https://arxiv.org/abs/2103.03376), [AutoTrainer](https://doi.org/10.1109/ICSE43902.2021.00043) and
[DeepDiagnosis](https://arxiv.org/abs/2112.04036) watch training for symptoms and map them to likely faults.
`torch.autograd.detect_anomaly` names the backward function that first returned NaN. `whynan` is closer to delta
debugging ([Zeller and Hildebrandt, 2002](https://doi.org/10.1109/32.988498)), which it uses to find the examples.

MIT license.

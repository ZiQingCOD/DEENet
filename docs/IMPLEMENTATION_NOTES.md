# Implementation notes

## Grouped convolution

The concatenation of a 64-channel semantic feature and the one-channel gate has
65 channels. Five groups require both convolution sides to be divisible by five.
The implementation therefore uses a 65-to-65 grouped 3 x 3 convolution followed
by a 1 x 1 convolution from 65 to 64 channels.

## Gradient gate

The Sobel response is reduced across edge-feature channels. Each image is
normalised by its spatial maximum. The Sigmoid output is bounded between 0.5 and
approximately 0.98 with the fixed scale of 4.

## Edge gate

NCD gates in probability space and converts the result back to a logit. This
keeps the public output compatible with `binary_cross_entropy_with_logits` and
avoids applying Sigmoid twice in the loss.

## Device handling

`auto` selects CUDA, then Apple MPS, then CPU. Mixed precision remains CUDA-only.
Checkpoint RNG metadata includes Python, NumPy, CPU and available accelerator
state using only safe serialisable values.

## Reproduction boundary

The code is a reference implementation. It does not include the manuscript's
original checkpoint, full run log or per-image outputs. Software verification
does not establish exact numerical reproduction.

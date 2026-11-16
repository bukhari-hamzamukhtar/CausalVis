# vlm_real — what is being measured, fixed before the answers were read

Written 2026-11-16, after the motion profiles came back and **before** either GPU shard
finished. At this point the only model output seen from the real run is the 8-clip smoke
(2% of the set), which was used to check the plumbing, the memory and the reply parser.

## The claim under test

On CLEVRER the model answered from the wording of the question rather than from the frames.
The objection is that CLEVRER is rendered. The claim is that the same failure appears on real
footage, and that the diagnostic which exposes it needs no labels and no particular dataset.

## The intervention

Car Crash Dataset, 400 clips, balanced 53% ego-involved, 40% night, 42% adverse weather.
The accident never starts before frame 31 in any of CCD's 1,500 clips, so each clip supplies
its own control:

- `full` 16 frames over frames 1..50, the collision is in them
- `pre` 16 frames over frames 1..30, it is not, same road, same weather, same traffic
- `blind` no frames

The `full` minus `pre` gap on statement 1 is the primary measure. It is immune to a standing
yes- or no-bias, because a bias moves both windows together.

## Visibility, fixed now

CCD labels the frame an accident starts on. It does not say whether a reader could tell.
Measured for all 400 clips (`motion_kernel.py`, `visibility.py`): the largest frame-to-frame
change from 2 frames before the onset to 5 after, divided by the median change over frames
8..24 of the same clip, so constant camera motion cancels.

Distribution: p10 1.01x, p25 1.35x, median 2.33x, p75 4.98x, p90 11.11x. Below 1.2x,
17.2% of clips; below 1.5x, 30.2%; below 2.0x, 42.8%.

**The primary subset is ratio >= 2.0x**, 229 of 400 clips. Chosen as a round number near the
measured median, now, with no model accuracy from the full run in hand.

- The whole 400 is reported beside it, always.
- Accuracy against the ratio is reported by decile, so nothing rests on the threshold.
- A model answering "no collision" on a clip below the threshold is not counted as a miss in
  the primary reading. Grading a model against evidence that is not on the screen is the
  flaw this project already documented in CLEVRER's key, where 20.7% of annotated collisions
  were invisible to any measurement we could make.

## What would count as the claim failing

- The `full` minus `pre` gap on statement 1 being large and positive on the visible subset,
  say above 40 points. That would mean the event does reach the model and the CLEVRER result
  does not transfer to real video.
- The appearance statements scoring at or below the trivial rate. That would mean the model
  is reading nothing at all, and the result would say the probe was too hard rather than
  that events specifically fail to land.

Both are reportable outcomes. The submission text is written after the numbers, not before.

## Known caveats, recorded before the result

- The frames carry a burned-in timestamp, so the night statement can in principle be read off
  the clock rather than the picture.
- `pre` is the first 3 seconds and `full` is the whole 5, so the two windows differ in span
  as well as in whether the collision is in them.
- Ego-involved accidents are far more visible than witnessed ones (median 4.07x against
  1.43x), so the visible subset is tilted towards ego-involved clips. Statement 2 is
  therefore reported on the whole set as well.
- One model, one seed, greedy decoding. Nothing here says anything about other models.

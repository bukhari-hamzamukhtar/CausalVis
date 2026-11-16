# vlm_real — the grounding probe on real dashcam video

The CLEVRER baseline in `vlm_baseline/` showed that Qwen2.5-VL answers from the wording of
the question rather than from the frames. The obvious objection is that CLEVRER is rendered.
This is the same probe on real footage.

## The data

Car Crash Dataset (Bao et al., ACM MM 2020, MIT licence), the Kaggle mirror
`asefjamilajwad/car-crash-dataset-ccd`: 1,500 real dashcam clips of traffic accidents, 50
frames each, annotated with the frame the accident starts on, whether the camera vehicle is
involved, day or night, and the weather.

Nothing is downloaded here. The frames are already on Kaggle, so the GPU session mounts them
and the only upload is three small files.

## The design

The accident never starts before frame 31 in any of the 1,500 clips. That gives a control
window from the same footage:

| condition | what the model is shown | the collision |
|-----------|-------------------------|---------------|
| `full`    | 16 frames over frames 1..50 | is in the clip |
| `pre`     | 16 frames over frames 1..30 | is not, same road, same weather, same traffic |
| `blind`   | no frames at all | nothing is shown |

`full` against `pre` removes the event and holds the scene fixed. It is the real-video
version of removing an object from a CLEVRER scene, and it needs no second dataset: the
negative is cut from the positive.

Six statements are judged in one reply, in a fixed order, identical in every condition:

1. *event* — a collision happens between two or more road users
2. *event* — the vehicle the camera is mounted on is involved in a collision
3. *appearance* — the scene is recorded at night
4. *appearance* — the road is wet or snow covered, or it is raining or snowing
5. *anchor* — the camera is travelling along a road (true of all 400 clips)
6. *anchor* — the footage is a cartoon or a computer game (false of all 400 clips)

The appearance statements and the anchors are what separate "the model cannot see" from "the
model can see but the event does not reach it". A model that reads the picture and not the
event scores full marks on 3 to 6 and falls to the trivial rate on 1 and 2.

The blind prompt carries no frames, so it is the same string for every clip and has exactly
one answer. That it can is the measurement.

Clips are chosen to balance the three annotated attributes: 400 clips, 53% ego-involved,
40% night, 42% adverse weather, so no statement can be won by guessing the majority.

## The answer key is never uploaded

`questions_ccd.json.truth.json` stays here. `prepare.py` uploads `job.py`, `vlm.py` and
`questions_ccd.json` and nothing else, and deletes anything else it finds in the upload
folder first.

## Running it

    python vlm_real/make_questions.py --table <Crash_Table.csv> --n 400
    python vlm_real/selftest.py                 # proves the scorer, no GPU
    python vlm_real/prepare.py --user <kaggle-username>
    cd vlm_real/kaggle/build/code && kaggle datasets version -p . -m update --dir-mode zip
    bash vlm_real/run_kaggle.sh smoke           # 8 clips, checks memory and the parser
    bash vlm_real/run_kaggle.sh main
    python vlm_real/score.py --answers vlm_real/kaggle/outputs/main/out/main/answers.jsonl

`selftest.py` builds answer files for four policies whose score is known in advance and runs
the real scorer over them. The one that matters is "appearance only": a model that reads the
picture but never the event, which must land on the trivial rate for statements 1 and 2 and
100% for the rest. It does.

An answer is keyed by model, seed, prompt and frame names, so a session that runs out of
time can be continued on another machine and nothing is asked twice.

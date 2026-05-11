# HANDWAVE

> gesture-driven DJ mixer, synthesizer, and granular processor  
> hands only. no controllers. no keyboard. just air.

## quick start

```bash
# install dependencies
cd handwave
make install

# run gesture engine (step 1)
make run
```

The install step downloads the MediaPipe hand landmarker model to
`assets/hand_landmarker.task`.

This project expects Python 3.11 for MediaPipe. If you have 3.10 instead, run:

```bash
make install PYTHON_BIN=python3.10
```

## audio (temporary)

The current build includes a minimal Python synth so you can hear output
immediately. It maps right-hand controls to pitch and uses left-hand
crossfade as volume. This will be replaced by the C++ engine later.

## controls

Press `q` to quit. Press `m` to toggle debug terminal output.

### right hand
- **flat open** → MODE A (filter): hand height controls LP cutoff, rotation controls HP cutoff
- **thumb+index** → filter sweep submode: pinch gap spreads HP/LP, rotation controls resonance
- **thumb+middle** → reverb submode: pinch gap controls reverb wet
- **peace sign** → MODE B (synth): height→cutoff, rotation→resonance, pinch→LFO, curl→detune
- **index point** → MODE C (granular): height→scrub, pinch→grain size, rotation→scatter
- **flick up** → effect trigger / grain freeze toggle

### left hand
- **flat open** → crossfade position (hand height)
- **fist** → mute
- **middle finger only** → merge/transition ready mode
- **index only** → tempo nudge mode
- **flick up** → confirm transition
- **flick down** → abort transition

## build order

See `HANDWAVE_ARCHITECTURE.md` for the full 10-step build plan.  
Currently on **Step 1: Gesture Engine**.

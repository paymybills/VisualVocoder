"""
Gesture engine — combines all gesture modules into a unified parameter output.

This is the central hub:
  - Takes smoothed landmarks from both hands
  - Runs chord detection, flick detection, feature extraction
  - Maps current mode + gestures → parameter dict
  - Prints debug output to terminal (Step 1 verification)

Later steps will have this write to shared memory instead of printing.
"""

import time
from dataclasses import dataclass, field
from typing import Optional, Dict, Any

from .chords import (
    ChordEngine, ChordState,
    LEFT_CHORDS, RIGHT_CHORDS,
)
from .flick import FlickDetector, FlickEvent
from .features import extract_features, HandFeatures
from .rotation import extract_rotation


# Mode mapping from right hand chords
MODE_MAP = {
    "FILTER":       0,   # MODE A
    "FILTER_SWEEP": 0,   # MODE A submode
    "REVERB":       0,   # MODE A submode
    "SYNTH":        1,   # MODE B
    "GRANULAR":     2,   # MODE C
}

MODE_NAMES = {0: "FILTER", 1: "SYNTH", 2: "GRANULAR"}


@dataclass
class EngineParams:
    """All parameters that will be written to shared memory."""
    # mode
    mode: int = 0

    # right hand — MODE A filter
    lp_cutoff: float = 1.0
    hp_cutoff: float = 0.0
    lp_resonance: float = 0.0
    hp_resonance: float = 0.0
    reverb_wet: float = 0.0
    eq_mid_gain: float = 0.5
    effect_trigger: int = 0

    # right hand — MODE B synth
    synth_cutoff: float = 0.5
    synth_resonance: float = 0.0
    synth_detune: float = 0.0
    synth_lfo_rate: float = 0.0
    synth_chord: int = 0
    vocoder_wet: float = 0.0

    # right hand — MODE C granular
    grain_position: float = 0.0
    grain_size: float = 0.5
    grain_scatter: float = 0.0
    grain_freeze: int = 0

    # left hand
    tempo_nudge: float = 0.5
    crossfade: float = 0.0
    queue_next: int = 0
    transition_confirm: int = 0
    transition_abort: int = 0
    mute: int = 0

    # debug info
    left_chord: str = "NEUTRAL"
    right_chord: str = "FILTER"
    left_fingers: tuple = (1, 1, 1, 1, 1)
    right_fingers: tuple = (1, 1, 1, 1, 1)
    left_flick: Optional[str] = None
    right_flick: Optional[str] = None


class GestureEngine:
    """
    Central gesture processing engine.
    
    Combines chord detection, flick detection, and continuous
    feature extraction for both hands into a unified parameter set.
    """

    def __init__(self):
        # chord engines
        self.left_chord = ChordEngine(LEFT_CHORDS, handedness="Left")
        self.right_chord = ChordEngine(RIGHT_CHORDS, handedness="Right")

        # flick detectors
        self.left_flick = FlickDetector()
        self.right_flick = FlickDetector()

        # state
        self.params = EngineParams()
        self._grain_frozen = False  # toggle state

        # frame counter
        self.frame_count = 0

    def update(self, left_landmarks=None, right_landmarks=None) -> EngineParams:
        """
        Process landmarks from both hands and compute all parameters.
        
        Args:
            left_landmarks: list of 21 (x,y,z) tuples for left hand, or None
            right_landmarks: list of 21 (x,y,z) tuples for right hand, or None
            
        Returns:
            EngineParams with all current values
        """
        self.frame_count += 1

        # Reset momentary triggers
        self.params.effect_trigger = 0
        self.params.transition_confirm = 0
        self.params.transition_abort = 0
        self.params.queue_next = 0
        self.params.left_flick = None
        self.params.right_flick = None

        # --- RIGHT HAND ---
        if right_landmarks is not None:
            self._process_right(right_landmarks)

        # --- LEFT HAND ---
        if left_landmarks is not None:
            self._process_left(left_landmarks)

        return self.params

    def _process_right(self, landmarks):
        """Process right hand for mode and mode-specific parameters."""
        # Chord detection
        chord_state = self.right_chord.update(landmarks)
        self.params.right_chord = chord_state.current_chord or "NONE"
        self.params.right_fingers = chord_state.raw_fingers

        # Mode from chord
        if chord_state.current_chord and chord_state.current_chord in MODE_MAP:
            self.params.mode = MODE_MAP[chord_state.current_chord]

        # Flick detection
        flick = self.right_flick.update(landmarks)
        if flick:
            self.params.right_flick = flick.direction
            if flick.direction == "up":
                if self.params.mode == 2:  # granular
                    self._grain_frozen = not self._grain_frozen
                    self.params.grain_freeze = int(self._grain_frozen)
                else:
                    self.params.effect_trigger = 1

        # Feature extraction
        features = extract_features(landmarks)

        # Map features to params based on current mode
        if self.params.mode == 0:
            self._map_filter_mode(features, chord_state)
        elif self.params.mode == 1:
            self._map_synth_mode(features)
        elif self.params.mode == 2:
            self._map_granular_mode(features)

    def _process_left(self, landmarks):
        """Process left hand for transport controls."""
        # Chord detection
        chord_state = self.left_chord.update(landmarks)
        self.params.left_chord = chord_state.current_chord or "NONE"
        self.params.left_fingers = chord_state.raw_fingers

        # Flick detection
        flick = self.left_flick.update(landmarks)
        if flick:
            self.params.left_flick = flick.direction
            if flick.direction == "up":
                self.params.transition_confirm = 1
            elif flick.direction == "down":
                self.params.transition_abort = 1

        # Feature extraction
        features = extract_features(landmarks)

        chord = chord_state.current_chord

        if chord == "MUTE":
            self.params.mute = 1
        else:
            self.params.mute = 0

        if chord == "MERGE_READY":
            # pinch middle-thumb: small gap = tempo nudge down
            # large gap = queue next
            if features.pinch_middle_thumb < 0.3:
                self.params.tempo_nudge = max(0.0,
                    self.params.tempo_nudge - 0.02)
            elif features.pinch_middle_thumb > 0.7:
                self.params.queue_next = 1

        elif chord == "NUDGE_UP":
            self.params.tempo_nudge = features.wrist_height

        elif chord == "NEUTRAL":
            # flat open: crossfade position from hand height
            self.params.crossfade = features.wrist_height

    def _map_filter_mode(self, features: HandFeatures, chord_state: ChordState):
        """MODE A: Filter mode parameter mapping."""
        chord = chord_state.current_chord

        if chord == "FILTER_SWEEP":
            # Pinch submode: gap controls cutoff spread
            spread = features.pinch_index_thumb
            self.params.lp_cutoff = min(1.0, 0.5 + spread * 0.5)
            self.params.hp_cutoff = max(0.0, 0.5 - spread * 0.5)
            self.params.lp_resonance = features.palm_rotation
            self.params.hp_resonance = 1.0 - features.palm_rotation

        elif chord == "REVERB":
            # Reverb submode: middle-thumb gap controls wet
            self.params.reverb_wet = 1.0 - features.pinch_middle_thumb

        else:
            # Default flat open: height → LP, rotation → HP
            self.params.lp_cutoff = features.wrist_height
            self.params.hp_cutoff = features.palm_rotation

    def _map_synth_mode(self, features: HandFeatures):
        """MODE B: Synth mode parameter mapping."""
        self.params.synth_cutoff = features.wrist_height
        self.params.synth_resonance = features.palm_rotation
        self.params.synth_lfo_rate = features.pinch_index_thumb
        self.params.synth_detune = features.mean_curl
        self.params.vocoder_wet = features.hand_openness

    def _map_granular_mode(self, features: HandFeatures):
        """MODE C: Granular mode parameter mapping."""
        self.params.grain_position = features.wrist_height
        self.params.grain_size = features.pinch_index_thumb
        self.params.grain_scatter = features.palm_rotation

    def format_debug(self) -> str:
        """Format current state for terminal debug output."""
        p = self.params
        mode_name = MODE_NAMES.get(p.mode, "???")

        lines = [
            f"\033[2J\033[H",  # clear screen
            f"╔══════════════════════════════════════════════════════════════╗",
            f"║  H A N D W A V E   —   gesture engine v0.1                 ║",
            f"╠══════════════════════════════════════════════════════════════╣",
            f"║  MODE: {mode_name:10s}  frame: {self.frame_count:6d}               ║",
            f"╠══════════════════════════════════════════════════════════════╣",
            f"║  LEFT HAND                                                 ║",
            f"║    chord: {p.left_chord:15s}  fingers: {p.left_fingers}     ║",
            f"║    crossfade: {p.crossfade:.2f}   tempo: {p.tempo_nudge:.2f}   mute: {p.mute}        ║",
        ]

        if p.left_flick:
            lines.append(
            f"║    *** FLICK {p.left_flick.upper():4s} ***                                   ║"
            )

        lines.extend([
            f"╠══════════════════════════════════════════════════════════════╣",
            f"║  RIGHT HAND                                                ║",
            f"║    chord: {p.right_chord:15s}  fingers: {p.right_fingers}   ║",
        ])

        if p.mode == 0:
            lines.extend([
            f"║    LP cutoff: {p.lp_cutoff:.2f}   HP cutoff: {p.hp_cutoff:.2f}              ║",
            f"║    LP reso:   {p.lp_resonance:.2f}   HP reso:   {p.hp_resonance:.2f}              ║",
            f"║    reverb:    {p.reverb_wet:.2f}                                    ║",
            ])
        elif p.mode == 1:
            lines.extend([
            f"║    cutoff:  {p.synth_cutoff:.2f}  reso: {p.synth_resonance:.2f}  detune: {p.synth_detune:.2f}     ║",
            f"║    LFO:     {p.synth_lfo_rate:.2f}  vocoder: {p.vocoder_wet:.2f}                  ║",
            ])
        elif p.mode == 2:
            lines.extend([
            f"║    position: {p.grain_position:.2f}  size: {p.grain_size:.2f}  scatter: {p.grain_scatter:.2f}   ║",
            f"║    freeze:   {p.grain_freeze}                                       ║",
            ])

        if p.right_flick:
            lines.append(
            f"║    *** FLICK {p.right_flick.upper():4s} ***                                   ║"
            )
        if p.effect_trigger:
            lines.append(
            f"║    *** EFFECT TRIGGERED ***                                 ║"
            )

        lines.append(
            f"╚══════════════════════════════════════════════════════════════╝"
        )

        return "\n".join(lines)

    def reset(self):
        self.left_chord.reset()
        self.right_chord.reset()
        self.left_flick.reset()
        self.right_flick.reset()
        self.params = EngineParams()
        self._grain_frozen = False
        self.frame_count = 0

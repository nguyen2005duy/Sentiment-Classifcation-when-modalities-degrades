# MEFD framing (corrected)

MEFD labels are EMOTION-ELICITATION CONDITIONS (which film clip was chosen to elicit the emotion),
not per-clip facial-expression annotations. The per-subject CSVs mark neutral/emotion segment starts.
Our 146-clip manifest uses filename prefixes and drops the neutral/baseline condition.

- n = 146; class counts: {'angry': 37, 'fearful': 37, 'happy': 36, 'sad': 36}
- majority-class baseline accuracy = 0.2534 (chance for balanced 4-way = 0.25)
- shuffled-label control: a model trained on randomly permuted labels is bounded near the majority baseline
- MEFD clip durations: 117-435 s (median 274 s); face detected in all 40 sampled middle frames;
  median face area = 5.7% of frame -> small faces, cinema shots
- CONSEQUENCE: the earlier 4-way MEFD accuracy (~0.25) is NOT a mask-invariance measure;
  it reflects label provenance + domain mismatch. Use MSD-E (unavailable, request) / EmoHeVRDB /
  synthetic masked held-out corpora for real-masked evaluation, and report MEFD as elicitation decoding.


# MEFD controls (label provenance: elicitation conditions)

n = 146; class counts: {3: 37, 6: 37, 1: 36, 2: 36}
- majority-class accuracy: 0.2534
- chance (balanced 4-way): 0.25
- shuffled-label control: accuracy 0.2667 ± 0.0516 (5 seeds)

Conclusion: MEFD accuracy at ~0.25 equals the majority/chance level; it reflects label provenance
(elicitation condition, neutral dropped) and domain mismatch, not occlusion robustness.

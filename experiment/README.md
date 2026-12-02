# Panda and Viser experiments

## 30-second demonstration

[Watch or download the Panda and Viser demo (MP4)](CalliRewrite_Panda_Viser_demo_30s.mp4)

The accelerated clip shows the Panda replaying the refined CalliRewrite trajectory for 昨 (dataset image 0, “yesterday”), then shows the Ink studio controls, deformable brush and finished ink previews. The clip is silent. The on-screen 1× and timing labels refer to the original recording.

To replay this glyph locally, follow the [昨 replay instructions](../panda_calligraphy/presentation/README_v2.md#start-the-interactive-viewer). For the viewer setup and controls, see the [Panda replay guide](../panda_calligraphy/README.md#verified-callirewrite-replay).

## CalliRewrite verification

![Inputs, CalliRewrite extraction and refinement, and Panda-achieved ink for dataset images 0 and 6](../panda_calligraphy/docs/callirewrite_verification_comparison.png)

In these two same-glyph tests, refinement increased foreground overlap with the input from 61.48% to 62.62% for image 0 and from 53.37% to 56.31% for image 6. The offline Panda replay reproduced each exported refined ink mask pixel for pixel. See the [verification record](../panda_calligraphy/docs/callirewrite_verification.json) and [test conditions](../panda_calligraphy/README.md#measured-results-and-limitations).

### Dataset image 0 (昨)

![Image 0 training and ablation results](../panda_calligraphy/docs/callirewrite_rl_glyph_0.png)

### Dataset image 6

![Image 6 training and ablation results](../panda_calligraphy/docs/callirewrite_rl_glyph_6.png)

[Open the completed image-6 replay in Viser (screenshot)](../panda_calligraphy/docs/callirewrite_refined_viser.jpg)

## RoboFab drawing tests

These archived tests drove the simulated Panda with KanjiVG stroke centerlines. The contact sheet shows ten executions across seven characters.

![Ten RoboFab simulated drawing runs for the seven KanjiVG characters](../panda_calligraphy/result.png)

The comparison shows each reference centerline beside the resulting simulated ink. The calibration uses three commanded pressure levels to show how the brush model changes stroke width and darkness.

- [Reference centerlines and simulated ink](robofab/reference_comparison.png)
- [Brush pressure calibration](robofab/pressure_calibration.png)

The RoboFab images come from [the archived experiment at commit `0d33d2b`](https://github.com/BelugaRex/CalliRewrite_Re/tree/0d33d2ba68261c7a8a8d24f7afa19bff8eab85cb/robofab_sim/evidence). The contact sheet was resized. The drawing tests use resampled and transformed [KanjiVG](https://kanjivg.tagaini.net/) stroke data by Ulrich Apel and KanjiVG contributors, release r20260714. The KanjiVG-derived portions are distributed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).

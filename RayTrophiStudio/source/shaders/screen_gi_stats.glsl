// Measurement counters (GiStatsBlock in ScreenGi.cpp). Only one pixel in 64
// contributes: per-pixel atomics would change the cost they report.
layout(set = 0, binding = 19, std430) buffer GiStats {
    uint visSumQ;          // sum(contact openness * 4096)
    uint visCount;         // pixels with a visibility verdict
    uint fullConf;         // light.w >= 1
    uint anyConf;          // light.w > 0
    uint sampled;          // denominator of the four above
    uint lumSumQ;          // sum(filtered luminance * 1024)
    uint visFilled;        // missing visibility filled in the filter
    uint temporalSampled;  // surface pixels seen by the temporal pass
    uint historyLenQ;      // sum(history length * 16)
    uint rejected;         // pixels that started again from one frame
    uint traceSampled;     // active checker samples on valid surfaces
    uint probeEnds;        // their rays answered by the probe field
    uint farRays;          // their rays continued past the near distance
    uint reserved0;
    uint reserved1;
    uint reserved2;
} giStats;

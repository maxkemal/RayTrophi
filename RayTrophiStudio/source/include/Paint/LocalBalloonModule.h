#pragma once

// Local-only Balloon / Boyama Odasi game module detection.
// The engine, Studio, Player, and GPU WetPaint subsystem build and link cleanly
// without it. When the local module files exist on disk, MSBuild, CMake, and C++
// automatically include and register it. Pass -DRT_HAS_BALLOON_GAME_MODULE=0 to
// force-disable locally (e.g., to test a public GitHub build).
#ifndef RT_HAS_BALLOON_GAME_MODULE
#if defined(__has_include)
#if __has_include("Paint/PaintGameModule.h") && \
    __has_include("Paint/BalloonPaintDemo.h") && \
    __has_include("Paint/HiddenGameObjects.h")
#define RT_HAS_BALLOON_GAME_MODULE 1
#else
#define RT_HAS_BALLOON_GAME_MODULE 0
#endif
#else
#define RT_HAS_BALLOON_GAME_MODULE 0
#endif
#endif

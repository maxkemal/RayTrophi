/*
* =========================================================================
* Project:       RayTrophi Studio
* Repository:    https://github.com/maxkemal/RayTrophi
* File:          sbt_record.h
* Author:        Kemal DemirtaÅŸ
* Date:          June 2024
* License:       [License Information - e.g. Proprietary / MIT / etc.]
* =========================================================================
*/
#pragma once
#include <optix.h>

// DÜZELTME: template <typename T> eklenmeli
// The record's alignment is the larger of header's alignment (32) and T's own.
// Writing a smaller alignment (16) here was ignored (C4359) because `header`
// itself is aligned to OPTIX_SBT_RECORD_HEADER_SIZE (32).
static_assert(OPTIX_SBT_RECORD_HEADER_SIZE % OPTIX_SBT_RECORD_ALIGNMENT == 0,
              "SBT header alignment must satisfy SBT record alignment");
template <typename T>
struct alignas(alignof(T) > OPTIX_SBT_RECORD_HEADER_SIZE
                   ? alignof(T)
                   : OPTIX_SBT_RECORD_HEADER_SIZE) SbtRecord {
    __align__(OPTIX_SBT_RECORD_HEADER_SIZE) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    T data;
};



    static const Json items = [] {
        Json all = Json::array();
        const auto append = [&all](const char* text) {
            const auto part = Json::parse(text);
            all.insert(all.end(), part.begin(), part.end());
        };
        append(R"vfx([
{"id":"aurora_portal","title":"Aurora Portal",
 "category":"Energy",
 "preset":{"description":"A slow blue-to-gold cycle with a bright closing pulse.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"portal","position":"$position","radius":0.88,"duration_s":8,"light_gain":0.45},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.1],[0.15,0.85],[0.35,1.08],[0.55,1],[0.75,0.94],[0.9,1.12],[1,0.1]]},
               "color":{"mode":"smooth","keys":[[0,[0.12,0.02,1]],[0.15,[0.1,0.22,1]],[0.35,[0.04,0.9,1]],[0.55,[0.42,0.09,1]],[0.75,[1,0.08,0.46]],[0.9,[1,0.55,0.15]],[1,[0.24,0.03,1]]]},
               "emission":{"mode":"smooth","keys":[[0,0],[0.15,2.4],[0.35,1.3],[0.55,2.1],[0.75,1.4],[0.9,3],[1,0]]},
               "bloom":{"mode":"smooth","keys":[[0,0],[0.15,0.6],[0.35,0.28],[0.55,0.48],[0.75,0.32],[0.9,0.74],[1,0]]}}}]}]},"subcategory":"Rifts"},
{"id":"solar_rift","title":"Solar Rift",
 "category":"Energy",
 "preset":{"description":"A gold ring flares twice and dissolves into drifting dust.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"portal","position":"$position","radius":1.05,"duration_s":3,"light_gain":0.45},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.15],[0.15,1.12],[0.35,0.88],[0.55,1],[0.75,0.94],[0.9,1.22],[1,0.06]]},
               "color":{"mode":"smooth","keys":[[0,[1,0.05,0]],[0.15,[1,0.27,0.02]],[0.35,[1,0.85,0.24]],[0.55,[1,0.24,0.04]],[0.75,[1,0.72,0.23]],[0.9,[1,0.13,0.01]],[1,[0.6,0.04,0.01]]]},
               "emission":{"mode":"smooth","keys":[[0,0],[0.15,3],[0.35,1.6],[0.55,0.75],[0.75,3],[0.9,1],[1,0]]},
               "bloom":{"mode":"smooth","keys":[[0,0],[0.15,0.75],[0.35,0.4],[0.55,0.15],[0.75,0.65],[0.9,0.25],[1,0]]}}},
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":0.72,"duration_s":1.2,"particles":20,"delay_s":2.45},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.35],[1,1.8]]}}}]}]},"subcategory":"Rifts"},
{"id":"frost_gate","title":"Frost Gate",
 "category":"Energy",
 "preset":{"description":"A cool, steady opening with a rising veil of steam.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"portal","position":"$position","radius":0.96,"duration_s":5,"light_gain":0.45},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.08],[0.15,0.95],[0.35,1],[0.55,1.04],[0.75,1],[0.9,0.8],[1,0.06]]},
               "color":{"mode":"smooth","keys":[[0,[0.02,0.16,1]],[0.15,[0.06,0.6,1]],[0.35,[0.32,0.96,1]],[0.55,[0.13,0.5,1]],[0.75,[0.32,1,1]],[0.9,[0.05,0.5,1]],[1,[0,0.1,0.8]]]},
               "emission":{"mode":"smooth","keys":[[0,0],[0.15,2],[0.35,1.4],[0.55,1.1],[0.75,1.4],[0.9,2],[1,0]]},
               "bloom":{"mode":"smooth","keys":[[0,0],[0.15,0.5],[0.35,0.3],[0.55,0.22],[0.75,0.35],[0.9,0.45],[1,0]]}}},
    {"action":{"type":"vfx.spawn","kind":"steam","position":"$position","radius":0.46,"duration_s":3.8,"offset":[0,-0.65,0],"wind":[0.2,0.4,0],"delay_s":0.35},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.2],[1,1.6]]}}}]}]},"subcategory":"Rifts"},
{"id":"ember_hearth","title":"Ember Hearth",
 "category":"Fire",
 "preset":{"description":"A low warm flame with embers and a delayed smoke plume.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"fire","position":"$position","radius":0.55,"duration_s":5,"embers":24,"flame_spread":0.65,"heat_distortion":0.18},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.2],[0.18,1],[0.6,0.89],[0.82,1.04],[1,0.15]]}}},
    {"action":{"type":"vfx.spawn","kind":"smoke","position":"$position","radius":0.48,"duration_s":5.2,"soot":0.42,"offset":[0,0.42,0],"wind":[0.16,0.42,0],"delay_s":0.45},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.25],[1,1.65]]}}}]}]},"subcategory":"Flames"},
{"id":"torch_flame","title":"Torch Flame",
 "category":"Fire",
 "preset":{"description":"A compact, narrow flame with a small heat shimmer.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"fire","position":"$position","radius":0.28,"duration_s":4,"embers":8,"flame_spread":0.12,"heat_distortion":0.28,"light_gain":0.75},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.4],[0.12,1],[0.35,0.88],[0.62,1.12],[0.88,0.94],[1,0.2]]}}}]}]},"subcategory":"Flames"},
{"id":"fire_bloom","title":"Fire Bloom",
 "category":"Fire",
 "preset":{"description":"A fast outward flare followed by a darker smoke cap.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"fire","position":"$position","radius":0.85,"duration_s":1.4,"embers":40,"flame_spread":0.94,"bloom":0.38},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.15],[0.24,1.2],[0.7,0.86],[1,0.1]]}}},
    {"action":{"type":"vfx.spawn","kind":"smoke","position":"$position","radius":0.8,"duration_s":2.3,"soot":0.7,"wind":[0,0.65,0],"delay_s":0.32},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.3],[1,1.4]]}}}]}]},"subcategory":"Ignition"},
{"id":"steam_vent","title":"Steam Vent",
 "category":"Atmosphere",
 "preset":{"description":"Two staggered pressure puffs rise and expand.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"steam","position":"$position","radius":0.48,"duration_s":1.6,"wind":[0,1,0]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.12],[0.45,0.86],[1,1.45]]}}},
    {"action":{"type":"vfx.spawn","kind":"steam","position":"$position","radius":0.32,"duration_s":1.55,"wind":[0.18,0.72,0],"delay_s":0.65},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.2],[1,1.6]]}}}]}]},"subcategory":"Steam"},
{"id":"drifting_smoke","title":"Drifting Smoke",
 "category":"Atmosphere",
 "preset":{"description":"A soft smoke bank carried sideways by the wind.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"smoke","position":"$position","radius":0.85,"duration_s":5,"wind":[0.6,0.12,0],"soot":0.32},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.35],[0.42,1],[1,1.55]]}}}]}]},"subcategory":"Smoke"}
])vfx");
        append(R"vfx([
{"id":"dust_wake","title":"Dust Wake",
 "category":"Atmosphere",
 "preset":{"description":"A dry gust with a delayed trail of grit.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":0.8,"duration_s":2.6,"particles":40,"wind":[0.7,0.1,0]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.22],[0.32,1],[1,1.45]]}}},
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":0.5,"duration_s":2,"offset":[0.5,0,0],"particles":18,"delay_s":0.3},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.3],[1,1.2]]}}}]}]},"subcategory":"Dust"},
{"id":"ground_impact","title":"Ground Impact",
 "category":"Impact",
 "preset":{"description":"A tight blast kicks up a widening dust cloud.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"explosion","position":"$position","radius":0.45,"duration_s":0.62,"particles":36,"embers":8},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.15],[0.25,1],[1,0.65]]}}},
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":0.78,"duration_s":1.8,"particles":40,"delay_s":0.09},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.25],[1,1.48]]}}}]}]},"subcategory":"Ground"},
{"id":"flash_burst","title":"Flash Burst",
 "category":"Impact",
 "preset":{"description":"A short flash with an expanding ember burst.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"flash","position":"$position","radius":0.3,"duration_s":0.12,"bloom":0.55},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.5],[0.3,1.4],[1,0.1]]}}},
    {"action":{"type":"vfx.spawn","kind":"explosion","position":"$position","radius":0.64,"duration_s":0.95,"particles":42,"embers":30,"delay_s":0.04},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.1],[0.32,1],[1,0.7]]}}}]}]},"subcategory":"Sparks"},
{"id":"heavy_blast","title":"Heavy Blast",
 "category":"Impact",
 "preset":{"description":"A hot blast, flying sparks and a lingering soot cloud.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"explosion","position":"$position","radius":1,"duration_s":1.45,"particles":64,"embers":48,"heat_distortion":0.4,"bloom":0.46},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.12],[0.24,1],[1,1.28]]}}},
    {"action":{"type":"vfx.spawn","kind":"fire","position":"$position","radius":0.62,"duration_s":1.8,"embers":18,"delay_s":0.18},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.28],[0.3,1],[1,0.18]]}}},
    {"action":{"type":"vfx.spawn","kind":"smoke","position":"$position","radius":0.92,"duration_s":3.6,"wind":[0.1,0.44,0],"soot":0.81,"delay_s":0.35},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.25],[1,1.62]]}}}]}]},"subcategory":"Ground"},
{"id":"moonlit_aperture","title":"Moonlit Aperture",
 "category":"Energy","subcategory":"Signature",
 "preset":{"description":"A silver-blue portal opens quietly, then folds into a violet pinprick.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"portal","position":"$position","radius":0.3,"duration_s":1.2,"light_gain":0.28},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.08],[0.2,1.02],[0.48,0.88],[0.76,1.12],[1,0.05]]},
               "color":{"mode":"smooth","keys":[[0,[0.03,0.08,0.35]],[0.22,[0.12,0.34,1]],[0.5,[0.25,0.85,1]],[0.78,[0.45,0.12,0.85]],[1,[0.02,0.01,0.12]]]},
               "emission":{"mode":"smooth","keys":[[0,0],[0.2,2.4],[0.48,1.3],[0.76,2.8],[1,0]]},
               "bloom":{"mode":"smooth","keys":[[0,0],[0.2,0.35],[0.48,0.18],[0.76,0.52],[1,0]]}}}]}]}},
{"id":"cinder_threshold","title":"Cinder Threshold",
 "category":"Energy","subcategory":"Signature",
 "preset":{"description":"An ember-red gate surges in three hot pulses before cooling to black.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"portal","position":"$position","radius":0.37,"duration_s":1.51,"light_gain":0.43},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.08],[0.2,1.02],[0.48,1],[0.76,1.12],[1,0.05]]},
               "color":{"mode":"smooth","keys":[[0,[0.3,0.01,0]],[0.2,[1,0.08,0.01]],[0.44,[1,0.62,0.04]],[0.72,[0.8,0.06,0.01]],[1,[0.12,0.01,0]]]},
               "emission":{"mode":"smooth","keys":[[0,0],[0.2,3.8],[0.48,1.5],[0.76,3.2],[1,0]]},
               "bloom":{"mode":"smooth","keys":[[0,0],[0.2,0.47],[0.48,0.18],[0.76,0.52],[1,0]]}}}]}]}},
{"id":"tidal_breach","title":"Tidal Breach",
 "category":"Energy","subcategory":"Rifts",
 "preset":{"description":"A turquoise ring swells like a wave and snaps shut with a deep blue flash.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"portal","position":"$position","radius":0.44,"duration_s":1.82,"light_gain":0.58},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.08],[0.2,1.02],[0.48,0.88],[0.76,1.12],[1,0.05]]},
               "color":{"mode":"smooth","keys":[[0,[0,0.12,0.3]],[0.2,[0,0.7,0.8]],[0.48,[0.15,1,0.7]],[0.76,[0.02,0.3,1]],[1,[0,0.02,0.16]]]},
               "emission":{"mode":"smooth","keys":[[0,0],[0.2,2.6],[0.48,1.8],[0.76,2.4],[1,0]]},
               "bloom":{"mode":"smooth","keys":[[0,0],[0.2,0.59],[0.48,0.18],[0.76,0.52],[1,0]]}}}]}]}},
{"id":"prism_crossing","title":"Prism Crossing",
 "category":"Energy","subcategory":"Rifts",
 "preset":{"description":"A prismatic portal cycles through clean spectral bands with a crisp white core.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"portal","position":"$position","radius":0.51,"duration_s":2.13,"light_gain":0.73},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.08],[0.2,1.02],[0.48,1],[0.76,1.12],[1,0.05]]},
               "color":{"mode":"smooth","keys":[[0,[0.8,0.05,1]],[0.24,[0.08,0.35,1]],[0.5,[0.02,1,0.55]],[0.76,[1,0.72,0.06]],[1,[0.25,0.02,0.45]]]},
               "emission":{"mode":"smooth","keys":[[0,0],[0.2,2.8],[0.48,2.1],[0.76,2.9],[1,0]]},
               "bloom":{"mode":"smooth","keys":[[0,0],[0.2,0.35],[0.48,0.18],[0.76,0.52],[1,0]]}}}]}]}}
])vfx");
        append(R"vfx([
{"id":"quiet_singularity","title":"Quiet Singularity",
 "category":"Energy","subcategory":"Anomalies",
 "preset":{"description":"A dim indigo aperture tightens slowly, leaving one restrained violet glint.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"portal","position":"$position","radius":0.58,"duration_s":2.44,"light_gain":0.28},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.08],[0.2,1.02],[0.48,0.88],[0.76,1.12],[1,0.05]]},
               "color":{"mode":"smooth","keys":[[0,[0.01,0.01,0.08]],[0.3,[0.05,0.08,0.4]],[0.58,[0.18,0.12,0.65]],[0.84,[0.42,0.2,0.8]],[1,[0,0,0.02]]]},
               "emission":{"mode":"smooth","keys":[[0,0],[0.2,1.4],[0.48,0.8],[0.76,1.2],[1,0]]},
               "bloom":{"mode":"smooth","keys":[[0,0],[0.2,0.47],[0.48,0.18],[0.76,0.52],[1,0]]}}}]}]}},
{"id":"halo_thread","title":"Halo Thread",
 "category":"Energy","subcategory":"Anomalies",
 "preset":{"description":"A narrow gold ring traces a bright thread and fades without a second burst.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"portal","position":"$position","radius":0.65,"duration_s":2.75,"light_gain":0.43},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.08],[0.2,1.02],[0.48,1],[0.76,1.12],[1,0.05]]},
               "color":{"mode":"smooth","keys":[[0,[0.2,0.06,0]],[0.25,[1,0.34,0.02]],[0.52,[1,0.9,0.24]],[0.78,[0.8,0.25,0.02]],[1,[0.12,0.02,0]]]},
               "emission":{"mode":"smooth","keys":[[0,0],[0.2,2.2],[0.48,1.4],[0.76,2],[1,0]]},
               "bloom":{"mode":"smooth","keys":[[0,0],[0.2,0.59],[0.48,0.18],[0.76,0.52],[1,0]]}}}]}]}},
{"id":"signal_brazier","title":"Signal Brazier",
 "category":"Fire","subcategory":"Flames",
 "preset":{"description":"A steady beacon flame leans into the wind while small embers climb.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"fire","position":"$position","radius":0.3,"duration_s":1.2,"embers":8,"flame_spread":0.2,"heat_distortion":0.12,"wind":[0.16,0.32,0]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.05],[0.18,0.18],[0.46,1.05],[0.72,0.9],[0.9,1.18],[1,0.2]]}}}]}]}},
{"id":"coal_spiral","title":"Coal Spiral",
 "category":"Fire","subcategory":"Flames",
 "preset":{"description":"A compact coal flame curls upward, brightening once before settling low.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"fire","position":"$position","radius":0.37,"duration_s":1.51,"embers":12,"flame_spread":0.36,"heat_distortion":0.22,"wind":[0.16,0.32,0]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.05],[0.18,0.3],[0.46,1.15],[0.72,0.78],[0.9,1.08],[1,0.18]]}}}]}]}},
{"id":"lantern_crown","title":"Lantern Crown",
 "category":"Fire","subcategory":"Flames",
 "preset":{"description":"A broad lantern flame crowns its base with a warm, controlled flare.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"fire","position":"$position","radius":0.44,"duration_s":1.82,"embers":16,"flame_spread":0.52,"heat_distortion":0.32},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.05],[0.18,0.22],[0.46,1.2],[0.72,0.96],[0.9,1.1],[1,0.24]]}}}]}]}},
{"id":"forge_breath","title":"Forge Breath",
 "category":"Fire","subcategory":"Flames",
 "preset":{"description":"A forge breathes a short orange jet, then leaves a thin heat shimmer.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"fire","position":"$position","radius":0.51,"duration_s":2.13,"embers":20,"flame_spread":0.68,"heat_distortion":0.12,"wind":[0.85,0.32,0]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.05],[0.18,0.16],[0.46,1.3],[0.72,0.82],[0.9,1.16],[1,0.12]]}}}]}]}},
{"id":"kindle_burst","title":"Kindle Burst",
 "category":"Fire","subcategory":"Ignition",
 "preset":{"description":"A quick ignition blooms outward and contracts around a bright ember core.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"fire","position":"$position","radius":0.58,"duration_s":2.44,"embers":24,"flame_spread":0.2,"heat_distortion":0.22},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.05],[0.18,0.12],[0.46,1.32],[0.72,0.72],[0.9,0.9],[1,0.1]]}}}]}]}},
{"id":"ashen_beacon","title":"Ashen Beacon",
 "category":"Fire","subcategory":"Ignition",
 "preset":{"description":"A tall ash-colored flame flickers twice before its last ember drops away.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"fire","position":"$position","radius":0.65,"duration_s":2.75,"embers":28,"flame_spread":0.36,"heat_distortion":0.32,"wind":[0.16,0.32,0]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.05],[0.18,0.2],[0.46,1.12],[0.72,0.88],[0.9,1.24],[1,0.14]]}}},
    {"action":{"type":"vfx.spawn","position":"$position","kind":"smoke","soot":0.68,"offset":[0,0.286,0],"duration_s":2.475,"delay_s":0.29,"radius":0.533,"wind":[0.15,0.5,0]},"end_scale":1.45}]}]}}
])vfx");
        append(R"vfx([
{"id":"steam_veil","title":"Steam Veil",
 "category":"Atmosphere","subcategory":"Steam",
 "preset":{"description":"A cool steam veil rises in narrow ribbons and disperses across the air.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"steam","position":"$position","radius":0.3,"duration_s":1.2,"wind":[0,0.32,0]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.05],[0.35,0.15],[0.72,0.9],[1,1.35]]}}}]}]}},
{"id":"valley_mist","title":"Valley Mist",
 "category":"Atmosphere","subcategory":"Smoke",
 "preset":{"description":"A low smoke bank rolls outward slowly, keeping a soft, grounded edge.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"smoke","position":"$position","radius":0.37,"duration_s":1.51,"soot":0.37,"wind":[0.24,0.32,0]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.05],[0.35,0.22],[0.72,0.82],[1,1.45]]}}},
    {"action":{"type":"vfx.spawn","kind":"smoke","position":"$position","radius":0.44,"duration_s":1.82,"soot":0.49,"wind":[0.36,0.42,0],"delay_s":0.4},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.18],[1,1.3]]}}}]}]}},
{"id":"crosswind_plume","title":"Crosswind Plume",
 "category":"Atmosphere","subcategory":"Smoke",
 "preset":{"description":"A smoke plume bends sideways in two stages as the gust gathers strength.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"smoke","position":"$position","radius":0.44,"duration_s":1.82,"soot":0.49,"wind":[0.36,0.42,0]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.05],[0.35,0.18],[0.72,1.05],[1,1.6]]}}}]}]}},
{"id":"chimney_drift","title":"Chimney Drift",
 "category":"Atmosphere","subcategory":"Smoke",
 "preset":{"description":"A narrow chimney cloud rises straight, then drifts into a loose cap.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"smoke","position":"$position","radius":0.51,"duration_s":2.13,"soot":0.61,"wind":[0.48,0.22,0]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.05],[0.35,0.2],[0.72,0.95],[1,1.55]]}}}]}]}},
{"id":"cold_front","title":"Cold Front",
 "category":"Atmosphere","subcategory":"Steam",
 "preset":{"description":"A pair of pale steam puffs overlap, leaving a brief cold-looking wake.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"steam","position":"$position","radius":0.58,"duration_s":2.44,"wind":[0.12,0.32,0]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.05],[0.35,0.1],[0.72,1.08],[1,1.7]]}}},
    {"action":{"type":"vfx.spawn","kind":"steam","position":"$position","radius":0.65,"duration_s":2.75,"wind":[0.24,0.42,0],"delay_s":0.6},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.18],[1,1.3]]}}}]}]}},
{"id":"ochre_lift","title":"Ochre Lift",
 "category":"Atmosphere","subcategory":"Dust",
 "preset":{"description":"A light dust lift hangs near the ground before a dry breeze carries it away.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":0.65,"duration_s":2.75,"particles":58,"wind":[0.3,0,0.16]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.05],[0.35,0.16],[0.72,1.02],[1,1.5]]}}}]}]}},
{"id":"fine_dust_sweep","title":"Fine Dust Sweep",
 "category":"Atmosphere","subcategory":"Dust",
 "preset":{"description":"A pale dust sweep skims the surface in a low, wind-driven sheet.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":0.72,"duration_s":3.06,"particles":18,"wind":[0.42,0,0]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.05],[0.35,0.12],[0.72,0.9],[1,1.35]]}}}]}]}},
{"id":"twin_dust_ribbons","title":"Twin Dust Ribbons",
 "category":"Atmosphere","subcategory":"Dust",
 "preset":{"description":"Two tight dust ribbons cross paths and break into a short granular trail.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":0.79,"duration_s":3.37,"particles":26,"wind":[0.54,0,0.08]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.05],[0.35,0.18],[0.72,1.12],[1,1.45]]}}},
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":0.86,"duration_s":3.68,"particles":34,"wind":[0.18,0,0.16],"delay_s":0.81},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.18],[1,1.3]]}}}]}]}}
])vfx");
        append(R"vfx([
{"id":"thunder_haze","title":"Thunder Haze",
 "category":"Atmosphere","subcategory":"Smoke",
 "preset":{"description":"A dark smoke haze rolls in after a compact pressure flash.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"smoke","position":"$position","radius":0.86,"duration_s":3.68,"soot":0.61,"wind":[0.12,0.42,0]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.05],[0.35,0.14],[0.72,1.08],[1,1.3]]}}}]}]}},
{"id":"meltwater_puff","title":"Meltwater Puff",
 "category":"Atmosphere","subcategory":"Steam",
 "preset":{"description":"A low steam puff releases in two gentle breaths close to the floor.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"steam","position":"$position","radius":0.93,"duration_s":3.99,"wind":[0,0.42,0]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.05],[0.35,0.12],[0.72,0.86],[1,1.4]]}}}]}]}},
{"id":"dry_gust","title":"Dry Gust",
 "category":"Atmosphere","subcategory":"Dust",
 "preset":{"description":"A sharp dust snap rises from a dry strike and settles in a narrow cone.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":1,"duration_s":4.3,"particles":50,"wind":[0.42,0,0.08]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.05],[0.35,0.08],[0.72,1.28],[1,0.72]]}}},
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":1.07,"duration_s":4.61,"particles":58,"wind":[0.54,0,0.16],"delay_s":1.01},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.18],[1,1.3]]}}}]}]}},
{"id":"frost_breath","title":"Frost Breath",
 "category":"Atmosphere","subcategory":"Steam",
 "preset":{"description":"A short steam breath expands softly and vanishes before it becomes a cloud.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"steam","position":"$position","radius":1.07,"duration_s":4.61,"wind":[0.24,0.62,0]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.05],[0.35,0.2],[0.72,0.7],[1,1.15]]}}}]}]}},
{"id":"dust_halo","title":"Dust Halo",
 "category":"Atmosphere","subcategory":"Dust",
 "preset":{"description":"A muted dust halo lifts from a damp patch and drifts just above the ground.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":1.14,"duration_s":4.92,"particles":18,"wind":[0.18,0,0]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.05],[0.35,0.14],[0.72,0.94],[1,1.3]]}}}]}]}},
{"id":"powder_drift","title":"Powder Drift",
 "category":"Atmosphere","subcategory":"Dust",
 "preset":{"description":"A fine dust drift floats upward in a slow column, then thins at the edges.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":1.21,"duration_s":5.23,"particles":26,"wind":[0.3,0,0.08]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.05],[0.35,0.18],[0.72,1],[1,1.65]]}}},
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":1.28,"duration_s":5.54,"particles":34,"wind":[0.42,0,0.16],"delay_s":1.22},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.18],[1,1.3]]}}}]}]}},
{"id":"steam_curl","title":"Steam Curl",
 "category":"Atmosphere","subcategory":"Steam",
 "preset":{"description":"A small steam curl pulses twice, suggesting a warm reed bed after rain.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"steam","position":"$position","radius":1.28,"duration_s":5.54,"wind":[0.24,0.52,0]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.05],[0.35,0.1],[0.72,0.9],[1,1.35]]}}}]}]}},
{"id":"pine_resin","title":"Pine Resin",
 "category":"Atmosphere","subcategory":"Smoke",
 "preset":{"description":"A resinous smoke wisp rises slowly with a warm, dense center.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"smoke","position":"$position","radius":1.35,"duration_s":5.85,"soot":0.25,"wind":[0.48,0.22,0]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.05],[0.35,0.24],[0.72,1.02],[1,1.5]]}}}]}]}}
])vfx");
        append(R"vfx([
{"id":"river_breath","title":"River Breath",
 "category":"Atmosphere","subcategory":"Steam",
 "preset":{"description":"A cool river breath unfurls low and wide before the current clears it.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"steam","position":"$position","radius":1.42,"duration_s":6.16,"wind":[0.12,0.32,0]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.05],[0.35,0.12],[0.72,1.1],[1,1.55]]}}},
    {"action":{"type":"vfx.spawn","kind":"steam","position":"$position","radius":1.49,"duration_s":6.47,"wind":[0.24,0.42,0],"delay_s":1.42},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.18],[1,1.3]]}}}]}]}},
{"id":"canyon_bloom","title":"Canyon Bloom",
 "category":"Atmosphere","subcategory":"Dust",
 "preset":{"description":"A canyon dust bloom expands against an invisible wall, then falls away.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":1.49,"duration_s":6.47,"particles":58,"wind":[0.3,0,0.16]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.05],[0.35,0.1],[0.72,1.2],[1,1.4]]}}}]}]}},
{"id":"stone_kick","title":"Stone Kick",
 "category":"Impact","subcategory":"Ground",
 "preset":{"description":"A blunt ground hit throws a tight dust ring and a few glowing fragments.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"explosion","position":"$position","radius":0.3,"duration_s":1.2,"particles":22,"embers":8,"bloom":0.18},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.1],[0.26,1.18],[0.68,0.9],[1,0.25]]}}},
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":0.44,"duration_s":1.82,"particles":34,"wind":[0.42,0,0.16]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.2],[1,1.5]]}}}]}]}},
{"id":"rubble_bloom","title":"Rubble Bloom",
 "category":"Impact","subcategory":"Ground",
 "preset":{"description":"A rubble burst expands quickly, followed by a widening grit cloud.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"explosion","position":"$position","radius":0.37,"duration_s":1.51,"particles":29,"embers":11,"bloom":0.28},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.1],[0.26,1.18],[0.68,0.9],[1,0.25]]}}}]}]}},
{"id":"metal_shock","title":"Metal Shock",
 "category":"Impact","subcategory":"Sparks",
 "preset":{"description":"A hard metallic flash breaks into a compact ember spray.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"flash","position":"$position","radius":0.44,"duration_s":1.82,"bloom":0.54},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.1],[0.26,1.18],[0.68,0.9],[1,0.25]]}}},
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":0.58,"duration_s":2.44,"particles":50,"wind":[0.18,0,0.08]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.2],[1,1.5]]}}}]}]}},
{"id":"dust_crown","title":"Dust Crown",
 "category":"Impact","subcategory":"Ground",
 "preset":{"description":"A low circular impact lifts a broad dust crown that settles unevenly.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":0.51,"duration_s":2.13,"particles":42,"wind":[0.54,0,0]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.1],[0.26,1.18],[0.68,0.9],[1,0.25]]}}}]}]}},
{"id":"falling_beam","title":"Falling Beam",
 "category":"Impact","subcategory":"Sparks",
 "preset":{"description":"A bright impact flare lands first, then a short ember shower follows.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"flash","position":"$position","radius":0.58,"duration_s":2.44,"bloom":0.3},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.1],[0.26,1.18],[0.68,0.9],[1,0.25]]}}},
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":0.72,"duration_s":3.06,"particles":18,"wind":[0.42,0,0]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.2],[1,1.5]]}}}]}]}},
{"id":"roadside_thump","title":"Roadside Thump",
 "category":"Impact","subcategory":"Ground",
 "preset":{"description":"A roadside thump kicks dust forward and leaves a small trailing puff.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"explosion","position":"$position","radius":0.65,"duration_s":2.75,"particles":57,"embers":23,"bloom":0.28},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.1],[0.26,1.18],[0.68,0.9],[1,0.25]]}}}]}]}}
])vfx");
        append(R"vfx([
{"id":"candle_wick","title":"Candle Wick",
 "category":"Fire","subcategory":"Flames",
 "preset":{"description":"A narrow wick opens into a small crown with ten drifting embers.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"fire","position":"$position","radius":0.38,"duration_s":1.1,"embers":10,"flame_spread":0.22,"heat_distortion":0.1},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.12],[0.24,0.92],[0.56,1.16],[0.84,0.8],[1,0.2]]}}}]}]}},
{"id":"kiln_pulse","title":"Kiln Pulse",
 "category":"Fire","subcategory":"Heat",
 "preset":{"description":"A kiln pulse pushes a broad orange tongue forward and retracts cleanly.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"fire","position":"$position","radius":0.44,"duration_s":1.28,"embers":13,"flame_spread":0.36,"heat_distortion":0.21,"wind":[0.16,0.32,0]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.12],[0.24,0.92],[0.56,1.16],[0.84,0.8],[1,0.2]]}}},
    {"action":{"type":"vfx.spawn","position":"$position","kind":"smoke","soot":0.68,"offset":[0,0.194,0],"duration_s":1.152,"delay_s":0.29,"radius":0.361,"wind":[0.15,0.5,0]},"end_scale":1.45}]}]}},
{"id":"ember_ladder","title":"Ember Ladder",
 "category":"Fire","subcategory":"Embers",
 "preset":{"description":"A climbing flame sends evenly spaced embers into the dark.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"fire","position":"$position","radius":0.5,"duration_s":1.46,"embers":16,"flame_spread":0.5,"heat_distortion":0.32},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.12],[0.24,0.92],[0.56,1.16],[0.84,0.8],[1,0.2]]}}}]}]}},
{"id":"redoubt_flare","title":"Redoubt Flare",
 "category":"Fire","subcategory":"Ignition",
 "preset":{"description":"A guarded flare rises behind a low flame and fades in place.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"fire","position":"$position","radius":0.56,"duration_s":1.64,"embers":19,"flame_spread":0.64,"heat_distortion":0.1},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.12],[0.24,0.92],[0.56,1.16],[0.84,0.8],[1,0.2]]}}}]}]}},
{"id":"sunset_curl","title":"Sunset Curl",
 "category":"Fire","subcategory":"Flames",
 "preset":{"description":"A copper flame curls sideways, brightens, and settles to a coal glow.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"fire","position":"$position","radius":0.62,"duration_s":1.82,"embers":22,"flame_spread":0.22,"heat_distortion":0.21},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.12],[0.24,0.92],[0.56,1.16],[0.84,0.8],[1,0.2]]}}}]}]}},
{"id":"charcoal_breath","title":"Charcoal Breath",
 "category":"Fire","subcategory":"Heat",
 "preset":{"description":"A charcoal breath flickers low with a single measured heat shimmer.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"fire","position":"$position","radius":0.68,"duration_s":2,"embers":25,"flame_spread":0.36,"heat_distortion":0.32,"wind":[0.16,0.32,0]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.12],[0.24,0.92],[0.56,1.16],[0.84,0.8],[1,0.2]]}}},
    {"action":{"type":"vfx.spawn","position":"$position","kind":"smoke","soot":0.68,"offset":[0,0.299,0],"duration_s":1.8,"delay_s":0.29,"radius":0.558,"wind":[0.15,0.5,0]},"end_scale":1.45}]}]}},
{"id":"bridge_strike","title":"Bridge Strike",
 "category":"Impact","subcategory":"Structures",
 "preset":{"description":"A heavy strike flashes at the ground and shakes loose a dust skirt.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"explosion","position":"$position","radius":0.74,"duration_s":2.18,"particles":56,"embers":20,"bloom":0.2},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.12],[0.24,0.92],[0.56,1.16],[0.84,0.8],[1,0.2]]}}},
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":0.5,"duration_s":1.4,"delay_s":0.1,"particles":24},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.18],[1,1.45]]}}}]}]}},
{"id":"glass_snap","title":"Glass Snap",
 "category":"Impact","subcategory":"Sparks",
 "preset":{"description":"A needle-bright snap scatters a short fan of luminous fragments.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"flash","position":"$position","radius":0.8,"duration_s":2.36,"bloom":0.58},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.12],[0.24,0.92],[0.56,1.16],[0.84,0.8],[1,0.2]]}}},
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":0.5,"duration_s":1.4,"delay_s":0.1,"particles":24},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.18],[1,1.45]]}}}]}]}}
])vfx");
        append(R"vfx([
{"id":"wheel_hit","title":"Wheel Hit",
 "category":"Impact","subcategory":"Road",
 "preset":{"description":"A wheel impact throws grit outward and leaves a fading roadside puff.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"explosion","position":"$position","radius":0.86,"duration_s":2.54,"particles":66,"embers":24,"bloom":0.4},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.12],[0.24,0.92],[0.56,1.16],[0.84,0.8],[1,0.2]]}}},
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":0.5,"duration_s":1.4,"delay_s":0.1,"particles":24},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.18],[1,1.45]]}}}]}]}},
{"id":"vault_drop","title":"Vault Drop",
 "category":"Impact","subcategory":"Structures",
 "preset":{"description":"A descending impact blooms wide, then collapses into a dense dust cloud.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"explosion","position":"$position","radius":0.92,"duration_s":2.72,"particles":71,"embers":26,"bloom":0.2},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.12],[0.24,0.92],[0.56,1.16],[0.84,0.8],[1,0.2]]}}},
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":0.5,"duration_s":1.4,"delay_s":0.1,"particles":24},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.18],[1,1.45]]}}}]}]}},
{"id":"pipe_burst","title":"Pipe Burst",
 "category":"Impact","subcategory":"Pressure",
 "preset":{"description":"A brief flash gives way to a sideways jet of steam.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"flash","position":"$position","radius":0.98,"duration_s":2.9,"bloom":0.48},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.12],[0.24,0.92],[0.56,1.16],[0.84,0.8],[1,0.2]]}}},
    {"action":{"type":"vfx.spawn","kind":"steam","position":"$position","radius":0.5,"duration_s":1.4,"delay_s":0.1,"wind":[0.9,0.18,0]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.18],[1,1.45]]}}}]}]}},
{"id":"gravel_pop","title":"Gravel Pop",
 "category":"Impact","subcategory":"Road",
 "preset":{"description":"A small gravel pop lifts a tight ring and quickly loses momentum.",
 "actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":1.04,"duration_s":3.08,"particles":66,"wind":[0.25,0,0]},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.12],[0.24,0.92],[0.56,1.16],[0.84,0.8],[1,0.2]]}}},
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":0.5,"duration_s":1.4,"delay_s":0.1,"particles":24},
     "curves":{"scale":{"mode":"smooth","keys":[[0,0.18],[1,1.45]]}}}]}]}}
])vfx");
        append(R"vfx([
{"id":"candle_wick_v2","title":"Candle Wick - Still Flame","category":"Fire","subcategory":"Flame","preset":{"description":"A quiet, narrow wick with a long, uneven flicker.","actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"fire","position":"$position","radius":0.23,"duration_s":3.6,"particles":0,"embers":0,"flame_spread":0.04,"seed":17,"light_gain":0.24,"bloom":0.08},"curves":{"scale":{"mode":"smooth","keys":[[0,0.52],[0.09,0.98],[0.26,0.91],[0.36,1.04],[0.59,0.95],[0.63,1.01],[0.84,0.94],[1,0.45]]}}}]}]}},
{"id":"kiln_pulse_v2","title":"Kiln Pulse - Double Draft","category":"Fire","subcategory":"Flame","preset":{"description":"Two hot breaths rise through a sooty plume.","actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"fire","position":"$position","radius":0.82,"duration_s":0.79,"flame_spread":0.96,"particles":35,"embers":12,"seed":31,"bloom":0.46},"curves":{"scale":{"mode":"smooth","keys":[[0,0.26],[0.24,1.15],[0.61,0.95],[1,0.14]]}}},
    {"action":{"type":"vfx.spawn","kind":"smoke","position":"$position","radius":0.78,"duration_s":2.05,"soot":0.96,"wind":[0.37,0.74,0],"offset":[0,0.23,0],"delay_s":0.23,"seed":15},"curves":{"scale":{"mode":"smooth","keys":[[0,0.22],[0.34,0.91],[1,1.31]]}}},
    {"action":{"type":"vfx.spawn","kind":"fire","position":"$position","radius":0.63,"duration_s":0.87,"delay_s":0.66,"offset":[0.08,0.24,0],"flame_spread":0.74,"embers":28,"particles":48,"seed":41,"bloom":0.58},"curves":{"scale":{"mode":"smooth","keys":[[0,0.22],[0.37,1.18],[1,0.32]]}}}]}]}},
{"id":"wheel_hit_v2","title":"Wheel Hit - Gravel Wake","category":"Impact","subcategory":"Ground","preset":{"description":"A low gravel trail kicks back in two stages.","actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":0.36,"duration_s":0.83,"wind":[-1.7,0,0],"particles":75,"seed":14},"curves":{"scale":{"mode":"smooth","keys":[[0,0.32],[0.24,0.93],[1,1.15]]}}},
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":0.31,"duration_s":0.94,"delay_s":0.14,"offset":[-0.55,0.02,0],"wind":[-2,0.12,0],"particles":46,"seed":71},"curves":{"scale":{"mode":"linear","keys":[[0,0.21],[0.44,1.05],[1,1.28]]}}}]}]}},
{"id":"vault_drop_v2","title":"Vault Drop - Ground Slam","category":"Impact","subcategory":"Ground","preset":{"description":"A hard central hit drives two slower dust banks apart.","actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"explosion","position":"$position","radius":0.49,"duration_s":0.38,"particles":28,"light_gain":0.55,"seed":37},"curves":{"scale":{"mode":"smooth","keys":[[0,0.74],[0.22,1.3],[1,0.22]]}}},
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":0.74,"duration_s":1.85,"delay_s":0.08,"offset":[-0.57,0.02,0],"wind":[-0.91,0,0],"particles":60,"seed":50},"curves":{"scale":{"mode":"smooth","keys":[[0,0.28],[0.25,1.02],[0.73,1.21],[1,1.11]]}}},
    {"action":{"type":"vfx.spawn","kind":"dust","position":"$position","radius":0.74,"duration_s":1.85,"delay_s":0.08,"offset":[0.57,0.02,0],"wind":[0.91,0,0],"particles":60,"seed":52},"curves":{"scale":{"mode":"smooth","keys":[[0,0.28],[0.25,1.02],[0.73,1.21],[1,1.11]]}}}]}]}},
{"id":"pipe_burst_v2","title":"Pipe Burst - Pressure Jet","category":"Impact","subcategory":"Steam","preset":{"description":"A short ignition feeds a horizontal jet of steam.","actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"flash","position":"$position","radius":0.43,"duration_s":0.19,"wind":[1,0.05,0],"bloom":0.45},"curves":{"scale":{"mode":"smooth","keys":[[0,0.6],[0.21,1.2],[1,0.31]]}}},
    {"action":{"type":"vfx.spawn","kind":"steam","position":"$position","radius":0.26,"duration_s":1.04,"delay_s":0.02,"offset":[0,0,0],"wind":[1.7,0.1,0],"seed":33},"curves":{"scale":{"mode":"smooth","keys":[[0,0.18],[0.21,0.87],[1,1.17]]}}},
    {"action":{"type":"vfx.spawn","kind":"steam","position":"$position","radius":0.4,"duration_s":1.28,"delay_s":0.08,"offset":[0.19,0.08,0],"wind":[1.15,0.12,0],"seed":34},"curves":{"scale":{"mode":"smooth","keys":[[0,0.18],[0.21,0.87],[1,1.17]]}}},
    {"action":{"type":"vfx.spawn","kind":"steam","position":"$position","radius":0.55,"duration_s":1.45,"delay_s":0.16,"offset":[0.38,0.2,0],"wind":[0.88,0.22,0],"seed":35},"curves":{"scale":{"mode":"smooth","keys":[[0,0.18],[0.21,0.87],[1,1.17]]}}}]}]}},
{"id":"glass_snap_v2","title":"Glass Snap - Split Glint","category":"Impact","subcategory":"Flash","preset":{"description":"Crossed slivers of light followed by a smaller glint.","actions":[{"type":"vfx.spawn","kind":"layers","layers":[
    {"action":{"type":"vfx.spawn","kind":"flash","position":"$position","radius":0.75,"duration_s":0.14,"delay_s":0,"wind":[-0.92,0.42,0],"offset":[0,0,0],"bloom":0.71},"curves":{"scale":{"mode":"linear","keys":[[0,0.72],[0.17,1.15],[1,0.3]]}}},
    {"action":{"type":"vfx.spawn","kind":"flash","position":"$position","radius":0.64,"duration_s":0.13,"delay_s":0.013,"wind":[1,0.95,0],"offset":[0,0,0],"bloom":0.71},"curves":{"scale":{"mode":"linear","keys":[[0,0.72],[0.17,1.15],[1,0.3]]}}},
    {"action":{"type":"vfx.spawn","kind":"flash","position":"$position","radius":0.35,"duration_s":0.12,"delay_s":0.066,"wind":[0.12,1,0],"offset":[0.23,0.19,0],"bloom":0.71},"curves":{"scale":{"mode":"linear","keys":[[0,0.72],[0.17,1.15],[1,0.3]]}}}]}]}}
])vfx");
        return all;
    }();

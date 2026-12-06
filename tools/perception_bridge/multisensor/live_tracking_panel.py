"""Interactive room-space projection of the fused skeletal stream."""

LIVE_TRACKING_HTML = """
    <section class="tab-panel" id="tab-live">
      <div class="live-tracking-layout">
        <section class="card live-room-card">
          <div class="card-head">
            <h2 data-i18n="live_room_title">Birleşik 3B İskelet</h2>
            <span id="live-pose-status" class="pill off" role="status"></span>
          </div>
          <div class="row">
            <button type="button" class="btn btn-ghost" id="live-view-orbit" data-i18n="live_orbit">Açılı</button>
            <button type="button" class="btn btn-ghost" id="live-view-top" data-i18n="live_top">Üstten</button>
            <button type="button" class="btn btn-ghost" id="live-view-front" data-i18n="live_front">Önden</button>
            <button type="button" class="btn btn-ghost" id="live-zoom-out" data-i18n="live_zoom_out">Uzaklaştır</button>
            <button type="button" class="btn btn-ghost" id="live-zoom-in" data-i18n="live_zoom_in">Yakınlaştır</button>
          </div>
          <canvas id="live-room-canvas" width="960" height="560" tabindex="0"
                  aria-describedby="live-room-controls" data-label="live_room_title"></canvas>
          <p id="live-room-controls" class="card-sub" data-i18n="live_controls"></p>
          <div class="live-confidence-key" aria-label="confidence">
            <span class="live-high" data-i18n="live_high"></span>
            <span class="live-medium" data-i18n="live_medium"></span>
            <span class="live-low" data-i18n="live_low"></span>
          </div>
          <div class="row">
            <label class="field live-track-field" for="live-track">
              <span data-i18n="live_track">Takip edilen kişi</span>
              <select id="live-track"></select>
            </label>
            <button type="button" class="btn btn-mint" id="live-reference" data-i18n="live_mark">Referans Al</button>
            <button type="button" class="btn btn-ghost" id="live-reference-clear"
                    data-i18n="live_clear">Referansı Temizle</button>
          </div>
          <dl class="live-measurements">
            <div><dt data-i18n="live_position">Kalça X / Y / Z</dt><dd id="live-position">—</dd></div>
            <div><dt data-i18n="live_delta">Referansa göre ΔX / ΔZ</dt><dd id="live-offset">—</dd></div>
            <div><dt data-i18n="live_distance">Yatay fark / En yüksek</dt><dd id="live-distance">—</dd></div>
          </dl>
          <details>
            <summary data-i18n="live_joints">Eklem güveni</summary>
            <div id="live-joint-values" class="live-joint-values"></div>
          </details>
        </section>
        <!-- LIVE_CAMERA_VIEWS_HTML -->
      </div>
    </section>
"""

LIVE_TRACKING_CSS = """
    .live-tracking-layout {
      display: grid; gap: 16px; align-items: start;
      grid-template-columns: minmax(0, 1.45fr) minmax(0, 1fr);
    }
    .live-room-card { min-width: 0; }
    #live-room-canvas {
      display: block; width: 100%; height: clamp(280px, 40vw, 480px);
      background: #0b1321; border-radius: 10px; border: 1px solid var(--border);
      cursor: grab; touch-action: none;
    }
    #live-room-canvas:active { cursor: grabbing; }
    #live-room-canvas:focus-visible { outline: 2px solid #a7f3d0; outline-offset: 2px; }
    .live-track-field { flex: 1 1 150px; min-width: 0; margin-bottom: 0; }
    .live-confidence-key { display: flex; flex-wrap: wrap; gap: 8px 14px; font-size: 12px; }
    .live-confidence-key span::before {
      content: ""; display: inline-block; width: 7px; height: 7px; margin-inline-end: 5px;
      border-radius: 50%; background: currentColor;
    }
    .live-high { color: #6ee7b7; } .live-medium { color: #fbbf24; } .live-low { color: #fb7185; }
    .live-measurements { display: grid; gap: 8px; margin: 0; grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .live-measurements div { padding: 8px; border: 1px solid var(--border); border-radius: 8px; }
    .live-measurements dt { color: var(--muted); font-size: 12px; }
    .live-measurements dd { margin: 4px 0 0; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
    .live-joint-values { display: grid; gap: 4px 12px; grid-template-columns: repeat(auto-fit, minmax(min(100%, 132px), 1fr)); }
    .live-joint-values div { display: flex; justify-content: space-between; gap: 6px; font-size: 12px; }
    @media (max-width: 920px) { .live-tracking-layout { grid-template-columns: 1fr; } }
    @media (max-width: 460px) { .live-measurements { grid-template-columns: 1fr; } }
"""

LIVE_TRACKING_SCRIPT = r"""
    const LIVE_STALE_SECONDS = 1.5;
    const LIVE_BONES = [
      ["head", "neck"], ["neck", "pelvis"],
      ...["l", "r"].flatMap((side) => [
        ["neck", side + "_shoulder"], [side + "_shoulder", side + "_elbow"],
        [side + "_elbow", side + "_wrist"], ["pelvis", side + "_hip"],
        [side + "_hip", side + "_knee"], [side + "_knee", side + "_ankle"],
      ]),
    ];
    const LIVE_JOINTS = Array.from(new Set(LIVE_BONES.flat()));
    const LIVE_ROOM_DEFAULT = {min_x: -3, max_x: 3, min_z: 0, max_z: 6};

    function liveJointColor(confidence) {
      return confidence >= 0.75 ? "#6ee7b7" : confidence >= 0.4 ? "#fbbf24" : "#fb7185";
    }

    Object.assign(I18N.tr, {
      tab_live: "Canlı Takip", live_room_title: "Birleşik 3B İskelet",
      live_orbit: "Açılı", live_top: "Üstten", live_front: "Önden",
      live_zoom_out: "Uzaklaştır", live_zoom_in: "Yakınlaştır",
      live_controls: "Döndürmek için sürükle veya ok tuşlarını kullan. + ve − yakınlığı değiştirir.",
      live_high: "Yüksek ≥ %75", live_medium: "Orta %40–74", live_low: "Düşük < %40",
      live_track: "Takip edilen kişi", live_mark: "Referans Al", live_clear: "Referansı Temizle",
      live_position: "Kalça X / Y / Z", live_delta: "Referansa göre ΔX / ΔZ",
      live_distance: "Yatay fark / En yüksek", live_joints: "Eklem güveni",
      live_waiting: "Akış bekleniyor", live_stale: "Yeni iskelet verisi yok",
      live_failed: "Takip verisine erişilemiyor", live_people: "kişi",
      live_person: "Kişi", live_lost: "iz kayıp", live_synthetic: "Sentetik",
      live_head: "Baş", live_neck: "Boyun", live_pelvis: "Kalça",
      live_shoulder: "Omuz", live_elbow: "Dirsek", live_wrist: "El bileği",
      live_hip: "Kalça eklemi", live_knee: "Diz", live_ankle: "Ayak bileği",
      live_left: "Sol", live_right: "Sağ",
    });
    Object.assign(I18N.en, {
      tab_live: "Live Tracking", live_room_title: "Fused 3D Skeleton",
      live_orbit: "Orbit", live_top: "Top", live_front: "Front",
      live_zoom_out: "Zoom Out", live_zoom_in: "Zoom In",
      live_controls: "Drag or use the arrow keys to orbit. Press + or − to zoom.",
      live_high: "High ≥ 75%", live_medium: "Medium 40–74%", live_low: "Low < 40%",
      live_track: "Tracked person", live_mark: "Set Reference", live_clear: "Clear Reference",
      live_position: "Pelvis X / Y / Z", live_delta: "ΔX / ΔZ from reference",
      live_distance: "Horizontal offset / Peak", live_joints: "Joint confidence",
      live_waiting: "Waiting for stream", live_stale: "No fresh skeleton data",
      live_failed: "Could not reach the tracking stream", live_people: "people",
      live_person: "Person", live_lost: "track lost", live_synthetic: "Synthetic",
      live_head: "Head", live_neck: "Neck", live_pelvis: "Pelvis",
      live_shoulder: "Shoulder", live_elbow: "Elbow", live_wrist: "Wrist",
      live_hip: "Hip joint", live_knee: "Knee", live_ankle: "Ankle",
      live_left: "Left", live_right: "Right",
    });

    const liveRoom = {
      sample: null, receivedAt: 0, session: null, revision: null, cameraKey: "",
      request: null, failed: false, selected: "", trail: [], reference: null,
      peak: 0, lastPoseTime: null, yaw: -0.45, pitch: 0.45, zoom: 1, drag: null,
    };

    function liveVisibleJoint(joint) {
      return Array.isArray(joint) && joint.length === 4 &&
        joint.every(Number.isFinite) && joint[3] > 0;
    }

    function livePoseFresh() {
      const age = liveRoom.sample?.age_seconds;
      return !liveRoom.failed && liveRoom.sample?.pose && Number.isFinite(age) &&
        age + (performance.now() - liveRoom.receivedAt) / 1000 <= LIVE_STALE_SECONDS;
    }

    function livePeople() {
      return livePoseFresh() ? liveRoom.sample.pose.persons : [];
    }

    function liveSelected(people) {
      return people.find((person) => String(person.id) === liveRoom.selected);
    }

    function livePelvis(person) {
      const joint = person?.joints?.pelvis;
      return liveVisibleJoint(joint) ? joint.slice(0, 3) : null;
    }

    function liveClearReference() {
      liveRoom.reference = null;
      liveRoom.peak = 0;
    }

    function liveResetTrack() {
      liveClearReference();
      liveRoom.trail = [];
      liveRoom.lastPoseTime = null;
    }

    function liveDistance(position, reference) {
      return Math.hypot(position[0] - reference[0], position[2] - reference[2]);
    }

    function liveUpdateTrail(people) {
      const tPose = liveRoom.sample?.pose?.t;
      if (!Number.isFinite(tPose) || tPose === liveRoom.lastPoseTime) return;
      liveRoom.lastPoseTime = tPose;
      const pelvis = livePelvis(liveSelected(people));
      liveRoom.trail = liveRoom.trail.filter((point) => tPose - point.t <= 6);
      if (!pelvis) return;
      const last = liveRoom.trail.at(-1);
      if (!last || tPose - last.t >= 0.09) {
        liveRoom.trail.push({ t: tPose, position: [pelvis[0], 0.02, pelvis[2]] });
        if (liveRoom.trail.length > 70) liveRoom.trail.shift();
      }
      if (liveRoom.reference) {
        liveRoom.peak = Math.max(liveRoom.peak, liveDistance(pelvis, liveRoom.reference));
      }
    }

    function liveRoomProjection(bounds, width, height) {
      const centerX = (bounds.min_x + bounds.max_x) / 2;
      const centerZ = (bounds.min_z + bounds.max_z) / 2;
      const roomSpan = Math.max(2.5, Math.hypot(bounds.max_x - bounds.min_x, bounds.max_z - bounds.min_z));
      const scale = Math.min(width * 0.86 / roomSpan, height * 0.85 / roomSpan) * liveRoom.zoom;
      const cosYaw = Math.cos(liveRoom.yaw), sinYaw = Math.sin(liveRoom.yaw);
      const cosPitch = Math.cos(liveRoom.pitch), sinPitch = Math.sin(liveRoom.pitch);
      return ([x, y, z]) => {
        const dx = x - centerX, dz = z - centerZ;
        const horizontal = dx * cosYaw + dz * sinYaw;
        const depth = dz * cosYaw - dx * sinYaw;
        const vertical = (y - 0.55) * cosPitch + depth * sinPitch;
        return [width / 2 + horizontal * scale, height / 2 - vertical * scale];
      };
    }

    function drawLiveRoom(people = livePeople()) {
      const canvas = $("live-room-canvas");
      const width = canvas.clientWidth, height = canvas.clientHeight;
      if (width <= 0 || height <= 0) return;
      const density = Math.min(2, window.devicePixelRatio || 1);
      if (canvas.width !== Math.round(width * density) ||
          canvas.height !== Math.round(height * density)) {
        canvas.width = Math.round(width * density);
        canvas.height = Math.round(height * density);
      }
      const ctx = canvas.getContext("2d");
      ctx.setTransform(density, 0, 0, density, 0, 0);
      ctx.clearRect(0, 0, width, height);
      const bounds = liveRoom.sample?.room_bounds || LIVE_ROOM_DEFAULT;
      const project = liveRoomProjection(bounds, width, height);
      const { min_x: x0, max_x: x1, min_z: z0, max_z: z1 } = bounds;
      function line(a, b, color, size = 1) {
        ctx.beginPath();
        ctx.moveTo(...project(a));
        ctx.lineTo(...project(b));
        ctx.strokeStyle = color;
        ctx.lineWidth = size;
        ctx.stroke();
      }
      function dot(point, color, radius = 3) {
        ctx.beginPath();
        ctx.arc(...project(point), radius, 0, 2 * Math.PI);
        ctx.fillStyle = color;
        ctx.fill();
      }
      function label(point, text, color) {
        const [x, y] = project(point);
        ctx.font = "12px sans-serif";
        ctx.fillStyle = color;
        ctx.fillText(text, x + 6, y - 6);
      }
      const corners = [[x0,0,z0], [x0,0,z1], [x1,0,z1], [x1,0,z0]];
      ctx.beginPath();
      ctx.moveTo(...project(corners[0]));
      corners.slice(1).forEach((point) => ctx.lineTo(...project(point)));
      ctx.closePath();
      ctx.fillStyle = "#142033";
      ctx.fill();
      ctx.strokeStyle = "#64748b";
      ctx.lineWidth = 1;
      ctx.stroke();
      const step = Math.max(1, Math.ceil(Math.max(x1 - x0, z1 - z0) / 18));
      for (let x = Math.ceil(x0 / step) * step; x <= x1; x += step) {
        line([x,0,z0], [x,0,z1], "#314158");
      }
      for (let z = Math.ceil(z0 / step) * step; z <= z1; z += step) {
        line([x0,0,z], [x1,0,z], "#314158");
      }
      line([0,0,0], [1,0,0], "#fda4af");
      line([0,0,0], [0,0,1], "#7dd3fc");
      line([0,0,0], [0,1,0], "#6ee7b7");
      label([1,0,0], "X", "#fda4af");
      label([0,0,1], "Z", "#7dd3fc");
      if (liveRoom.pitch < 1.5) label([0,1,0], "Y", "#6ee7b7");
      (liveRoom.sample?.cameras || []).forEach((camera) => {
        if (!camera.enabled) return;
        const active = Number.isFinite(camera.age_seconds) && camera.age_seconds <= LIVE_STALE_SECONDS;
        const color = active ? "#93c5fd" : "#8493aa";
        const end = camera.center.map((value, axis) => value + camera.forward[axis] * 0.65);
        dot(camera.center, color, 4);
        line(camera.center, end, color, 2);
        label(camera.center, camera.camera_id, color);
      });
      for (let index = 1; index < liveRoom.trail.length; index += 1) {
        const before = liveRoom.trail[index - 1], after = liveRoom.trail[index];
        if (after.t - before.t <= 0.45) line(before.position, after.position, "#67e8f9", 2);
        else dot(after.position, "#67e8f9", 2);
      }
      if (liveRoom.reference) {
        const [x, , z] = liveRoom.reference;
        const marker = [x, 0.025, z];
        const pelvis = livePelvis(liveSelected(people));
        dot(marker, "#fcd34d", 5);
        label(marker, t("live_mark"), "#fcd34d");
        if (pelvis) {
          ctx.setLineDash([4, 4]);
          line(marker, [pelvis[0], 0.025, pelvis[2]], "#fcd34d", 2);
          ctx.setLineDash([]);
        }
      }
      people.forEach((person) => {
        const joints = person.joints;
        const selected = String(person.id) === liveRoom.selected;
        LIVE_BONES.forEach(([start, end]) => {
          const a = joints[start], b = joints[end];
          if (liveVisibleJoint(a) && liveVisibleJoint(b)) {
            line(a, b, liveJointColor(Math.min(a[3], b[3])), selected ? 3 : 1.6);
          }
        });
        Object.values(joints).forEach((joint) => {
          if (liveVisibleJoint(joint)) dot(joint, liveJointColor(joint[3]), selected ? 3.5 : 2.4);
        });
        const marker = liveVisibleJoint(joints.head) ? joints.head : joints.pelvis;
        if (liveVisibleJoint(marker)) label(marker, "#" + person.id, "#f1f5f9");
      });
    }

    function liveJointName(name) {
      if (name[1] !== "_") return t("live_" + name);
      return t(name[0] === "l" ? "live_left" : "live_right") + " " + t("live_" + name.slice(2));
    }

    function renderLiveRoom() {
      const people = livePeople();
      const status = $("live-pose-status");
      const active = livePoseFresh();
      const mode = liveRoom.sample?.mode;
      status.textContent = active
        ? (mode === "synthetic" ? t("live_synthetic") + " · " : "") + people.length + " " + t("live_people")
        : t(liveRoom.failed ? "live_failed" : liveRoom.sample?.pose ? "live_stale" : "live_waiting");
      status.className = "pill " + (active ? "ok" : liveRoom.failed ? "warn" : "off");
      const optionIds = people.map((person) => String(person.id));
      if (liveRoom.selected && !optionIds.includes(liveRoom.selected)) {
        optionIds.unshift(liveRoom.selected);
      }
      syncSelect($("live-track"), optionIds, liveRoom.selected);
      for (const option of $("live-track").options) {
        const label = t("live_person") + " #" + option.value +
          (people.some((item) => String(item.id) === option.value) ? "" : " · " + t("live_lost"));
        if (option.textContent !== label) option.textContent = label;
      }
      const person = liveSelected(people);
      const position = livePelvis(person);
      const reference = liveRoom.reference;
      $("live-reference").disabled = !position;
      $("live-reference-clear").disabled = !reference;
      $("live-position").textContent = position ? position.map((v) => v.toFixed(2)).join(" / ") + " m" : "—";
      $("live-offset").textContent = position && reference
        ? [position[0] - reference[0], position[2] - reference[2]].map((v) => v.toFixed(2)).join(" / ") + " m"
        : "—";
      $("live-distance").textContent = position && reference
        ? liveDistance(position, reference).toFixed(2) + " / " + liveRoom.peak.toFixed(2) + " m"
        : "—";
      const joints = $("live-joint-values");
      if (!joints.childElementCount) {
        for (const name of LIVE_JOINTS) {
          const row = document.createElement("div");
          row.append(document.createElement("span"), document.createElement("strong"));
          joints.append(row);
        }
      }
      LIVE_JOINTS.forEach((name, index) => {
        const [label, value] = joints.children[index].children;
        label.textContent = liveJointName(name);
        const confidence = person?.joints?.[name]?.[3];
        value.textContent = confidence > 0 ? Math.round(confidence * 100) + "%" : "—";
        value.style.color = confidence > 0 ? liveJointColor(confidence) : "";
      });
      drawLiveRoom(people);
    }

    function acceptLivePose(data) {
      if (data.session !== liveRoom.session || data.calibration_revision !== liveRoom.revision) {
        liveRoom.session = data.session;
        liveRoom.revision = data.calibration_revision;
        liveRoom.selected = "";
        liveRoom.cameraKey = "";
        liveResetTrack();
        resetLiveCameraViews();
      }
      liveRoom.sample = data;
      liveRoom.receivedAt = performance.now();
      liveRoom.failed = false;
      const people = livePeople();
      if (!liveRoom.selected && people.length) liveRoom.selected = String(people[0].id);
      liveUpdateTrail(people);
      const cameraKey = JSON.stringify([data.hero_camera_id,
        data.cameras.map(({camera_id, kind, enabled}) => [camera_id, kind, enabled])]);
      if (liveRoom.cameraKey !== cameraKey) {
        liveRoom.cameraKey = cameraKey;
        setLiveCameraOptions(data.cameras, data.hero_camera_id);
      }
      renderLiveRoom();
    }

    async function pollLiveRoom() {
      if (state.activeTab !== "live" || document.hidden || liveRoom.request) return;
      const request = new AbortController();
      liveRoom.request = request;
      const timeout = setTimeout(() => request.abort(), 1800);
      try {
        const response = await fetch("/api/live/pose", { signal: request.signal });
        if (!response.ok) throw new Error("HTTP " + response.status);
        const data = await response.json();
        if (liveRoom.request === request && state.activeTab === "live" && !document.hidden) {
          acceptLivePose(data);
        }
      } catch (_) {
        if (liveRoom.request === request && state.activeTab === "live") {
          liveRoom.failed = true;
          renderLiveRoom();
        }
      } finally {
        clearTimeout(timeout);
        if (liveRoom.request === request) liveRoom.request = null;
      }
    }

    function pauseLiveTracking() {
      liveRoom.request?.abort();
      liveRoom.request = null;
      resetLiveCameraViews();
    }

    function setLiveView(yaw, pitch) {
      liveRoom.yaw = yaw;
      liveRoom.pitch = Math.max(0, Math.min(Math.PI / 2, pitch));
      drawLiveRoom();
    }

    function zoomLiveView(factor) {
      liveRoom.zoom = Math.max(0.35, Math.min(4, liveRoom.zoom * factor));
      drawLiveRoom();
    }

    $("live-view-orbit").addEventListener("click", () => setLiveView(-0.45, 0.45));
    $("live-view-top").addEventListener("click", () => setLiveView(0, Math.PI / 2));
    $("live-view-front").addEventListener("click", () => setLiveView(0, 0));
    $("live-zoom-in").addEventListener("click", () => zoomLiveView(1.2));
    $("live-zoom-out").addEventListener("click", () => zoomLiveView(1 / 1.2));
    $("live-track").addEventListener("change", () => {
      liveRoom.selected = $("live-track").value;
      liveResetTrack();
      renderLiveRoom();
    });
    $("live-reference").addEventListener("click", () => {
      const position = livePelvis(liveSelected(livePeople()));
      if (!position) return;
      liveRoom.reference = position;
      liveRoom.peak = 0;
      liveRoom.trail = [];
      renderLiveRoom();
    });
    $("live-reference-clear").addEventListener("click", () => {
      liveClearReference();
      renderLiveRoom();
    });

    const liveCanvas = $("live-room-canvas");
    liveCanvas.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      liveRoom.drag = { id: event.pointerId, x: event.clientX, y: event.clientY };
      liveCanvas.setPointerCapture(event.pointerId);
    });
    liveCanvas.addEventListener("pointermove", (event) => {
      const drag = liveRoom.drag;
      if (!drag || drag.id !== event.pointerId) return;
      setLiveView(liveRoom.yaw + (event.clientX - drag.x) * 0.009,
        liveRoom.pitch + (event.clientY - drag.y) * 0.009);
      drag.x = event.clientX;
      drag.y = event.clientY;
    });
    liveCanvas.addEventListener("lostpointercapture", () => { liveRoom.drag = null; });
    liveCanvas.addEventListener("keydown", (event) => {
      const rotation = {
        ArrowLeft: [-0.12, 0], ArrowRight: [0.12, 0], ArrowUp: [0, 0.12], ArrowDown: [0, -0.12],
      }[event.key];
      if (rotation) setLiveView(liveRoom.yaw + rotation[0], liveRoom.pitch + rotation[1]);
      else if (event.key === "+" || event.key === "=") zoomLiveView(1.2);
      else if (event.key === "-") zoomLiveView(1 / 1.2);
      else return;
      event.preventDefault();
    });
    if (typeof ResizeObserver !== "undefined") {
      new ResizeObserver(() => { if (state.activeTab === "live") drawLiveRoom(); }).observe(liveCanvas);
    }
    document.addEventListener("visibilitychange", () => {
      if (state.activeTab !== "live") return;
      if (document.hidden) pauseLiveTracking();
      else pollLiveRoom();
    });

    setInterval(pollLiveRoom, 80);
    setInterval(() => {
      if (state.activeTab === "live" && !document.hidden) pollLiveCameraViews();
    }, 200);
"""

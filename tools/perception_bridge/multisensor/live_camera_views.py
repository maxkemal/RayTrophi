"""Live camera-view fragment for the multisensor perception web panel."""

CAMERA_VIEWS_HTML = r"""
        <section class="card live-camera-views" id="live-camera-views">
          <div class="card-head">
            <h2 data-i18n="live_views_title">Canlı Kamera Görünümleri</h2>
          </div>
          <div class="live-camera-toolbar">
            <label class="field live-camera-select" for="live-camera-select">
              <span data-i18n="live_views_camera">Kamera</span>
              <select id="live-camera-select" aria-describedby="live-camera-status"></select>
            </label>
            <label class="live-card-toggle">
              <input id="live-card-toggle" type="checkbox" />
              <span data-i18n="live_views_hero">Hero kartını göster</span>
            </label>
          </div>
          <div class="live-view-grid">
            <div class="live-preview-panel">
              <div class="live-canvas-wrap">
                <canvas id="live-camera-canvas" width="960" height="540"
                        aria-describedby="live-camera-status"></canvas>
              </div>
              <p class="card-sub live-view-status" id="live-camera-status" role="status"></p>
            </div>
            <aside class="live-hero-panel" id="live-hero-panel" hidden>
              <div class="live-hero-checker">
                <img id="live-hero-image" alt="" />
              </div>
              <div class="live-hero-meta" id="live-hero-meta"></div>
            </aside>
          </div>
        </section>
"""

CAMERA_VIEWS_CSS = r"""
    .live-camera-views { min-width: 0; }
    .live-camera-toolbar { display: flex; flex-wrap: wrap; align-items: end; gap: 12px; }
    .live-camera-select { flex: 1 1 220px; min-width: 180px; }
    .live-card-toggle { display: inline-flex; align-items: center; gap: 8px; min-height: 38px; }
    .live-card-toggle input { width: 16px; height: 16px; accent-color: var(--accent); }
    .live-view-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 245px), 1fr));
      gap: 12px; margin-top: 12px;
    }
    .live-preview-panel, .live-hero-panel { min-width: 0; }
    .live-canvas-wrap { overflow: hidden; border: 1px solid var(--border); border-radius: 10px; background: #05070c; }
    #live-camera-canvas { display: block; width: 100%; height: auto; min-height: 150px; object-fit: contain; }
    .live-view-status { min-height: 1.45em; margin: 8px 0 0; }
    .live-hero-checker { display: grid; place-items: center; min-height: 150px; overflow: hidden; border: 1px solid var(--border); border-radius: 10px; background-color: #172033; background-image: linear-gradient(45deg, rgba(255,255,255,.09) 25%, transparent 25%, transparent 75%, rgba(255,255,255,.09) 75%), linear-gradient(45deg, rgba(255,255,255,.09) 25%, transparent 25%, transparent 75%, rgba(255,255,255,.09) 75%); background-position: 0 0, 8px 8px; background-size: 16px 16px; }
    #live-hero-image { display: block; max-width: 100%; max-height: 260px; object-fit: contain; }
    .live-hero-meta { color: var(--muted); font-size: 12px; margin-top: 7px; }
    @media (max-width: 700px) { .live-view-grid { grid-template-columns: 1fr; } .live-hero-panel { max-width: 280px; } }
"""

CAMERA_VIEWS_SCRIPT = r"""
    Object.assign(I18N.tr, {
      live_views_title: "Canlı Kamera Görünümleri",
      live_views_camera: "Kamera",
      live_views_hero: "Hero kartını göster",
      live_views_standby: "Kamera beklemede veya görüntü yok.",
      live_views_stale: "Görüntü gecikmiş ({{age}} sn).",
      live_views_zero: "Görüntü alındı · kişi algılanmadı",
      live_views_people: "{{count}} kişi · {{age}} sn önce",
      live_views_no_camera: "Kamera seçilmedi.",
      live_views_error: "Kamera görüntüsü alınamadı.",
      live_views_synthetic: "Sentetik",
      live_views_card: "Hero · {{camera}} · {{age}} sn önce",
      live_views_card_wait: "Hero kartı bekleniyor…",
    });
    Object.assign(I18N.en, {
      live_views_title: "Live Camera Views",
      live_views_camera: "Camera",
      live_views_hero: "Show hero card",
      live_views_standby: "Camera is on standby or has no frame.",
      live_views_stale: "Frame is stale ({{age}} s).",
      live_views_zero: "Frame received · no people detected",
      live_views_people: "{{count}} people · {{age}} s ago",
      live_views_no_camera: "No camera selected.",
      live_views_error: "Could not fetch camera view.",
      live_views_synthetic: "Synthetic",
      live_views_card: "Hero · {{camera}} · {{age}} s ago",
      live_views_card_wait: "Waiting for hero card…",
    });

    const liveCameraViewState = {
      cameras: [], heroId: "", selectedId: "", epoch: 0,
      requests: new Map(), cardRequest: null,
      latest: new Map(), card: null,
    };

    function liveViewText(key, values = {}) {
      let value = t(key);
      Object.entries(values).forEach(([name, replacement]) => {
        value = value.replaceAll("{{" + name + "}}", String(replacement));
      });
      return value;
    }

    function liveCameraId() { return liveCameraViewState.selectedId || $("live-camera-select")?.value || ""; }

    function liveAge(age) {
      const number = Number(age);
      return Number.isFinite(number) && number >= 0 ? number.toFixed(1) : "?";
    }

    function liveSourceSize(frame) {
      const width = Number(frame?.width);
      const height = Number(frame?.height);
      return { width: Number.isFinite(width) && width > 0 ? Math.round(width) : 1280,
        height: Number.isFinite(height) && height > 0 ? Math.round(height) : 720 };
    }

    function liveDrawFrame(frame) {
      const canvas = $("live-camera-canvas");
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      const source = liveSourceSize(frame);
      const scale = Math.min(1, 960 / Math.max(source.width, source.height));
      const width = Math.max(1, Math.round(source.width * scale));
      const height = Math.max(1, Math.round(source.height * scale));
      canvas.width = width; canvas.height = height;
      ctx.clearRect(0, 0, width, height);
      ctx.fillStyle = "#05070c"; ctx.fillRect(0, 0, width, height);
      if (frame.image) ctx.drawImage(frame.image, 0, 0, width, height);
      const persons = Array.isArray(frame.persons) ? frame.persons : [];
      persons.forEach((person) => {
        const joints = person && person.joints && typeof person.joints === "object" ? person.joints : {};
        const pointMap = new Map();
        Object.entries(joints).forEach(([name, point]) => {
          if (!Array.isArray(point) || !Number.isFinite(point[2]) || point[2] <= 0) return;
          const u = Number(point[0]) * scale, v = Number(point[1]) * scale;
          if (!Number.isFinite(u) || !Number.isFinite(v)) return;
          pointMap.set(name, [u, v, point[2]]);
          ctx.beginPath(); ctx.arc(u, v, 4, 0, Math.PI * 2);
          ctx.fillStyle = liveJointColor(point[2]); ctx.fill();
        });
        LIVE_BONES.forEach(([jointA, jointB]) => {
          const a = pointMap.get(jointA);
          const b = pointMap.get(jointB);
          if (!a || !b) return;
          ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]);
          ctx.lineWidth = 2.5; ctx.strokeStyle = liveJointColor(Math.min(a[2], b[2])); ctx.stroke();
        });
      });
      const age = Number(frame.age_seconds);
      const status = $("live-camera-status");
      if (!status) return;
      if (!frame.image && !persons.length) status.textContent = liveViewText("live_views_standby");
      else if (Number.isFinite(age) && age > LIVE_STALE_SECONDS) status.textContent = liveViewText("live_views_stale", { age: liveAge(age) });
      else if (!persons.length) status.textContent = liveViewText("live_views_zero");
      else status.textContent = liveViewText("live_views_people", { count: persons.length, age: liveAge(age) });
      if (frame.mode === "synthetic") {
        status.textContent = liveViewText("live_views_synthetic") + " · " + status.textContent;
      }
    }

    function liveRenderCard() {
      const panel = $("live-hero-panel"), image = $("live-hero-image"), meta = $("live-hero-meta");
      if (!panel || !image || !meta) return;
      const enabled = $("live-card-toggle")?.checked;
      panel.hidden = !enabled;
      if (!enabled) { image.removeAttribute("src"); return; }
      const card = liveCameraViewState.card;
      if (!card?.png) { image.removeAttribute("src"); meta.textContent = liveViewText("live_views_card_wait"); return; }
      const url = "data:image/png;base64," + card.png;
      if (image.getAttribute("src") !== url) image.src = url;
      image.alt = "Hero · " + card.camera_id;
      meta.textContent = liveViewText("live_views_card", { camera: card.camera_id, age: liveAge(card.age_seconds) });
    }

    function renderLiveCameraLanguage() {
      document.querySelectorAll("#live-camera-views [data-i18n]").forEach((element) => {
        element.textContent = t(element.getAttribute("data-i18n"));
      });
      const frame = liveCameraViewState.latest.get(liveCameraId());
      if (frame) liveDrawFrame(frame);
      else if ($("live-camera-status")) $("live-camera-status").textContent = liveCameraId() ? liveViewText("live_views_standby") : liveViewText("live_views_no_camera");
      liveRenderCard();
    }

    function setLiveCameraOptions(cameras, heroId = "") {
      const select = $("live-camera-select");
      liveCameraViewState.cameras = Array.isArray(cameras) ? cameras.filter((camera) => camera && camera.camera_id != null) : [];
      liveCameraViewState.heroId = String(heroId || "");
      const ids = liveCameraViewState.cameras.map((camera) => String(camera.camera_id));
      const enabled = liveCameraViewState.cameras.filter((camera) => camera.enabled !== false)
        .map((camera) => String(camera.camera_id));
      const preferred = [liveCameraViewState.selectedId, liveCameraViewState.heroId, enabled[0]]
        .find((id) => enabled.includes(id));
      syncSelect(select, ids, preferred);
      liveCameraViewState.cameras.forEach((camera) => {
        const cameraId = String(camera.camera_id);
        const option = select ? Array.from(select.options).find((item) => item.value === cameraId) : null;
        if (option) { option.disabled = camera.enabled === false; option.textContent = String(camera.camera_id) + (camera.kind ? " · " + camera.kind : ""); }
      });
      const previous = liveCameraViewState.selectedId;
      if (!enabled.length) select.selectedIndex = -1;
      liveCameraViewState.selectedId = select?.value || "";
      if (previous !== liveCameraViewState.selectedId) resetLiveCameraViews();
      renderLiveCameraLanguage();
    }

    async function pollLiveCameraViews() {
      pollLiveHeroCard();
      if (typeof state === "undefined" || state.activeTab !== "live" || document.hidden) return;
      const cameraId = liveCameraId();
      if (!cameraId || liveCameraViewState.requests.has(cameraId)) return;
      const epoch = liveCameraViewState.epoch;
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 2200);
      liveCameraViewState.requests.set(cameraId, controller);
      try {
        const data = await fetch("/api/live/camera/" + encodeURIComponent(cameraId), { signal: controller.signal }).then(async (response) => {
          const body = await response.json(); if (!response.ok || body.ok === false) throw new Error(body.error || ("HTTP " + response.status)); return body;
        });
        if (epoch !== liveCameraViewState.epoch || cameraId !== liveCameraId() || document.hidden || state.activeTab !== "live") return;
        const frame = { ...data, persons: Array.isArray(data.persons) ? data.persons : [], image: null };
        if (data.image_jpeg) {
          const image = new Image();
          await new Promise((resolve) => { image.onload = resolve; image.onerror = resolve; image.src = "data:image/jpeg;base64," + data.image_jpeg; });
          if (image.naturalWidth) frame.image = image;
        }
        if (epoch !== liveCameraViewState.epoch || cameraId !== liveCameraId() || document.hidden || state.activeTab !== "live") return;
        liveCameraViewState.latest.set(cameraId, frame);
        liveDrawFrame(frame);
      } catch (error) { if (error.name !== "AbortError" && epoch === liveCameraViewState.epoch) { const status = $("live-camera-status"); if (status) status.textContent = liveViewText("live_views_error"); } }
      finally {
        clearTimeout(timeout);
        if (liveCameraViewState.requests.get(cameraId) === controller) liveCameraViewState.requests.delete(cameraId);
      }
    }

    async function pollLiveHeroCard() {
      if (!$("live-card-toggle")?.checked || typeof state === "undefined" || state.activeTab !== "live" || document.hidden || liveCameraViewState.cardRequest) return;
      const epoch = liveCameraViewState.epoch;
      const controller = new AbortController(); liveCameraViewState.cardRequest = controller;
      const timeout = setTimeout(() => controller.abort(), 2200);
      try {
        const data = await fetch("/api/live/card", { signal: controller.signal }).then(async (response) => {
          const body = await response.json(); if (!response.ok || body.ok === false) throw new Error(body.error || ("HTTP " + response.status)); return body;
        });
        if (epoch === liveCameraViewState.epoch && !document.hidden && state.activeTab === "live"
            && $("live-card-toggle").checked) {
          liveCameraViewState.card = data.png && data.camera_id === liveCameraViewState.heroId
            ? data : null;
          liveRenderCard();
        }
      } catch (_) {
        if (epoch === liveCameraViewState.epoch) {
          liveCameraViewState.card = null;
          liveRenderCard();
        }
      } finally {
        clearTimeout(timeout);
        if (liveCameraViewState.cardRequest === controller) liveCameraViewState.cardRequest = null;
      }
    }

    function resetLiveCameraViews() {
      liveCameraViewState.epoch += 1;
      liveCameraViewState.requests.forEach((controller) => controller.abort());
      liveCameraViewState.requests.clear();
      if (liveCameraViewState.cardRequest) liveCameraViewState.cardRequest.abort();
      liveCameraViewState.cardRequest = null; liveCameraViewState.latest.clear(); liveCameraViewState.card = null;
      const canvas = $("live-camera-canvas");
      if (canvas) { const ctx = canvas.getContext("2d"); ctx.clearRect(0, 0, canvas.width, canvas.height); }
      liveRenderCard(); renderLiveCameraLanguage();
    }

    $("live-camera-select")?.addEventListener("change", () => {
      liveCameraViewState.selectedId = $("live-camera-select").value;
      resetLiveCameraViews();
      pollLiveCameraViews();
    });
    $("live-card-toggle")?.addEventListener("change", () => { liveCameraViewState.card = null; liveRenderCard(); pollLiveHeroCard(); });
"""

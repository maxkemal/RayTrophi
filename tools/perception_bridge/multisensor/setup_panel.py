"""Guided workstation setup for the perception manager's embedded web page."""

SETUP_CSS = """
    [hidden] { display: none !important; }
    .grid-2 { grid-template-columns: repeat(auto-fit, minmax(min(100%, 340px), 1fr)); }
    #setup h2, #setup p { margin: 0; }
    .setup-roles { display: flex; flex-wrap: wrap; gap: 8px; }
    .setup-roles button { border: 1px solid var(--border); padding: 10px 14px; }
    .setup-steps { display: grid; gap: 6px; padding: 0; list-style: none; }
    .setup-steps li {
      display: grid; grid-template-columns: minmax(0, 1fr) auto; align-items: start;
      gap: 6px 12px; padding: 8px 0; border-bottom: 1px solid var(--border);
      overflow-wrap: anywhere;
    }
    .setup-steps small { grid-column: 1 / -1; color: var(--muted); }
    .setup-lan { display: flex; align-items: end; flex-wrap: wrap; gap: 8px; }
    .setup-lan .field { flex: 1 1 170px; min-width: 0; margin-bottom: 0; }
    .setup-path { overflow-wrap: anywhere; }
    #cal-canvas:focus-visible {
      outline: 2px solid var(--mint); outline-offset: -2px;
    }
"""

SETUP_HEADER = """
      <section class="card" id="setup" hidden>
        <h2 id="setup-title" data-i18n="setup_title">Bu PC’nin rolü</h2>
        <p class="card-sub" id="setup-machine"></p>
        <div class="setup-roles" id="setup-roles" role="group" aria-labelledby="setup-machine">
          <button type="button" class="seg-btn" data-setup="camera" aria-pressed="false"
                  data-i18n="setup_camera">Kamera PC’si</button>
          <button type="button" class="seg-btn" data-setup="player" aria-pressed="false"
                  data-i18n="setup_player">Player PC’si</button>
          <button type="button" class="seg-btn" data-setup="same_pc" aria-pressed="false"
                  data-i18n="setup_same">Aynı PC</button>
        </div>
        <p class="card-sub" id="setup-instructions"></p>
      </section>
"""

CAMERA_STEPS = """
          <ol class="setup-steps" id="camera-steps" aria-live="polite"></ol>
          <div class="setup-lan" id="setup-lan" hidden>
            <div class="field">
              <label for="setup-address" data-i18n="setup_address">Player PC’ye girilecek IPv4</label>
              <select id="setup-address"></select>
            </div>
            <button type="button" class="btn btn-ghost" id="setup-copy"
                    data-i18n="setup_copy">Adresi Kopyala</button>
          </div>
          <div class="msg" role="status" id="setup-copy-msg"></div>
"""

RELAY_STEPS = """
          <ol class="setup-steps" id="relay-steps" aria-live="polite"></ol>
"""

SETUP_SCRIPT = r"""
    const setupLabels = {
      tr: {
        setup_title: "Bu PC’nin rolü",
        setup_camera: "Kamera PC’si",
        setup_player: "Player PC’si",
        setup_same: "Aynı PC",
        setup_machine: "Panelin çalıştığı PC",
        setup_choose: "Bu bilgisayarın görevini seçin.",
        setup_camera_hint: "Kameraları bu PC’ye bağlayın. Akışı başlatın ve gösterilen IPv4 adresini Player PC’ye girin.",
        setup_player_hint: "Bu PC’de RayTrophi Player’ı ve sahneyi açın. Kamera PC’sinin IPv4 adresini aşağıya girin.",
        setup_same_hint: "Akışı başlatın, bu PC’de Player’ı ve sahneyi açın, ardından köprüyü bağlayın.",
        setup_remote: "Bu panel başka bir PC’de çalışıyor. Player köprüsü için Player PC’deki yerel paneli açın (127.0.0.1).",
        setup_web: "Panel erişimi",
        setup_capture: "Kamera veya kamerasız test akışı",
        setup_lan: "Player PC için ağ akışı",
        setup_address: "Player PC’ye girilecek IPv4",
        setup_copy: "Adresi Kopyala",
        setup_copied: "IPv4 kopyalandı",
        setup_copy_manual: "Adresi listeden okuyup Player PC’ye girin.",
        setup_no_ip: "Özel IPv4 bulunamadı. Bu PC’nin Ethernet veya Wi-Fi IPv4 adresini ipconfig ile kontrol edin.",
        setup_lan_restart: "LAN akışı için sunucuyu durdurup Kamera PC’si rolünde yeniden başlatın.",
        setup_view_rig: "Kalibrasyon dosyası",
        setup_saved: "Diskte kayıtlı",
        setup_unsaved: "İlk kayıtta oluşturulur",
        setup_camera_count: "Bağlı kamera sayısı",
        setup_source_hint: "Birden çok kamera için sürücüleri ve kaynakları aynı sırada, virgülle ayırın.",
        setup_network: "1. Kamera PC ile bağlantı",
        setup_pipe: "2. Bu PC’deki Player bağlantısı",
        setup_delivery: "3. Player’a veri aktarımı",
        setup_wait: "Bekliyor",
        setup_ready: "Hazır",
        setup_test: "Test ediliyor",
        setup_error: "Kontrol edin",
        setup_local: "Bu PC",
        setup_remote_web: "Yerel ağ üzerinden",
        setup_pose_live: "İskelet geliyor",
        setup_card_live: "Kart geliyor",
        setup_pose_wait: "İskelet bekleniyor",
        setup_card_wait: "Kart bekleniyor",
        setup_udp: "İskelet UDP portu",
        setup_dry_run: "Test alıcısı · Player bağlı değil",
        setup_check_camera: "Kamera sunucusunu, IPv4 adresini ve TCP 9700/9701 erişimini kontrol edin.",
        setup_check_player: "Player’ı bu PC’de açın. Player ve köprüyü aynı Windows kullanıcısıyla çalıştırın.",
        setup_stalled: "Yeni veri gelmiyor. Kamera PC’de akışı, Player PC’de güvenlik duvarını kontrol edin. Kamera kartı için kadrajda biri olmalı.",
        setup_forwarding: "Player’a iletim hata verdi. Player’ı kontrol edip köprüyü yeniden bağlayın.",
        setup_invalid_ip: "Kamera PC’de gösterilen özel IPv4 adresini girin.",
        setup_pending: "Bağlantı kuruluyor…",
        setup_capture_stalled: "Yeni kare yok. Kamera ve sürücü ayarlarını kontrol edin.",
        setup_capture_wait: "İlk kare bekleniyor.",
        setup_stream_options: "Player köprüsünü durdurup yeniden bağlayarak görünümü değiştirin.",
        setup_cal_keys: "Klavye: Oklarla imleci taşıyın, Shift ile hızlandırın. Enter köşe ekler, Backspace son köşeyi siler.",
      },
      en: {
        setup_title: "This PC’s role",
        setup_camera: "Camera PC",
        setup_player: "Player PC",
        setup_same: "Same PC",
        setup_machine: "PC running this panel",
        setup_choose: "Choose what this computer will do.",
        setup_camera_hint: "Connect the cameras to this PC. Start the stream and enter the displayed IPv4 address on the Player PC.",
        setup_player_hint: "Open RayTrophi Player and the scene on this PC. Enter the Camera PC’s IPv4 address below.",
        setup_same_hint: "Start the stream, open Player and the scene on this PC, then connect the bridge.",
        setup_remote: "This panel runs on another PC. Open the local panel on the Player PC (127.0.0.1) to connect its bridge.",
        setup_web: "Panel access",
        setup_capture: "Camera or camera-free test stream",
        setup_lan: "Network stream for the Player PC",
        setup_address: "IPv4 to enter on the Player PC",
        setup_copy: "Copy Address",
        setup_copied: "IPv4 copied",
        setup_copy_manual: "Enter the selected IPv4 address on the Player PC.",
        setup_no_ip: "No private IPv4 found. Check this PC’s Ethernet or Wi-Fi IPv4 address with ipconfig.",
        setup_lan_restart: "Stop the server and restart it in the Camera PC role to enable the LAN stream.",
        setup_view_rig: "Calibration file",
        setup_saved: "Saved to disk",
        setup_unsaved: "Created on first save",
        setup_camera_count: "Connected camera count",
        setup_source_hint: "For multiple cameras, enter comma-separated drivers and sources in matching order.",
        setup_network: "1. Camera PC connection",
        setup_pipe: "2. Player connection on this PC",
        setup_delivery: "3. Data delivered to Player",
        setup_wait: "Waiting",
        setup_ready: "Ready",
        setup_test: "Checking",
        setup_error: "Check",
        setup_local: "This PC",
        setup_remote_web: "Over the local network",
        setup_pose_live: "Skeleton arriving",
        setup_card_live: "Card arriving",
        setup_pose_wait: "Waiting for skeleton",
        setup_card_wait: "Waiting for card",
        setup_udp: "Skeleton UDP port",
        setup_dry_run: "Test receiver · Player disconnected",
        setup_check_camera: "Check the camera server, IPv4 address, and access to TCP 9700/9701.",
        setup_check_player: "Open Player on this PC. Run the bridge and Player under the same Windows user.",
        setup_stalled: "No new data. Check the stream on the Camera PC and the firewall on the Player PC. Camera cards require a person in view.",
        setup_forwarding: "Delivery to Player failed. Check Player and reconnect the bridge.",
        setup_invalid_ip: "Enter the private IPv4 address shown on the Camera PC.",
        setup_pending: "Connecting…",
        setup_capture_stalled: "No new frames. Check the camera and driver settings.",
        setup_capture_wait: "Waiting for the first frame.",
        setup_stream_options: "Stop and reconnect the bridge to change representation.",
        setup_cal_keys: "Keyboard: Move with the arrow keys. Use Shift to move faster. Enter adds a corner and Backspace removes the last.",
      },
    };
    Object.assign(I18N.tr, setupLabels.tr);
    Object.assign(I18N.en, setupLabels.en);

    let setupRole = "";
    let setupPending = "";
    let cameraCountEdited = false;
    let calibrationKeysActive = false;
    const loopbackPanel = ["127.0.0.1", "localhost", "[::1]"].includes(location.hostname);
    try { setupRole = localStorage.getItem("rt_perception_setup") || ""; } catch (_err) {}
    if (!["camera", "player", "same_pc"].includes(setupRole)) setupRole = "";

    function setupSteps(id, steps) {
      const list = $(id);
      const content = steps.map(([label, status, detail]) => {
        const badge = {ready: "ok", wait: "off", test: "accent", error: "warn"}[status];
        return '<li><span>' + esc(t(label)) + '</span><span class="pill ' + badge + '">' +
          esc(t("setup_" + status)) + '</span>' +
          (detail ? "<small>" + esc(detail) + "</small>" : "") + "</li>";
      }).join("");
      if (list.innerHTML !== content) list.innerHTML = content;
    }

    function setupText(id, value) {
      if ($(id).textContent !== value) $(id).textContent = value;
    }

    function renderSetup() {
      const ns = state.lastNodeStatus || {};
      const health = ns.health || {};
      const lanAddresses = new Set(ns.lan_addresses || []);
      if (ns.camera_node && validPlayerAddress(location.hostname)) lanAddresses.add(location.hostname);
      const addresses = Array.from(lanAddresses);
      const standalone = ns.available === false && Boolean(state.lastStatus?.server);
      const hasManager = Boolean(ns.machine_name);
      if (ns.camera_node) setupRole = "camera";
      const showCamera = setupRole === "camera" || setupRole === "same_pc";
      const showPlayer = setupRole === "player" || setupRole === "same_pc";
      $("setup").hidden = !hasManager;
      $("setup-server").hidden = !standalone && (!hasManager || !showCamera);
      $("setup-relay").hidden = !hasManager || !showPlayer;
      $("setup-grid").hidden = hasManager && !setupRole;
      $("tab-calibration-btn").hidden = hasManager && !showCamera;
      $("tab-live-btn").hidden = !hasManager || setupRole === "player";
      $("tab-advanced-btn").hidden = hasManager && !showCamera;
      $("subtitle").hidden = hasManager && !showCamera;
      $("setup-roles").hidden = Boolean(ns.camera_node);
      setupText("setup-title", t(ns.camera_node ? "camera_profile_node" : "setup_title"));
      setupText("setup-machine", t("setup_machine") + " · " + (ns.machine_name || ""));
      setupText("setup-instructions", ns.camera_node ? t("camera_profile_tip") : showPlayer && !loopbackPanel
        ? t("setup_remote") : t({
          camera: "setup_camera_hint", player: "setup_player_hint", same_pc: "setup_same_hint",
        }[setupRole] || "setup_choose"));
      document.querySelectorAll("[data-setup]").forEach((button) => {
        const selected = button.dataset.setup === setupRole;
        button.classList.toggle("active", selected);
        button.setAttribute("aria-pressed", String(selected));
      });
      $("relay-host-wrap").hidden = setupRole !== "player";
      $("setup-ip-port").hidden = setupRole !== "player";
      $("setup-lan").hidden = setupRole !== "camera" || !health.lan_enabled ||
        !addresses.length;
      const ipKey = JSON.stringify(addresses);
      if ($("setup-address").dataset.addresses !== ipKey) {
        syncSelect($("setup-address"), addresses, location.hostname);
        $("setup-address").dataset.addresses = ipKey;
      }
      const captureAge = ns.server_stats?.capture_age_seconds;
      const captureError = ns.last_error || ns.camera_profile_error;
      setupSteps("camera-steps", [
        ["setup_web", state.serviceOnline ? "ready" : "error",
          t(loopbackPanel ? "setup_local" : "setup_remote_web") + " · " + location.host],
        ["setup_capture", health.capture_live ? "ready" : (captureError ? "error" : "wait"),
          (health.capture_live ? "" : captureError) || (ns.server_running && !health.capture_live
            ? t(captureAge == null ? "setup_capture_wait" : "setup_capture_stalled") : "")],
        ...(setupRole === "camera" ? [[
          "setup_lan", health.lan_enabled && addresses.length ? "ready" : "wait",
          health.lan_enabled ? (addresses.length
            ? "TCP " + ns.control_port + " / " + ns.card_port : t("setup_no_ip"))
            : ns.server_running ? t("setup_lan_restart") : "",
        ]] : []),
      ]);
      const rigText = ns.rig_path
        ? t("setup_view_rig") + " · " + t(ns.rig_saved ? "setup_saved" : "setup_unsaved") +
          " · " + ns.rig_path : "";
      setupText("setup-rig-path", rigText);
      if (!ns.camera_node && !cameraCountEdited && state.lastStatus?.rig_summary && ns.rig_saved) {
        const enabled = state.lastStatus.rig_summary.cameras?.filter((cam) => cam.enabled);
        $("live-camera-count").value = String(enabled?.length || 1);
      }
      const phase = health.relay_phase;
      const client = ns.client_stats || {};
      const delivery = [
        client.want_skeleton ? t(health.pose_live ? "setup_pose_live" : "setup_pose_wait")
          + " (" + t("setup_udp") + " " + client.udp_port + ")" : "",
        client.want_card ? t(health.card_live ? "setup_card_live" : "setup_card_wait") : "",
      ].filter(Boolean).join(" · ");
      const streamProblem = {stream_stalled: "setup_stalled", forwarding_failed: "setup_forwarding"}[phase];
      setupSteps("relay-steps", [
        ["setup_network", health.camera_verified ? "ready" : phase === "camera_unreachable"
          ? "error" : setupPending === "relay" ? "test" : "wait",
          phase === "camera_unreachable" ? t("setup_check_camera") : (ns.relay_target || "")],
        ["setup_pipe", health.player_verified ? "ready" : phase === "player_unavailable"
          ? "error" : "wait", phase === "player_unavailable" ? t("setup_check_player")
          : ns.relay_running && !health.player_verified ? t("setup_dry_run") : ""],
        ["setup_delivery", streamProblem ? "error" : phase === "streaming" && health.player_verified
          ? "ready" : "wait", [delivery, streamProblem && t(streamProblem)].filter(Boolean).join(" · ")],
      ]);
      if (setupPending === "server") $("btn-node-toggle").disabled = true;
      if (setupPending === "relay" || !loopbackPanel) $("btn-relay-toggle").disabled = true;
      $("btn-relay-toggle").textContent = setupPending === "relay" ? t("setup_pending")
        : t(ns.relay_running ? "relay_disconnect" : "relay_connect");
      document.querySelectorAll("#rep-pills button").forEach((button) => {
        button.disabled = Boolean(ns.relay_running || setupPending === "relay");
      });
      $("setup-rep-hint").hidden = !ns.relay_running;
      $("btn-scan-devices").disabled = ns.mode === "live" && ns.server_running;
      renderCameraProfile(ns);
    }

    document.querySelectorAll("[data-setup]").forEach((button) => {
      button.addEventListener("click", () => {
        setupRole = button.dataset.setup;
        $("tab-control-btn").click();
        try { localStorage.setItem("rt_perception_setup", setupRole); } catch (_err) {}
        renderNodeControls();
      });
    });
    $("live-camera-count").addEventListener("input", () => { cameraCountEdited = true; });
    for (const id of ["relay-server-host", "relay-server-port"]) {
      try {
        const value = localStorage.getItem("rt_perception_" + id);
        if (value) $(id).value = value;
      } catch (_err) {}
      $(id).addEventListener("change", () => {
        try { localStorage.setItem("rt_perception_" + id, $(id).value); } catch (_err) {}
      });
    }
    $("setup-copy").addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText($("setup-address").value);
        setupText("setup-copy-msg", t("setup_copied"));
      } catch (_err) {
        setupText("setup-copy-msg", t("setup_copy_manual"));
      }
    });

    function validPlayerAddress(value) {
      const parts = value.split(".");
      return parts.length === 4 && parts.every((part) => /^(0|[1-9]\d{0,2})$/.test(part) && Number(part) <= 255)
        && /^(10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)/.test(value);
    }

    function handleCalibrationKey(event) {
      if (!hasFloorPreview()) return;
      const canvas = event.currentTarget;
      const keys = {ArrowUp: [0, -1], ArrowDown: [0, 1], ArrowLeft: [-1, 0], ArrowRight: [1, 0]};
      if (event.key in keys) {
        const [x, y] = state.hoverPt || [canvas.width / 2, canvas.height / 2];
        const [dx, dy] = keys[event.key];
        const step = event.shiftKey ? 20 : 1;
        state.hoverPt = [
          Math.max(0, Math.min(canvas.width - 1, x + dx * step)),
          Math.max(0, Math.min(canvas.height - 1, y + dy * step)),
        ];
      } else if (event.key === "Enter" && state.corners.length < 4) {
        state.corners.push(state.hoverPt || [canvas.width / 2, canvas.height / 2]);
      } else if (event.key === "Backspace" && state.corners.length) {
        state.corners.pop();
      } else {
        return;
      }
      event.preventDefault();
      calibrationKeysActive = true;
      renderCalibrationPanel();
    }
    function drawSetupCalibrationCursor(ctx) {
      if (!calibrationKeysActive || !state.hoverPt || state.corners.length === 4) return;
      const [x, y] = state.hoverPt;
      ctx.save();
      ctx.strokeStyle = "#a7f3d0";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(x - 12, y);
      ctx.lineTo(x + 12, y);
      ctx.moveTo(x, y - 12);
      ctx.lineTo(x, y + 12);
      ctx.stroke();
      ctx.restore();
    }
    $("cal-canvas").addEventListener("keydown", handleCalibrationKey);
    $("cal-canvas").addEventListener("pointerdown", () => { calibrationKeysActive = false; });
"""

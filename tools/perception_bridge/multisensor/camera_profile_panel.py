"""The boot-profile controls shared by the browser and the camera node API."""

CAMERA_PROFILE_FIELDS = """
            <section id="camera-profile-fields" hidden>
              <div class="field">
                <label for="camera-profile-fps" data-i18n="camera_profile_fps">Hedef FPS</label>
                <input id="camera-profile-fps" type="number" value="30" min="1" max="60" step="1"
                       required />
              </div>
              <label class="row" for="camera-profile-auto">
                <input type="checkbox" id="camera-profile-auto" checked />
                <span data-i18n="camera_profile_auto">Açılışta algılamayı başlat</span>
              </label>
              <button type="button" class="btn btn-ghost" id="btn-camera-profile-save"
                      data-i18n="camera_profile_save">Kamera Ayarlarını Kaydet</button>
              <p class="card-sub setup-path" id="camera-profile-status"></p>
              <div class="msg" role="status" id="camera-profile-msg"></div>
            </section>
"""

CAMERA_PROFILE_SCRIPT = """
    Object.assign(I18N.tr, {
      camera_profile_node: "Kamera düğümü",
      camera_profile_tip: "Kamera ayarlarını kaydedin. Akış adresini Windows Player paneline girin.",
      camera_profile_fps: "Hedef FPS",
      camera_profile_auto: "Açılışta algılamayı başlat",
      camera_profile_save: "Kamera Ayarlarını Kaydet",
      camera_profile_first: "Henüz açılış profili yok.",
      camera_profile_enabled: "Kayıtlı · Açılışta algılama açık.",
      camera_profile_disabled: "Kayıtlı · Açılışta algılama kapalı.",
      camera_profile_saved: "Kaydedildi. Şimdi uygulamak için canlı akışı başlatın.",
      camera_profile_restart: "Kaydedildi. Şimdi uygulamak için akışı durdurup yeniden başlatın.",
    });
    Object.assign(I18N.en, {
      camera_profile_node: "Camera node",
      camera_profile_tip: "Save camera settings and enter the stream address in the Windows Player panel.",
      camera_profile_fps: "Target FPS",
      camera_profile_auto: "Start capture at boot",
      camera_profile_save: "Save Camera Settings",
      camera_profile_first: "No boot profile saved yet.",
      camera_profile_enabled: "Saved · Capture starts at boot.",
      camera_profile_disabled: "Saved · Capture at boot is off.",
      camera_profile_saved: "Saved. Start the live stream to apply the settings now.",
      camera_profile_restart: "Saved. Stop and restart the stream to apply the settings now.",
    });

    let cameraProfileLoaded = false;

    function liveCameraInputs() {
      const inputs = {
        driver: $("node-driver").value.trim() || "opencv",
        sources: $("node-sources").value.trim() || "0",
        live_camera_count: $("live-camera-count").valueAsNumber,
      };
      if (state.lastNodeStatus?.camera_node) {
        inputs.fps = $("camera-profile-fps").valueAsNumber;
      }
      return inputs;
    }

    function validateLiveCameraInputs() {
      return $("live-camera-count").reportValidity() &&
        (!state.lastNodeStatus?.camera_node || $("camera-profile-fps").reportValidity());
    }

    function renderCameraProfile(node) {
      $("camera-profile-fields").hidden = !node.camera_node;
      if (!node.camera_node) return;
      const profile = node.camera_profile;
      if (!cameraProfileLoaded) {
        cameraProfileLoaded = true;
        setModeUI(node.server_running ? node.mode : "live");
        if (profile) {
          $("live-camera-count").value = profile.live_camera_count;
          $("node-driver").value = profile.driver.join(", ");
          $("node-sources").value = profile.sources.map((source) => source ?? "auto").join(", ");
          $("camera-profile-fps").value = profile.fps;
          $("camera-profile-auto").checked = profile.auto_start;
        } else if (node.rig_saved) {
          $("live-camera-count").value = state.lastStatus?.rig_summary.cameras
            ?.filter((camera) => camera.enabled).length || 1;
        }
      }
      const key = profile ? (profile.auto_start ? "camera_profile_enabled" : "camera_profile_disabled")
        : "camera_profile_first";
      setupText("camera-profile-status", t(key) + " " + node.camera_profile_path);
      $("btn-camera-profile-save").disabled = Boolean(setupPending);
    }

    $("btn-camera-profile-save").addEventListener("click", async () => {
      if (setupPending || !state.lastNodeStatus?.camera_node || !validateLiveCameraInputs()) return;
      setupPending = "profile";
      setMsg("camera-profile-msg", "");
      renderNodeControls();
      try {
        const result = await apiJson("/api/camera/profile", "POST", {
          ...liveCameraInputs(),
          auto_start: $("camera-profile-auto").checked,
        });
        Object.assign(state.lastNodeStatus, result);
        setMsg("camera-profile-msg", t(state.lastNodeStatus.server_running
          ? "camera_profile_restart" : "camera_profile_saved"));
      } catch (error) {
        setMsg("camera-profile-msg", error.message, true);
      } finally {
        setupPending = "";
        renderNodeControls();
      }
    });
"""

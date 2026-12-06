"""Camera-specific preview and manual correspondence controls."""

MANUAL_CALIBRATION_HTML = """
        <section class="card" id="manual-calibration">
          <h2 data-i18n="adv_corr_title">Manuel 3D↔2D Karşılık Kalibrasyonu</h2>
          <div class="field">
            <label for="cal-camera" data-i18n="cal_cam_label">Kamera</label>
            <select id="cal-camera"></select>
          </div>
          <p class="card-sub" data-i18n="manual_tip"></p>
          <div class="canvas-wrap">
            <canvas id="manual-preview" width="1280" height="720"
                    aria-describedby="manual-preview-status"></canvas>
          </div>
          <p class="card-sub" id="manual-preview-status"></p>
          <div id="manual-points"></div>
          <div class="row">
            <button type="button" class="btn btn-ghost" id="manual-add" data-i18n="manual_add"></button>
            <button type="button" class="btn btn-primary" id="btn-calibrate"
                    data-i18n="manual_save"></button>
          </div>
          <p class="card-sub" id="manual-count"></p>
          <div id="cal-msg" class="msg" role="status"></div>
        </section>
"""

MANUAL_CALIBRATION_CSS = """
    #manual-points { display: grid; gap: 8px; }
    .manual-point {
      display: grid; grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 8px; margin: 0; padding: 8px; min-inline-size: 0;
      border: 1px solid var(--border); border-radius: 8px;
    }
    .manual-point label { display: grid; gap: 4px; min-width: 0; }
    .manual-point input[type=number] { width: 100%; min-width: 0; }
    .manual-point legend { padding-inline: 4px; }
    .manual-point legend button { padding: 3px 6px; }
    .manual-axes { color: var(--muted); font-size: 12px; }
    #manual-preview { display: block; width: 100%; height: auto; }
    #manual-preview[data-ready=true] { cursor: crosshair; }
    @media (max-width: 560px) { .manual-point { grid-template-columns: repeat(3,minmax(0,1fr)); } }
"""

MANUAL_CALIBRATION_SCRIPT = r"""
    Object.assign(I18N.tr, {
      manual_tip: "Her satıra ölçtüğünüz bir oda noktasını (metre) ve görüntüdeki karşılığını (piksel) girin. Aynı düzlemde en az 4, farklı düzlemlerde en az 6 nokta gerekir.",
      manual_preview_ready: "Görüntüye tıklayarak seçili satırın U ve V değerlerini doldurun.",
      manual_preview_wait: "Bu kameradan görüntü bekleniyor. Ölçtüğünüz U ve V değerlerini elle girebilirsiniz.",
      floor_preview_wait: "Seçili kameranın görüntüsü gelince zemin köşelerini işaretleyin.",
      manual_add: "Nokta Ekle",
      manual_remove: "Sil",
      manual_point: "Nokta",
      manual_save: "Kalibre Et ve Kaydet",
      manual_missing: "Eksik veya geçersiz değer",
      manual_count: "Tam nokta sayısı",
      manual_need: "En az 4 tam nokta girin.",
      manual_camera: "Kalibre edeceğiniz kamerayı seçin.",
    });
    Object.assign(I18N.en, {
      manual_tip: "Enter a measured room point (metres) and its corresponding image pixel on each row. Use at least 4 coplanar points or 6 non-coplanar points.",
      manual_preview_ready: "Click the image to fill U and V for the selected row.",
      manual_preview_wait: "Waiting for this camera. You can enter measured U and V values directly.",
      floor_preview_wait: "Wait for the selected camera’s preview before marking corners.",
      manual_add: "Add Point",
      manual_remove: "Remove",
      manual_point: "Point",
      manual_save: "Calibrate and Save",
      manual_missing: "Missing or invalid value",
      manual_count: "Complete points",
      manual_need: "Enter at least 4 complete points.",
      manual_camera: "Select the camera to calibrate.",
    });

    function makeCameraPreview(select, onFrame) {
      let selected = "";
      let pending = null;
      return function (reset = false) {
        const cameraId = select.value;
        if (reset || selected !== cameraId) {
          selected = cameraId;
          pending = null;
          onFrame(null, cameraId);
        }
        if (!cameraId || pending) return;
        const image = new Image();
        pending = image;
        function finish(frame) {
          if (pending !== image) return;
          pending = null;
          if (select.value === cameraId) onFrame(frame, cameraId);
        }
        image.onload = () => finish(image.naturalWidth > 0 ? image : null);
        image.onerror = () => finish(null);
        image.src = "/api/preview/" + encodeURIComponent(cameraId) + ".jpg?t=" + Date.now();
      };
    }

    const manualAxes = ["X (m)", "Y (m)", "Z (m)", "U (px)", "V (px)"];
    const manualDrafts = new Map();
    let manualCamera = "";
    let manualFrame = null;
    let manualBusy = false;
    const blankManualPoint = () => Array(5).fill("");
    const activeManualDraft = () => manualDrafts.get(manualCamera);
    const coordinateEntered = (value) => value.trim() !== "" && Number.isFinite(Number(value));

    function syncManualCamera() {
      const cameraId = $("cal-camera").value;
      if (cameraId === manualCamera) return;
      manualCamera = cameraId;
      manualFrame = null;
      if (cameraId && !manualDrafts.has(cameraId)) {
        manualDrafts.set(cameraId, { points: Array.from({length: 4}, blankManualPoint), selected: 0 });
      }
      setMsg("cal-msg", "");
      renderManualRows();
      drawManualPreview();
    }

    function updateManualCount() {
      const draft = activeManualDraft();
      const count = draft ? draft.points.filter((point) => point.every(coordinateEntered)).length : 0;
      $("manual-count").textContent = t("manual_count") + " · " + count;
      $("manual-add").disabled = !draft || manualBusy;
      $("btn-calibrate").disabled = !draft || manualBusy;
    }

    function renderManualRows() {
      const list = $("manual-points");
      list.replaceChildren();
      const draft = activeManualDraft();
      draft?.points.forEach((point, index) => {
        const row = document.createElement("fieldset");
        row.className = "manual-point";
        const label = document.createElement("legend");
        const pick = document.createElement("input");
        pick.type = "radio";
        pick.name = "manual-point-selection";
        pick.checked = draft.selected === index;
        pick.setAttribute("aria-label", t("manual_point") + " " + (index + 1));
        pick.addEventListener("change", () => { draft.selected = index; });
        const remove = document.createElement("button");
        remove.type = "button";
        remove.className = "btn btn-ghost";
        remove.textContent = t("manual_remove");
        remove.addEventListener("click", () => {
          draft.points.splice(index, 1);
          draft.selected = Math.max(0, Math.min(draft.selected, draft.points.length - 1));
          renderManualRows();
          drawManualPreview();
        });
        label.append(pick, " " + t("manual_point") + " " + (index + 1) + " ", remove);
        row.append(label);
        point.forEach((value, axis) => {
          const input = document.createElement("input");
          input.type = "number";
          input.step = "any";
          if (axis >= 3) input.min = "0";
          input.value = value;
          input.addEventListener("focus", () => { pick.checked = true; draft.selected = index; });
          input.addEventListener("input", () => {
            point[axis] = input.value;
            updateManualCount();
            drawManualPreview();
          });
          const field = document.createElement("label");
          field.className = "manual-axes";
          field.append(manualAxes[axis], input);
          row.append(field);
        });
        list.append(row);
      });
      updateManualCount();
    }

    function drawManualPreview() {
      const canvas = $("manual-preview");
      const ctx = canvas.getContext("2d");
      const resolution = getCameraResolution(manualCamera);
      canvas.width = resolution.width;
      canvas.height = resolution.height;
      canvas.dataset.ready = Boolean(manualFrame);
      $("manual-preview-status").textContent = t(manualFrame ? "manual_preview_ready" : "manual_preview_wait");
      if (!manualFrame) return;
      ctx.drawImage(manualFrame, 0, 0, canvas.width, canvas.height);
      activeManualDraft()?.points.forEach((point, index) => {
        const [u, v] = point.slice(3);
        if (![u, v].every(coordinateEntered)) return;
        ctx.beginPath();
        ctx.arc(Number(u), Number(v), 8, 0, 2 * Math.PI);
        ctx.fillStyle = "#a7f3d0";
        ctx.fill();
        ctx.font = "24px sans-serif";
        ctx.fillText(String(index + 1), Number(u) + 10, Number(v) - 4);
      });
    }

    const loadManualPreview = makeCameraPreview($("cal-camera"), (image) => {
      manualFrame = image;
      drawManualPreview();
    });
    function pollManualPreview(reset = false) {
      syncManualCamera();
      if (state.activeTab === "advanced") loadManualPreview(reset);
    }
    $("cal-camera").addEventListener("change", () => pollManualPreview(true));
    $("manual-preview").addEventListener("click", (event) => {
      const draft = activeManualDraft();
      if (!manualFrame || !draft?.points.length || manualBusy) return;
      const canvas = event.currentTarget;
      const row = $("manual-points").children[draft.selected];
      const inputs = row.querySelectorAll("input[type=number]");
      const point = draft.points[draft.selected];
      const [u, v] = canvasCoords(event, canvas);
      point[3] = inputs[3].value = String(u);
      point[4] = inputs[4].value = String(v);
      updateManualCount();
      drawManualPreview();
    });
    $("manual-add").addEventListener("click", () => {
      const draft = activeManualDraft();
      draft.points.push(blankManualPoint());
      draft.selected = draft.points.length - 1;
      renderManualRows();
      $("manual-points").lastElementChild.querySelector("input[type=number]").focus();
    });

    $("btn-calibrate").addEventListener("click", async () => {
      const camera = manualCamera;
      const draft = activeManualDraft();
      if (!draft) return setMsg("cal-msg", t("manual_camera"), true);
      if (manualBusy) return;
      const points = [];
      for (const [index, point] of draft.points.entries()) {
        const inputs = $("manual-points").children[index].querySelectorAll("input[type=number]");
        if (!point.some((value, axis) => value || inputs[axis].validity.badInput)) continue;
        const invalid = point.findIndex((value, axis) =>
          !coordinateEntered(value) || !inputs[axis].validity.valid);
        if (invalid >= 0) {
          inputs[invalid].focus();
          setMsg("cal-msg", t("manual_missing") + " · " + t("manual_point") + " " +
            (index + 1) + " · " + manualAxes[invalid], true);
          return;
        }
        points.push(point.map(Number));
      }
      if (points.length < 4) return setMsg("cal-msg", t("manual_need"), true);
      manualBusy = true;
      updateManualCount();
      try {
        const res = await apiJson("/api/calibrate/correspondences", "POST", {
          camera_id: camera,
          points_room_3d: points.map((point) => point.slice(0, 3)),
          pixels_2d: points.map((point) => point.slice(3)),
        });
        if (manualCamera === camera) {
          setMsg("cal-msg", res.camera_id + " · " + t("cal_saved_ok") + " · RMSE " +
            res.rmse_px.toFixed(3) + " px");
        }
        await refreshStatus();
        await loadRigJson();
      } catch (error) {
        if (manualCamera === camera) setMsg("cal-msg", error.message, true);
      } finally {
        manualBusy = false;
        updateManualCount();
      }
    });
"""

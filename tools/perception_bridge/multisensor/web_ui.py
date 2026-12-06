"""Cross-platform stdlib web UI and HTTP API for multi-sensor room rigs."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import math
from pathlib import Path
import re
import threading
from typing import Any, Callable
from urllib.parse import unquote, urlparse

from .calibration_rig import calibrate_camera_from_correspondences
from .calibration_panel import (
    MANUAL_CALIBRATION_CSS,
    MANUAL_CALIBRATION_HTML,
    MANUAL_CALIBRATION_SCRIPT,
)
from .net_transport import (
    PerceptionServer,
    _stream_config_from_dict,
    _stream_config_to_dict,
)
from .live_camera_views import CAMERA_VIEWS_CSS, CAMERA_VIEWS_HTML, CAMERA_VIEWS_SCRIPT
from .live_tracking_panel import LIVE_TRACKING_CSS, LIVE_TRACKING_HTML, LIVE_TRACKING_SCRIPT
from .node_manager import scan_cameras
from .privacy import (
    PRIVACY_POLICY,
    is_private_or_loopback_host,
    require_private_host,
)
from .rig_schema import CameraRigEntry, RoomBounds, RoomRig
from .sensor_adapter import StreamConfig
from .setup_panel import CAMERA_STEPS, RELAY_STEPS, SETUP_CSS, SETUP_HEADER, SETUP_SCRIPT
from .camera_profile_panel import CAMERA_PROFILE_FIELDS, CAMERA_PROFILE_SCRIPT

_MAX_REQUEST_BODY_BYTES = 16 * 1024 * 1024
_PREVIEW_PATH_RE = re.compile(r"^/api/preview/([^/]+)\.jpg$")
_LIVE_CAMERA_PATH_RE = re.compile(r"^/api/live/camera/([^/]+)$")
_BACKEND_MODULES = ("cv2", "mediapipe", "pyrealsense2", "pyorbbecsdk", "numpy")


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _probe_backends() -> dict[str, bool]:
    """Probe optional perception/sensor backend availability without importing them."""
    try:
        from .backends import probe_available_backends

        result = probe_available_backends()
        if isinstance(result, dict):
            return {str(k): bool(v) for k, v in result.items()}
    except Exception:
        pass

    status: dict[str, bool] = {}
    for name in _BACKEND_MODULES:
        try:
            status[name] = importlib.util.find_spec(name) is not None
        except Exception:
            status[name] = False
    return status


class _ThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


_INDEX_HTML = """<!doctype html>
<html lang="tr">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>RayTrophi Perception</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #070b14;
      --bg-grad-a: rgba(56, 189, 248, 0.12);
      --bg-grad-b: rgba(52, 211, 153, 0.09);
      --glass: rgba(15, 23, 38, 0.76);
      --glass-strong: rgba(11, 17, 29, 0.9);
      --glass-soft: rgba(255, 255, 255, 0.03);
      --border: rgba(148, 163, 184, 0.16);
      --border-strong: rgba(148, 163, 184, 0.28);
      --text: #eef3fb;
      --muted: #8fa3bf;
      --accent: #38bdf8;
      --accent-hover: #0ea5e9;
      --mint: #34d399;
      --mint-dim: rgba(52, 211, 153, 0.15);
      --ok: #22c55e;
      --warn: #f59e0b;
      --err: #f43f5e;
      --shadow: 0 18px 42px rgba(2, 6, 17, 0.48);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      padding: 20px 18px 36px;
      background:
        radial-gradient(900px 480px at 10% -10%, var(--bg-grad-a), transparent 60%),
        radial-gradient(820px 440px at 92% 0%, var(--bg-grad-b), transparent 58%),
        var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      font-size: 14px;
      line-height: 1.45;
    }
    .shell {
      max-width: 1180px;
      margin: 0 auto;
      display: grid;
      gap: 16px;
    }
    .topbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 14px 18px;
      background: var(--glass);
      backdrop-filter: blur(14px);
      -webkit-backdrop-filter: blur(14px);
      border: 1px solid var(--border);
      border-radius: 16px;
      box-shadow: var(--shadow);
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .brand-mark {
      width: 36px;
      height: 36px;
      border-radius: 11px;
      display: grid;
      place-items: center;
      background: linear-gradient(135deg, rgba(56, 189, 248, 0.25), rgba(52, 211, 153, 0.22));
      border: 1px solid rgba(56, 189, 248, 0.4);
      color: #bae6fd;
      font-weight: 800;
      font-size: 14px;
      letter-spacing: 0.04em;
    }
    .brand h1 {
      margin: 0;
      font-size: 17px;
      font-weight: 700;
      letter-spacing: -0.01em;
    }
    .brand-sub {
      color: var(--muted);
      font-size: 12px;
      margin-top: 1px;
    }
    .topbar-right {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 5px 11px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 500;
      background: var(--glass-strong);
      border: 1px solid var(--border);
      color: var(--text);
      white-space: nowrap;
    }
    .pill.ok {
      border-color: rgba(52, 211, 153, 0.4);
      background: rgba(16, 185, 129, 0.12);
      color: #a7f3d0;
    }
    .pill.warn {
      border-color: rgba(245, 158, 11, 0.45);
      background: rgba(245, 158, 11, 0.12);
      color: #fde68a;
    }
    .pill.accent {
      border-color: rgba(56, 189, 248, 0.4);
      background: rgba(56, 189, 248, 0.12);
      color: #bae6fd;
    }
    .pill.off {
      color: var(--muted);
    }
    .dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: currentColor;
      flex: 0 0 auto;
    }
    .lang-switch {
      display: inline-flex;
      padding: 3px;
      border-radius: 999px;
      background: var(--glass-strong);
      border: 1px solid var(--border);
      gap: 2px;
    }
    .lang-btn {
      border: none;
      background: transparent;
      color: var(--muted);
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 700;
      cursor: pointer;
      transition: 0.15s ease;
    }
    .lang-btn.active {
      background: var(--accent);
      color: #04131f;
    }
    .offline-banner {
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 12px 16px;
      border-radius: 14px;
      border: 1px solid rgba(245, 158, 11, 0.45);
      background: linear-gradient(90deg, rgba(245, 158, 11, 0.16), rgba(245, 158, 11, 0.07));
      color: #fde68a;
      font-size: 13px;
      font-weight: 500;
    }
    .offline-banner[hidden] { display: none; }
    .tabs-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
    }
    .tabs {
      display: inline-flex;
      padding: 4px;
      border-radius: 12px;
      background: var(--glass);
      border: 1px solid var(--border);
      gap: 4px;
    }
    .tab-btn {
      border: none;
      background: transparent;
      color: var(--muted);
      padding: 8px 16px;
      border-radius: 9px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      transition: 0.16s ease;
    }
    .tab-btn:hover { color: var(--text); }
    .tab-btn.active {
      background: rgba(56, 189, 248, 0.18);
      color: #e0f2fe;
      box-shadow: inset 0 0 0 1px rgba(56, 189, 248, 0.38);
    }
    .tab-panel { display: none; }
    .tab-panel.active { display: grid; gap: 16px; }
    .grid-2 {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
      gap: 16px;
      align-items: start;
    }
    .cal-layout {
      display: grid;
      grid-template-columns: minmax(0, 1.55fr) minmax(290px, 1fr);
      gap: 16px;
      align-items: start;
    }
    @media (max-width: 900px) {
      .cal-layout { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--glass);
      backdrop-filter: blur(14px);
      -webkit-backdrop-filter: blur(14px);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 18px 20px;
      box-shadow: var(--shadow);
      display: grid;
      gap: 14px;
    }
    .card-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
    }
    .card-head h2 {
      margin: 0;
      font-size: 15px;
      font-weight: 700;
      letter-spacing: -0.01em;
    }
    .card-sub {
      color: var(--muted);
      font-size: 12px;
      margin-top: 2px;
    }
    .segmented {
      display: grid;
      grid-auto-flow: column;
      grid-auto-columns: 1fr;
      gap: 4px;
      padding: 4px;
      border-radius: 11px;
      background: var(--glass-strong);
      border: 1px solid var(--border);
    }
    .seg-btn {
      border: none;
      background: transparent;
      color: var(--muted);
      padding: 8px 10px;
      border-radius: 8px;
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
      transition: 0.15s ease;
      text-align: center;
    }
    .seg-btn:hover { color: var(--text); }
    .seg-btn.active {
      background: rgba(56, 189, 248, 0.2);
      color: #e0f2fe;
      box-shadow: inset 0 0 0 1px rgba(56, 189, 248, 0.42);
    }
    .rep-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
    }
    .rep-pill {
      border: 1px solid var(--border);
      background: var(--glass-strong);
      color: var(--muted);
      padding: 9px 11px;
      border-radius: 10px;
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
      text-align: left;
      transition: 0.15s ease;
    }
    .rep-pill:hover {
      border-color: var(--border-strong);
      color: var(--text);
    }
    .rep-pill.active {
      background: rgba(52, 211, 153, 0.15);
      border-color: rgba(52, 211, 153, 0.52);
      color: #d1fae5;
    }
    .btn {
      border: none;
      border-radius: 10px;
      padding: 9px 14px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      transition: 0.15s ease;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
    }
    .btn-primary {
      background: linear-gradient(135deg, #38bdf8, #0ea5e9);
      color: #04131f;
    }
    .btn-primary:hover { filter: brightness(1.08); }
    .btn-mint {
      background: linear-gradient(135deg, #34d399, #10b981);
      color: #032217;
    }
    .btn-mint:hover { filter: brightness(1.06); }
    .btn-danger {
      background: linear-gradient(135deg, #fb7185, #e11d48);
      color: #fff;
    }
    .btn-danger:hover { filter: brightness(1.08); }
    .btn-ghost {
      background: var(--glass-strong);
      color: var(--text);
      border: 1px solid var(--border);
    }
    .btn-ghost:hover { border-color: var(--accent); }
    .btn-lg {
      width: 100%;
      padding: 12px 16px;
      font-size: 14px;
      font-weight: 700;
      border-radius: 12px;
    }
    .btn:disabled {
      opacity: 0.45;
      cursor: not-allowed;
    }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 8px;
    }
    @media (max-width: 560px) {
      .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .kpi {
      background: var(--glass-strong);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 8px 10px;
    }
    .kpi-label {
      font-size: 11px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    .kpi-val {
      font-size: 14px;
      font-weight: 700;
      margin-top: 2px;
      color: var(--text);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .field { display: grid; gap: 5px; }
    .field label {
      font-size: 12px;
      color: var(--muted);
      font-weight: 500;
    }
    .row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    input[type="text"], input[type="number"], select, textarea {
      width: 100%;
      background: var(--glass-strong);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 9px;
      padding: 8px 11px;
      font-size: 13px;
      font-family: inherit;
      outline: none;
    }
    input:focus, select:focus, textarea:focus {
      border-color: var(--accent);
    }
    textarea {
      min-height: 108px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12px;
      resize: vertical;
    }
    .live-box {
      padding: 12px;
      border-radius: 12px;
      background: var(--glass-soft);
      border: 1px solid var(--border);
      display: grid;
      gap: 10px;
    }
    .live-box[hidden], .conditional[hidden] { display: none; }
    .msg {
      font-size: 12.5px;
      min-height: 18px;
      color: var(--muted);
    }
    .msg.ok { color: var(--mint); }
    .msg.err { color: #fda4af; }
    .mono {
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12px;
    }
    .canvas-wrap {
      position: relative;
      border-radius: 12px;
      overflow: hidden;
      border: 1px solid var(--border-strong);
      background: #050912;
    }
    #cal-canvas {
      display: block;
      width: 100%;
      max-width: 100%;
      height: auto;
      cursor: crosshair;
      touch-action: none;
    }
    .corner-chips {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 6px;
    }
    .corner-chip {
      padding: 7px 9px;
      border-radius: 9px;
      background: var(--glass-strong);
      border: 1px solid var(--border);
      font-size: 12px;
      display: flex;
      justify-content: space-between;
      gap: 6px;
    }
    .corner-chip.done {
      border-color: rgba(52, 211, 153, 0.45);
      background: rgba(52, 211, 153, 0.09);
    }
    .cal-result {
      padding: 10px 12px;
      border-radius: 10px;
      background: rgba(52, 211, 153, 0.1);
      border: 1px solid rgba(52, 211, 153, 0.35);
      font-size: 12.5px;
      display: grid;
      gap: 4px;
    }
    .cal-result[hidden] { display: none; }
    table { width: 100%; border-collapse: collapse; }
    th, td {
      text-align: left;
      padding: 9px 8px;
      border-bottom: 1px solid var(--border);
      vertical-align: middle;
      font-size: 13px;
    }
    th {
      color: var(--muted);
      font-size: 11.5px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
  <!-- SETUP_CSS -->
  <!-- MANUAL_CALIBRATION_CSS -->
  <!-- LIVE_TRACKING_CSS -->
  <!-- LIVE_CAMERA_VIEWS_CSS -->
  </style>
</head>
<body>
  <div class="shell">
    <header class="topbar">
      <div class="brand">
        <div class="brand-mark">RT</div>
        <div>
          <h1>RayTrophi Perception</h1>
          <div class="brand-sub" id="subtitle">...</div>
        </div>
      </div>
      <div class="topbar-right">
        <span class="pill off" id="conn-pill">
          <span class="dot"></span>
          <span id="conn-pill-text">Bağlanıyor...</span>
        </span>
        <span class="pill ok" id="privacy-pill" title="Yalnız Yerel Ağ (LAN) · Local LAN Only">
          <span class="dot"></span>
          <span id="privacy-pill-text">Yalnız Yerel Ağ (LAN) · Kayıt Kapalı</span>
        </span>
        <div class="lang-switch" role="group" aria-label="Language">
          <button type="button" class="lang-btn active" id="btn-lang-tr">TR</button>
          <button type="button" class="lang-btn" id="btn-lang-en">EN</button>
        </div>
      </div>
    </header>

    <div class="offline-banner" id="offline-banner" hidden>
      <span>&#9888;</span>
      <span id="offline-banner-text">Arka plan servisi kapalı — Kontrol Paneli kısayolunu çalıştırın veya yeniden bağlanmasını bekleyin.</span>
    </div>

    <div class="tabs-bar">
      <nav class="tabs" role="tablist">
        <button type="button" class="tab-btn active" id="tab-control-btn" data-tab="control" data-i18n="tab_control">Kontrol</button>
        <button type="button" class="tab-btn" id="tab-calibration-btn" data-tab="calibration" data-i18n="tab_calibration">Kalibrasyon</button>
        <button type="button" class="tab-btn" id="tab-live-btn" data-tab="live" data-i18n="tab_live" aria-controls="tab-live" hidden>Canlı Takip</button>
        <button type="button" class="tab-btn" id="tab-advanced-btn" data-tab="advanced" data-i18n="tab_advanced">Gelişmiş</button>
      </nav>
      <div class="row">
        <label class="row" style="font-size:12px; color:var(--muted); cursor:pointer;">
          <input type="checkbox" id="auto-refresh" checked />
          <span data-i18n="auto_refresh">Oto-yenile (2sn)</span>
        </label>
        <button type="button" class="btn btn-ghost" id="btn-refresh" data-i18n="refresh">Yenile</button>
      </div>
    </div>

    <!-- TAB 1: CONTROL -->
    <section class="tab-panel active" id="tab-control">
      <!-- SETUP_HEADER -->
      <div class="grid-2" id="setup-grid">
        <div class="card" id="setup-server">
          <div class="card-head">
            <div>
              <h2 data-i18n="srv_title">Algılama Sunucusu</h2>
              <div class="card-sub" data-i18n="srv_sub">Kamera veya sentetik çok-kişili takip akışı</div>
            </div>
            <span class="pill off" id="srv-state-pill">
              <span class="dot"></span>
              <span id="srv-state-text">Durdu</span>
            </span>
          </div>

          <div class="field">
            <label data-i18n="srv_source_mode">Çalışma Modu</label>
            <div class="segmented" id="mode-switch">
              <button type="button" class="seg-btn active" data-mode="synthetic" data-i18n="mode_synthetic">Kamerasız Test (4 Çocuk)</button>
              <button type="button" class="seg-btn" data-mode="live" data-i18n="mode_live">Gerçek Kameralar</button>
            </div>
          </div>

          <div class="live-box" id="live-cam-panel" hidden>
            <div class="field">
              <label for="live-camera-count" data-i18n="setup_camera_count">Bağlı kamera sayısı</label>
              <input id="live-camera-count" type="number" value="1" min="1" max="4" step="1" required />
            </div>
            <div class="field">
              <label for="device-select" data-i18n="detected_cams">Algılanan Kameralar</label>
              <div class="row" style="flex-wrap:nowrap;">
                <select id="device-select" style="flex:1;"></select>
                <button type="button" class="btn btn-ghost" id="btn-scan-devices" data-i18n="scan_btn">Tara</button>
              </div>
            </div>
            <div class="row">
              <div class="field" style="flex:1; min-width:110px;">
                <label for="node-driver" data-i18n="driver_label">Sürücü</label>
                <input type="text" id="node-driver" value="opencv" />
              </div>
              <div class="field" style="flex:1; min-width:110px;">
                <label for="node-sources" data-i18n="source_label">Kaynak</label>
                <input type="text" id="node-sources" value="0" />
              </div>
            </div>
            <p class="card-sub" data-i18n="setup_source_hint"></p>
            <!-- CAMERA_PROFILE_FIELDS -->
          </div>

          <button type="button" class="btn btn-primary btn-lg" id="btn-node-toggle" data-i18n="srv_start">Sunucuyu Başlat</button>
          <!-- CAMERA_STEPS -->
          <p class="card-sub setup-path" id="setup-rig-path"></p>

          <div class="kpi-grid">
            <div class="kpi">
              <div class="kpi-label" data-i18n="kpi_status">Durum</div>
              <div class="kpi-val" id="kpi-srv-status">-</div>
            </div>
            <div class="kpi">
              <div class="kpi-label" data-i18n="kpi_cameras">Kamera</div>
              <div class="kpi-val" id="kpi-srv-cams">-</div>
            </div>
            <div class="kpi">
              <div class="kpi-label" data-i18n="kpi_persons">Kişi</div>
              <div class="kpi-val" id="kpi-srv-persons">-</div>
            </div>
            <div class="kpi">
              <div class="kpi-label" data-i18n="kpi_port">Port</div>
              <div class="kpi-val mono" id="kpi-srv-port">-</div>
            </div>
          </div>

          <div id="node-msg" class="msg" role="status"></div>
        </div>

        <div class="card" id="setup-relay">
          <div class="card-head">
            <div>
              <h2 data-i18n="relay_title">Player Köprüsü</h2>
              <div class="card-sub" data-i18n="relay_sub">Algılama verilerini RayTrophi Player'a aktar</div>
            </div>
            <span class="pill off" id="relay-state-pill">
              <span class="dot"></span>
              <span id="relay-state-text">Bağlı Değil</span>
            </span>
          </div>

          <div class="row">
            <div class="field conditional" id="relay-host-wrap" hidden>
              <label for="relay-server-host" data-i18n="relay_ip_label">Sunucu LAN IP Adresi</label>
              <input type="text" id="relay-server-host" placeholder="192.168.1.50" />
            </div>
            <div class="field" id="setup-ip-port" hidden>
              <label for="relay-server-port" data-i18n="kpi_port">Port</label>
              <input type="number" id="relay-server-port" value="9700" min="1" max="65535" step="1" />
            </div>
          </div>

          <div class="field">
            <label data-i18n="rep_label">Görünüm Modu (Representation)</label>
            <div class="rep-grid" id="rep-pills">
              <button type="button" class="rep-pill active" data-rep="card" data-i18n="rep_card">Kamera Kartı (card)</button>
              <button type="button" class="rep-pill" data-rep="avatar" data-i18n="rep_avatar">3B Avatar (avatar)</button>
              <button type="button" class="rep-pill" data-rep="proxy_only" data-i18n="rep_proxy">Fizik Proxy (proxy_only)</button>
              <button type="button" class="rep-pill" data-rep="hybrid" data-i18n="rep_hybrid">Karma (hybrid)</button>
            </div>
          </div>
          <p class="card-sub" id="setup-rep-hint" data-i18n="setup_stream_options" hidden></p>

          <button type="button" class="btn btn-mint btn-lg" id="btn-relay-toggle" data-i18n="relay_connect">Player'a Bağla</button>
          <!-- RELAY_STEPS -->

          <div class="kpi-grid" style="grid-template-columns: repeat(3, minmax(0, 1fr));">
            <div class="kpi">
              <div class="kpi-label" data-i18n="kpi_poses">Pozlar</div>
              <div class="kpi-val mono" id="kpi-relay-poses">0</div>
            </div>
            <div class="kpi">
              <div class="kpi-label" data-i18n="kpi_cards">Kartlar</div>
              <div class="kpi-val mono" id="kpi-relay-cards">0</div>
            </div>
            <div class="kpi">
              <div class="kpi-label" data-i18n="kpi_target">Hedef</div>
              <div class="kpi-val mono" id="kpi-relay-target">-</div>
            </div>
          </div>

          <div id="relay-msg" class="msg" role="status"></div>
        </div>
      </div>
    </section>

    <!-- TAB 2: CALIBRATION -->
    <section class="tab-panel" id="tab-calibration">
      <div class="card">
        <div class="row" style="justify-content:space-between;">
          <div class="row" style="flex:1; min-width:240px;">
            <div class="field" style="min-width:190px; flex:1; max-width:280px;">
              <label for="cal-floor-cam" data-i18n="cal_cam_label">Kalibre Edilecek Kamera</label>
              <select id="cal-floor-cam"></select>
            </div>
            <button type="button" class="btn btn-ghost" id="btn-floor-hero" style="margin-top:18px;" data-i18n="set_hero_btn">Hero Kamera Olarak Seç</button>
            <span class="pill accent" id="cal-hero-badge" style="margin-top:18px;" hidden>HERO</span>
          </div>
          <span class="pill accent" id="cal-step-pill">1. Ön Sol</span>
        </div>

        <div class="cal-layout">
          <div class="canvas-wrap">
            <canvas id="cal-canvas" width="1280" height="720" tabindex="0"
                    aria-describedby="cal-guide-text cal-key-text"></canvas>
          </div>

          <div style="display:grid; gap:12px;">
            <div class="card-sub" id="cal-guide-text" style="font-size:13px; color:var(--text);">
              Görüntü üzerinde sırasıyla 4 zemin köşesine tıklayın.
            </div>
            <div class="card-sub" id="cal-key-text" data-i18n="setup_cal_keys"></div>
            <div class="card-sub" id="floor-preview-status" role="status"></div>

            <div class="corner-chips" id="corner-chips"></div>

            <div class="row">
              <div class="field" style="flex:1; min-width:110px;">
                <label for="cal-width" data-i18n="floor_width_m">Oda Genişliği (m)</label>
                <input type="number" id="cal-width" value="4.0" min="0.2" max="100" step="0.1" />
              </div>
              <div class="field" style="flex:1; min-width:110px;">
                <label for="cal-depth" data-i18n="floor_depth_m">Oda Derinliği (m)</label>
                <input type="number" id="cal-depth" value="3.0" min="0.2" max="100" step="0.1" />
              </div>
            </div>

            <div class="row">
              <button type="button" class="btn btn-ghost" id="btn-floor-reset" style="flex:1;" data-i18n="reset_corners">Köşeleri Sıfırla</button>
              <button type="button" class="btn btn-mint" id="btn-floor-save" style="flex:1.4;" data-i18n="calibrate_save">Kalibre Et ve Kaydet</button>
            </div>

            <div class="cal-result" id="cal-floor-result" hidden></div>
            <div id="cal-floor-msg" class="msg"></div>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 3: ADVANCED -->
    <!-- LIVE_TRACKING_HTML -->
    <section class="tab-panel" id="tab-advanced">
      <div class="grid-2">
        <div class="card">
          <div class="card-head">
            <h2 data-i18n="adv_streams_title">Akış Ayarları</h2>
          </div>
          <div class="row" style="gap:18px;">
            <label class="row" style="cursor:pointer;"><input type="checkbox" id="stream-skeleton" /> want_skeleton</label>
            <label class="row" style="cursor:pointer;"><input type="checkbox" id="stream-card" /> want_card</label>
          </div>
          <div class="row">
            <div class="field" style="flex:1; min-width:120px;">
              <label for="stream-max-side">card_max_side</label>
              <input type="number" id="stream-max-side" min="1" step="1" />
            </div>
            <div class="field" style="flex:1; min-width:120px;">
              <label for="stream-fps">card_fps</label>
              <input type="number" id="stream-fps" min="1" step="1" />
            </div>
          </div>
          <button type="button" class="btn btn-primary" id="btn-streams" data-i18n="apply_streams">Akışları Uygula</button>
          <div id="streams-msg" class="msg"></div>
        </div>

        <div class="card">
          <div class="card-head">
            <h2 data-i18n="adv_backends_title">Topoloji &amp; Arka Uçlar</h2>
          </div>
          <div class="row" id="topology-badges"></div>
          <div class="row" id="backend-badges"></div>
          <div id="extra-status" class="card-sub mono"></div>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <h2 data-i18n="adv_cameras_title">Kamera Özeti</h2>
        </div>
        <div style="overflow-x:auto;">
          <table>
            <thead>
              <tr>
                <th>Camera ID</th>
                <th data-i18n="th_kind">Tür</th>
                <th data-i18n="th_status">Durum</th>
                <th data-i18n="th_rot">Döndürme</th>
                <th data-i18n="th_center">Merkez (m)</th>
                <th>Hero</th>
              </tr>
            </thead>
            <tbody id="camera-tbody"></tbody>
          </table>
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <div class="card-head">
            <h2>RoomRig JSON (room_rig.v1.json)</h2>
          </div>
          <div class="field">
            <textarea id="rig-json" style="min-height:220px;"></textarea>
          </div>
          <div class="row">
            <button type="button" class="btn btn-ghost" id="btn-rig-load" data-i18n="load_json">JSON Yükle</button>
            <button type="button" class="btn btn-primary" id="btn-rig-save" data-i18n="save_json">JSON Kaydet</button>
          </div>
          <div id="rig-msg" class="msg"></div>
        </div>

        <!-- MANUAL_CALIBRATION_HTML -->
      </div>
    </section>
  </div>

  <script>
    const $ = (id) => document.getElementById(id);

    const I18N = {
      tr: {
        privacy_pill: "Yalnız Yerel Ağ (LAN) · Kayıt Kapalı",
        offline_banner: "Arka plan servisi kapalı — Kontrol Paneli kısayolunu çalıştırın veya yeniden bağlanmasını bekleyin.",
        conn_online: "Panel açık",
        conn_offline: "Çevrimdışı",
        conn_active: "Kamera sunucusu açık",
        tab_control: "Kontrol",
        tab_calibration: "Kalibrasyon",
        tab_advanced: "Gelişmiş",
        auto_refresh: "Oto-yenile (2sn)",
        refresh: "Yenile",
        srv_title: "Algılama Sunucusu",
        srv_sub: "Kamera veya sentetik çok-kişili takip akışı",
        srv_source_mode: "Çalışma Modu",
        mode_synthetic: "Kamerasız Test (4 Çocuk)",
        mode_live: "Gerçek Kameralar",
        detected_cams: "Algılanan Kameralar",
        scan_btn: "Tara",
        driver_label: "Sürücü",
        source_label: "Kaynak",
        host_label: "Ağ Erişimi (Host)",
        srv_start: "Sunucuyu Başlat",
        srv_stop: "Sunucuyu Durdur",
        srv_running: "Çalışıyor",
        srv_stopped: "Durdu",
        srv_standalone: "Bağımsız",
        kpi_status: "Durum",
        kpi_cameras: "Kamera",
        kpi_persons: "Kişi",
        kpi_port: "Port",
        relay_title: "Player Köprüsü",
        relay_sub: "Algılama verilerini RayTrophi Player'a aktar",
        relay_target_mode: "Sunucu Konumu",
        target_local: "Aynı PC (127.0.0.1)",
        target_lan: "Ayrı PC (LAN IP)",
        relay_ip_label: "Sunucu LAN IP Adresi",
        rep_label: "Görünüm Modu (Representation)",
        rep_card: "Kamera Kartı (card)",
        rep_avatar: "3B Avatar (avatar)",
        rep_proxy: "Fizik Proxy (proxy_only)",
        rep_hybrid: "Karma (hybrid)",
        relay_connect: "Player'a Bağla",
        relay_disconnect: "Bağlantıyı Kes",
        relay_connected: "Bağlı",
        relay_disconnected: "Bağlı Değil",
        kpi_poses: "Pozlar",
        kpi_cards: "Kartlar",
        kpi_target: "Hedef",
        cal_cam_label: "Kalibre Edilecek Kamera",
        set_hero_btn: "Hero Kamera Olarak Seç",
        floor_width_m: "Oda Genişliği (m)",
        floor_depth_m: "Oda Derinliği (m)",
        reset_corners: "Köşeleri Sıfırla",
        calibrate_save: "Kalibre Et ve Kaydet",
        corners: ["1. Ön Sol", "2. Ön Sağ", "3. Arka Sağ", "4. Arka Sol"],
        cal_prompt_next: "Sıradaki köşeyi işaretleyin: ",
        cal_prompt_done: "4/4 köşe hazır — pinleri sürükleyebilir veya Kalibre Et ve Kaydet'e basabilirsiniz.",
        cal_need_4: "Lütfen önce 4 zemin köşesini işaretleyin.",
        cal_no_preview: "Canlı kamera görüntüsü yok — örnek zemin ızgarası",
        cal_saved_ok: "Zemin kalibrasyonu kaydedildi",
        adv_streams_title: "Akış Ayarları",
        apply_streams: "Akışları Uygula",
        adv_backends_title: "Topoloji & Arka Uçlar",
        adv_cameras_title: "Kamera Özeti",
        th_kind: "Tür",
        th_status: "Durum",
        th_rot: "Döndürme",
        th_center: "Merkez (m)",
        load_json: "JSON Yükle",
        save_json: "JSON Kaydet",
        adv_corr_title: "Manuel 3D↔2D Karşılık Kalibrasyonu",
        calibrate_btn: "Kalibre Et",
        enabled_yes: "Aktif",
        enabled_no: "Pasif",
        select_btn: "Seç",
      },
      en: {
        privacy_pill: "Local LAN Only · Recording Disabled",
        offline_banner: "Background service is offline — run the Control Panel shortcut or wait for it to reconnect.",
        conn_online: "Panel online",
        conn_offline: "Offline",
        conn_active: "Camera server online",
        tab_control: "Control",
        tab_calibration: "Calibration",
        tab_advanced: "Advanced",
        auto_refresh: "Auto-refresh (2s)",
        refresh: "Refresh",
        srv_title: "Perception Server",
        srv_sub: "Camera or synthetic multi-person tracking stream",
        srv_source_mode: "Operating Mode",
        mode_synthetic: "Cameraless Test (4 Children)",
        mode_live: "Real Cameras",
        detected_cams: "Detected Cameras",
        scan_btn: "Scan",
        driver_label: "Driver",
        source_label: "Source",
        host_label: "Network Binding (Host)",
        srv_start: "Start Server",
        srv_stop: "Stop Server",
        srv_running: "Running",
        srv_stopped: "Stopped",
        srv_standalone: "Standalone",
        kpi_status: "Status",
        kpi_cameras: "Cameras",
        kpi_persons: "Persons",
        kpi_port: "Port",
        relay_title: "Player Bridge",
        relay_sub: "Relay perception stream into RayTrophi Player",
        relay_target_mode: "Server Location",
        target_local: "Same PC (127.0.0.1)",
        target_lan: "Separate PC (LAN IP)",
        relay_ip_label: "Server LAN IP Address",
        rep_label: "Representation",
        rep_card: "Camera Card (card)",
        rep_avatar: "3D Avatar (avatar)",
        rep_proxy: "Physics Proxy (proxy_only)",
        rep_hybrid: "Hybrid (hybrid)",
        relay_connect: "Connect to Player",
        relay_disconnect: "Disconnect",
        relay_connected: "Connected",
        relay_disconnected: "Disconnected",
        kpi_poses: "Poses",
        kpi_cards: "Cards",
        kpi_target: "Target",
        cal_cam_label: "Camera to Calibrate",
        set_hero_btn: "Set as Hero Camera",
        floor_width_m: "Room Width (m)",
        floor_depth_m: "Room Depth (m)",
        reset_corners: "Reset Corners",
        calibrate_save: "Calibrate & Save",
        corners: ["1. Front Left", "2. Front Right", "3. Back Right", "4. Back Left"],
        cal_prompt_next: "Click corner on preview: ",
        cal_prompt_done: "4/4 corners ready — drag pins to fine-tune or click Calibrate & Save.",
        cal_need_4: "Please mark all 4 floor corners first.",
        cal_no_preview: "No live camera frame — reference grid",
        cal_saved_ok: "Floor calibration saved",
        adv_streams_title: "Stream Config",
        apply_streams: "Apply Streams",
        adv_backends_title: "Topology & Backends",
        adv_cameras_title: "Camera Summary",
        th_kind: "Kind",
        th_status: "Enabled",
        th_rot: "Rot",
        th_center: "Center (m)",
        load_json: "Load JSON",
        save_json: "Save Rig",
        adv_corr_title: "Manual 3D↔2D Correspondence Calibration",
        calibrate_btn: "Calibrate",
        enabled_yes: "Enabled",
        enabled_no: "Disabled",
        select_btn: "Select",
      },
    };

    const state = {
      lang: "tr",
      activeTab: "control",
      mode: "synthetic",
      representation: "card",
      streamsInitialized: false,
      nodeSyncedOnce: false,
      lastStatus: null,
      lastNodeStatus: null,
      lastRig: null,
      serviceOnline: true,
      devices: [],
      corners: [],
      draggingIdx: -1,
      hoverPt: null,
      previewImg: null,
      previewReady: false,
      previewCam: null,
    };

    try {
      const savedLang = localStorage.getItem("rt_perception_lang");
      if (savedLang === "tr" || savedLang === "en") {
        state.lang = savedLang;
      }
    } catch (_e) {}

    function t(key) {
      return (I18N[state.lang] && I18N[state.lang][key]) || I18N.tr[key] || key;
    }

    function esc(str) {
      return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function setMsg(id, text, isErr = false) {
      const el = $(id);
      if (!el) return;
      el.textContent = text || "";
      el.className = "msg" + (text ? (isErr ? " err" : " ok") : "");
    }

    async function apiJson(url, method = "GET", payload = null) {
      const opts = { method, headers: {} };
      if (payload !== null) {
        opts.headers["Content-Type"] = "application/json";
        opts.body = JSON.stringify(payload);
      }
      const resp = await fetch(url, opts);
      const data = await resp.json();
      if (!resp.ok || data.ok === false) {
        throw new Error(data.error || ("HTTP " + resp.status));
      }
      return data;
    }

    function syncSelect(selectEl, ids, preferred) {
      if (!selectEl) return;
      const prev = preferred || selectEl.value;
      const current = Array.from(selectEl.options, (option) => option.value);
      if (current.length !== ids.length || current.some((id, index) => id !== ids[index])) {
        selectEl.innerHTML = ids
          .map((id) => `<option value="${esc(id)}">${esc(id)}</option>`)
          .join("");
      }
      if (ids.includes(prev) && selectEl.value !== prev) {
        selectEl.value = prev;
      }
    }

    function applyLanguage() {
      document.documentElement.lang = state.lang;
      $("btn-lang-tr").classList.toggle("active", state.lang === "tr");
      $("btn-lang-en").classList.toggle("active", state.lang === "en");
      $("privacy-pill-text").textContent = t("privacy_pill");
      $("offline-banner-text").textContent = t("offline_banner");

      document.querySelectorAll("[data-i18n]").forEach((el) => {
        const key = el.getAttribute("data-i18n");
        if (key && I18N[state.lang][key] !== undefined) {
          el.textContent = t(key);
        }
      });

      if (state.lastStatus) {
        renderStatus(state.lastStatus);
      }
      renderNodeControls();
      renderCalibrationPanel();
      renderManualRows();
      drawManualPreview();
      if (state.activeTab === "live") {
        renderLiveRoom();
        renderLiveCameraLanguage();
      }
      updateConnPill();
    }

    function updateConnPill() {
      const pill = $("conn-pill");
      const txt = $("conn-pill-text");
      if (!state.serviceOnline) {
        pill.className = "pill warn";
        txt.textContent = t("conn_offline");
        return;
      }
      const srvRunning =
        (state.lastNodeStatus && state.lastNodeStatus.server_running) ||
        (state.lastStatus && state.lastStatus.server !== null);
      if (srvRunning) {
        pill.className = "pill ok";
        txt.textContent = t("conn_active");
      } else {
        pill.className = "pill accent";
        txt.textContent = t("conn_online");
      }
    }

    function setOfflineBanner(isOffline) {
      state.serviceOnline = !isOffline;
      $("offline-banner").hidden = !isOffline;
      updateConnPill();
    }

    function setModeUI(mode) {
      state.mode = mode === "live" ? "live" : "synthetic";
      $("mode-switch").querySelectorAll(".seg-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.mode === state.mode);
      });
      $("live-cam-panel").hidden = state.mode !== "live";
    }

    function setRepUI(rep) {
      state.representation = rep;
      $("rep-pills").querySelectorAll(".rep-pill").forEach((b) => {
        b.classList.toggle("active", b.dataset.rep === rep);
      });
    }

    function renderNodeControls() {
      const ns = state.lastNodeStatus;
      const st = state.lastStatus;
      const nodeAvailable = Boolean(ns && ns.available !== false);
      const srvRunning = Boolean(ns && ns.server_running);
      const standaloneSrv = !srvRunning && Boolean(st && st.server);
      const relayRunning = Boolean(ns && ns.relay_running);

      const srvPill = $("srv-state-pill");
      const srvText = $("srv-state-text");
      if (srvRunning) {
        srvPill.className = "pill ok";
        srvText.textContent = `${t("srv_running")} (${ns.mode || state.mode})`;
      } else if (standaloneSrv) {
        srvPill.className = "pill accent";
        srvText.textContent = t("srv_standalone");
      } else {
        srvPill.className = "pill off";
        srvText.textContent = t("srv_stopped");
      }

      const btnNode = $("btn-node-toggle");
      btnNode.disabled = !nodeAvailable && !srvRunning;
      if (srvRunning) {
        btnNode.className = "btn btn-danger btn-lg";
        btnNode.textContent = t("srv_stop");
      } else {
        btnNode.className = "btn btn-primary btn-lg";
        btnNode.textContent = t("srv_start");
      }

      const camCount = st && st.rig_summary ? st.rig_summary.camera_count : "-";
      const personCount = ns?.server_stats?.person_count ?? st?.extra?.person_count;
      const personTxt = personCount === undefined ? "–" : String(personCount);
      const portVal = (ns && ns.control_port) || (st && st.server && st.server.control_port) || "-";

      $("kpi-srv-status").textContent = srvRunning
        ? t("srv_running")
        : (standaloneSrv ? t("srv_standalone") : t("srv_stopped"));
      $("kpi-srv-cams").textContent = String(camCount);
      $("kpi-srv-persons").textContent = personTxt;
      $("kpi-srv-port").textContent = String(portVal);

      const relPill = $("relay-state-pill");
      const relText = $("relay-state-text");
      if (relayRunning) {
        const live = ns.health?.relay_phase === "streaming" && ns.health?.player_verified;
        relPill.className = live ? "pill ok" : "pill accent";
        relText.textContent = t(live ? "relay_connected" : "setup_wait");
      } else {
        relPill.className = "pill off";
        relText.textContent = t("relay_disconnected");
      }

      const btnRelay = $("btn-relay-toggle");
      btnRelay.disabled = !nodeAvailable && !relayRunning;
      if (relayRunning) {
        btnRelay.className = "btn btn-danger btn-lg";
        btnRelay.textContent = t("relay_disconnect");
      } else {
        btnRelay.className = "btn btn-mint btn-lg";
        btnRelay.textContent = t("relay_connect");
      }

      const relStats = (ns && ns.relay_stats) || {};
      $("kpi-relay-poses").textContent = String(relStats.poses_relayed ?? 0);
      $("kpi-relay-cards").textContent = String(relStats.cards_relayed ?? 0);
      $("kpi-relay-target").textContent = (ns && ns.relay_target) || "-";

      updateConnPill();
      renderSetup();
    }

    function renderStatus(data) {
      state.lastStatus = data;
      const rig = data.rig_summary;
      const b = rig.room_bounds;
      $("subtitle").textContent =
        `${rig.schema_version} · ${rig.camera_count} cam · Hero: ${rig.hero_camera_id}`;

      const topo = [
        `<span class="pill accent"><span class="dot"></span>${esc(rig.schema_version)}</span>`,
        `<span class="pill"><span class="dot"></span>${esc(t("kpi_cameras"))}: ${rig.camera_count}</span>`,
        `<span class="pill ok"><span class="dot"></span>Hero: ${esc(rig.hero_camera_id)}</span>`,
        `<span class="pill">Bounds X:[${b.min_x.toFixed(2)}, ${b.max_x.toFixed(2)}] Z:[${b.min_z.toFixed(2)}, ${b.max_z.toFixed(2)}]</span>`,
      ];
      if (data.server) {
        const s = data.server;
        topo.push(
          `<span class="pill ${s.has_client ? "ok" : "off"}"><span class="dot"></span>Server: poses=${s.poses_sent ?? 0}, cards=${s.cards_sent ?? 0}</span>`
        );
      } else {
        topo.push(`<span class="pill off"><span class="dot"></span>Server: idle</span>`);
      }
      $("topology-badges").innerHTML = topo.join("");

      $("backend-badges").innerHTML = Object.entries(data.backends || {})
        .map(([name, avail]) => {
          return `<span class="pill ${avail ? "ok" : "off"}"><span class="dot"></span>${esc(name)}: ${avail ? "OK" : "N/A"}</span>`;
        })
        .join("");

      const extraKeys = Object.keys(data.extra || {});
      $("extra-status").textContent = extraKeys.length
        ? "extra: " + JSON.stringify(data.extra)
        : "";

      const camIds = rig.cameras.map((c) => c.camera_id);
      syncSelect($("cal-camera"), camIds, null);
      syncManualCamera();
      const oldFloorCam = $("cal-floor-cam").value;
      syncSelect($("cal-floor-cam"), camIds, oldFloorCam || rig.hero_camera_id);

      const selFloorCam = $("cal-floor-cam").value;
      if (selFloorCam !== oldFloorCam) resetFloorSelection();
      $("cal-hero-badge").hidden = selFloorCam !== rig.hero_camera_id;

      $("camera-tbody").innerHTML = rig.cameras
        .map((c) => {
          const isHero = c.camera_id === rig.hero_camera_id;
          const ctr = (c.center_room || [0, 0, 0]).map((v) => Number(v).toFixed(3)).join(", ");
          return `
            <tr>
              <td class="mono">${esc(c.camera_id)}</td>
              <td>${esc(c.kind)}</td>
              <td>${c.enabled ? `<span class="pill ok">${esc(t("enabled_yes"))}</span>` : `<span class="pill off">${esc(t("enabled_no"))}</span>`}</td>
              <td>${c.rotation_deg}&deg;</td>
              <td class="mono">[${ctr}]</td>
              <td>${isHero ? '<span class="pill accent">HERO</span>' : `<button type="button" class="btn btn-ghost" onclick="chooseHero('${esc(c.camera_id)}')">${esc(t("select_btn"))}</button>`}</td>
            </tr>
          `;
        })
        .join("");

      if (!state.streamsInitialized && data.streams) {
        applyStreamInputs(data.streams);
        state.streamsInitialized = true;
      }
      renderNodeControls();
    }

    function applyStreamInputs(st) {
      $("stream-skeleton").checked = !!st.want_skeleton;
      $("stream-card").checked = !!st.want_card;
      $("stream-max-side").value = st.card_max_side;
      $("stream-fps").value = st.card_fps;
    }

    async function refreshStatus(syncStreams = false) {
      try {
        const data = await apiJson("/api/status");
        if (syncStreams && data.streams) {
          applyStreamInputs(data.streams);
        }
        renderStatus(data);
        setOfflineBanner(false);
      } catch (_err) {
        setOfflineBanner(true);
      }

      try {
        const nodeSt = await apiJson("/api/node/status");
        state.lastNodeStatus = nodeSt;
        setOfflineBanner(false);
        if (!state.nodeSyncedOnce && nodeSt && nodeSt.available !== false) {
          if (nodeSt.server_running && nodeSt.mode) {
            setModeUI(nodeSt.mode);
          }
          state.nodeSyncedOnce = true;
        }
        renderNodeControls();
      } catch (_err) {
        state.lastNodeStatus = { available: false };
        setOfflineBanner(true);
        renderNodeControls();
      }
    }

    async function loadRigJson() {
      try {
        const rig = await apiJson("/api/rig");
        state.lastRig = rig;
        $("rig-json").value = JSON.stringify(rig, null, 2);
        if (rig.room_bounds) {
          const w = Number(rig.room_bounds.max_x) - Number(rig.room_bounds.min_x);
          const d = Number(rig.room_bounds.max_z) - Number(rig.room_bounds.min_z);
          if (Number.isFinite(w) && w > 0) $("cal-width").value = w.toFixed(2).replace(/\\.00$/, ".0");
          if (Number.isFinite(d) && d > 0) $("cal-depth").value = d.toFixed(2).replace(/\\.00$/, ".0");
        }
        syncCanvasDimensions();
        drawCalibrationCanvas();
        drawManualPreview();
      } catch (err) {
        setMsg("rig-msg", err.message, true);
      }
    }

    async function scanDevices(silent = false) {
      try {
        const res = await apiJson("/api/devices");
        state.devices = res.devices || [];
        const sel = $("device-select");
        sel.innerHTML = state.devices
          .map((d, idx) => `<option value="${idx}">${esc(d.label)} [${esc(d.driver)}:${esc(d.source)}]</option>`)
          .join("");
        const firstRealIdx = state.devices.findIndex((d) => d.driver !== "synthetic");
        if (firstRealIdx >= 0) {
          sel.selectedIndex = firstRealIdx;
        }
        applySelectedDevice();
        if (!silent) {
          const realCount = state.devices.filter((device) => device.driver !== "synthetic").length;
          setMsg("node-msg", state.lang === "tr" ? `${realCount} gerçek kamera bulundu.`
            : `${realCount} physical cameras found.`);
        }
      } catch (err) {
        if (!silent) setMsg("node-msg", err.message, true);
      }
    }

    function applySelectedDevice() {
      const idx = parseInt($("device-select").value, 10);
      const dev = state.devices[idx];
      if (!dev) return;
      if (dev.driver !== "synthetic") {
        $("node-driver").value = dev.driver;
        $("node-sources").value = String(dev.source);
      }
    }

    async function chooseHero(cameraId) {
      if (!cameraId) return;
      try {
        const res = await apiJson("/api/hero", "POST", { camera_id: cameraId });
        setMsg("cal-floor-msg", `Hero: ${res.hero_camera_id}`);
        await refreshStatus();
      } catch (err) {
        setMsg("cal-floor-msg", err.message, true);
      }
    }

    // --- Interactive 4-Corner Floor Calibration Canvas ---
    function getCameraResolution(cameraId) {
      if (state.lastRig && Array.isArray(state.lastRig.cameras)) {
        const cam = state.lastRig.cameras.find((c) => c.camera_id === cameraId);
        if (cam && cam.intrinsics && cam.intrinsics.width > 0 && cam.intrinsics.height > 0) {
          return { width: cam.intrinsics.width, height: cam.intrinsics.height };
        }
      }
      return { width: 1280, height: 720 };
    }

    function syncCanvasDimensions() {
      const canvas = $("cal-canvas");
      const camId = $("cal-floor-cam").value;
      const res = getCameraResolution(camId);
      if (canvas.width !== res.width || canvas.height !== res.height) {
        canvas.width = res.width;
        canvas.height = res.height;
      }
    }

    function renderCalibrationPanel() {
      const names = t("corners");
      const n = state.corners.length;
      if (n < 4) {
        $("cal-step-pill").textContent = names[n];
        $("cal-guide-text").textContent = t("cal_prompt_next") + names[n];
      } else {
        $("cal-step-pill").textContent = "4 / 4";
        $("cal-guide-text").textContent = t("cal_prompt_done");
      }

      $("corner-chips").innerHTML = names
        .map((label, idx) => {
          const pt = state.corners[idx];
          const cls = pt ? "corner-chip done" : "corner-chip";
          const coord = pt ? `(${Math.round(pt[0])}, ${Math.round(pt[1])})` : "--";
          return `<div class="${cls}"><span>${esc(label)}</span><span class="mono">${coord}</span></div>`;
        })
        .join("");

      const ready = hasFloorPreview();
      $("floor-preview-status").textContent = ready ? "" : t("floor_preview_wait");
      $("btn-floor-save").disabled = !ready || n !== 4;
      drawCalibrationCanvas();
    }

    function drawCalibrationCanvas() {
      const canvas = $("cal-canvas");
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      const w = canvas.width;
      const h = canvas.height;

      ctx.clearRect(0, 0, w, h);

      if (state.previewReady && state.previewImg) {
        ctx.drawImage(state.previewImg, 0, 0, w, h);
        ctx.fillStyle = "rgba(7, 11, 20, 0.18)";
        ctx.fillRect(0, 0, w, h);
      } else {
        const grad = ctx.createLinearGradient(0, 0, 0, h);
        grad.addColorStop(0, "#0b1324");
        grad.addColorStop(1, "#060a14");
        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, w, h);

        ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
        ctx.lineWidth = 1;
        const cols = 12;
        const rows = 8;
        for (let i = 1; i < cols; i++) {
          const x = (w * i) / cols;
          ctx.beginPath();
          ctx.moveTo(x, 0);
          ctx.lineTo(x, h);
          ctx.stroke();
        }
        for (let j = 1; j < rows; j++) {
          const y = (h * j) / rows;
          ctx.beginPath();
          ctx.moveTo(0, y);
          ctx.lineTo(w, y);
          ctx.stroke();
        }

        ctx.strokeStyle = "rgba(56, 189, 248, 0.25)";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(w / 2 - 24, h / 2);
        ctx.lineTo(w / 2 + 24, h / 2);
        ctx.moveTo(w / 2, h / 2 - 24);
        ctx.lineTo(w / 2, h / 2 + 24);
        ctx.stroke();

        ctx.fillStyle = "rgba(148, 163, 184, 0.72)";
        ctx.font = `600 ${Math.max(14, Math.round(w * 0.017))}px sans-serif`;
        ctx.textAlign = "center";
        ctx.fillText(`${t("cal_no_preview")} (${w}×${h})`, w / 2, h * 0.12);
      }
      drawSetupCalibrationCursor(ctx);

      const pts = state.corners;
      if (pts.length >= 2) {
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(pts[0][0], pts[0][1]);
        for (let i = 1; i < pts.length; i++) {
          ctx.lineTo(pts[i][0], pts[i][1]);
        }
        if (pts.length === 4) {
          ctx.closePath();
          ctx.fillStyle = "rgba(52, 211, 153, 0.18)";
          ctx.fill();
        }
        ctx.strokeStyle = "#34d399";
        ctx.lineWidth = Math.max(2, w * 0.0025);
        ctx.stroke();
        ctx.restore();
      }

      if (pts.length > 0 && pts.length < 4 && state.hoverPt) {
        ctx.save();
        ctx.setLineDash([8, 6]);
        ctx.strokeStyle = "rgba(52, 211, 153, 0.65)";
        ctx.lineWidth = Math.max(1.5, w * 0.002);
        ctx.beginPath();
        ctx.moveTo(pts[pts.length - 1][0], pts[pts.length - 1][1]);
        ctx.lineTo(state.hoverPt[0], state.hoverPt[1]);
        ctx.stroke();
        ctx.restore();
      }

      const names = t("corners");
      const r = Math.max(11, w * 0.012);
      const fontSz = Math.max(12, Math.round(w * 0.014));
      pts.forEach((pt, idx) => {
        const [x, y] = pt;
        ctx.save();
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fillStyle = "#34d399";
        ctx.fill();
        ctx.lineWidth = 2.5;
        ctx.strokeStyle = "#042f2e";
        ctx.stroke();

        ctx.fillStyle = "#032217";
        ctx.font = `700 ${fontSz}px sans-serif`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(idx + 1), x, y + 0.5);

        const tag = names[idx];
        ctx.font = `600 ${Math.max(11, Math.round(fontSz * 0.9))}px sans-serif`;
        const tw = ctx.measureText(tag).width + 14;
        const tx = Math.min(w - tw - 6, x + r + 8);
        const ty = Math.max(14, y - 11);
        ctx.fillStyle = "rgba(6, 12, 24, 0.82)";
        ctx.fillRect(tx, ty - 11, tw, 22);
        ctx.strokeStyle = "rgba(52, 211, 153, 0.55)";
        ctx.lineWidth = 1;
        ctx.strokeRect(tx, ty - 11, tw, 22);
        ctx.fillStyle = "#d1fae5";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(tag, tx + 7, ty);
        ctx.restore();
      });
    }

    function canvasCoords(evt, canvas = $("cal-canvas")) {
      const rect = canvas.getBoundingClientRect();
      const scaleX = canvas.width / Math.max(1, rect.width);
      const scaleY = canvas.height / Math.max(1, rect.height);
      const u = Math.max(0, Math.min(canvas.width - 1, (evt.clientX - rect.left) * scaleX));
      const v = Math.max(0, Math.min(canvas.height - 1, (evt.clientY - rect.top) * scaleY));
      return [Math.round(u * 10) / 10, Math.round(v * 10) / 10];
    }

    function hasFloorPreview() {
      return state.previewReady && state.previewCam === $("cal-floor-cam").value;
    }

    function pollPreviewFrame(reset = false) {
      if (state.activeTab === "calibration") loadFloorPreview(reset);
    }

    function resetFloorSelection() {
      state.previewReady = false;
      state.previewImg = null;
      state.previewCam = null;
      state.corners = [];
      state.draggingIdx = -1;
      state.hoverPt = null;
      $("cal-floor-result").hidden = true;
      setMsg("cal-floor-msg", "");
      syncCanvasDimensions();
      pollPreviewFrame(true);
      renderCalibrationPanel();
    }

    // --- Event Listeners ---
    $("btn-lang-tr").addEventListener("click", () => {
      state.lang = "tr";
      try { localStorage.setItem("rt_perception_lang", "tr"); } catch (_e) {}
      applyLanguage();
    });
    $("btn-lang-en").addEventListener("click", () => {
      state.lang = "en";
      try { localStorage.setItem("rt_perception_lang", "en"); } catch (_e) {}
      applyLanguage();
    });

    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tab = btn.dataset.tab;
        if (state.activeTab === "live" && tab !== "live") pauseLiveTracking();
        state.activeTab = tab;
        document.querySelectorAll(".tab-btn").forEach((b) => {
          b.classList.toggle("active", b.dataset.tab === tab);
        });
        document.querySelectorAll(".tab-panel").forEach((p) => {
          p.classList.toggle("active", p.id === `tab-${tab}`);
        });
        if (tab === "calibration") {
          syncCanvasDimensions();
          pollPreviewFrame();
          renderCalibrationPanel();
        } else if (tab === "advanced") {
          pollManualPreview();
        } else if (tab === "live") {
          renderLiveRoom();
          pollLiveRoom();
        }
      });
    });

    $("mode-switch").querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => setModeUI(btn.dataset.mode));
    });
    $("rep-pills").querySelectorAll(".rep-pill").forEach((btn) => {
      btn.addEventListener("click", () => setRepUI(btn.dataset.rep));
    });

    $("device-select").addEventListener("change", applySelectedDevice);
    $("btn-scan-devices").addEventListener("click", () => scanDevices(false));
    $("btn-refresh").addEventListener("click", () => refreshStatus(true));

    $("btn-node-toggle").addEventListener("click", async () => {
      const running = Boolean(state.lastNodeStatus && state.lastNodeStatus.server_running);
      if (setupPending || !["camera", "same_pc"].includes(setupRole)) return;
      if (!running && state.mode === "live" && !validateLiveCameraInputs()) return;
      setupPending = "server";
      setMsg("node-msg", "");
      renderNodeControls();
      try {
        if (running) {
          const st = await apiJson("/api/node/stop", "POST", {});
          state.lastNodeStatus = st;
          setMsg("node-msg", t("srv_stopped"));
          await refreshStatus(false);
        } else {
          const payload = {
            mode: state.mode,
            setup: setupRole,
            children: 4,
          };
          if (state.mode === "live") {
            Object.assign(payload, liveCameraInputs());
          }
          const st = await apiJson("/api/node/start", "POST", payload);
          state.lastNodeStatus = st;
          setMsg("node-msg", `${t("srv_running")} (port ${st.control_port})`);
          await refreshStatus(true);
          await loadRigJson();
        }
      } catch (err) {
        setMsg("node-msg", err.message, true);
        await refreshStatus();
      } finally {
        setupPending = "";
        renderNodeControls();
      }
    });

    $("btn-relay-toggle").addEventListener("click", async () => {
      const running = Boolean(state.lastNodeStatus && state.lastNodeStatus.relay_running);
      if (setupPending || !loopbackPanel || !["player", "same_pc"].includes(setupRole)) return;
      const host = setupRole === "player" ? $("relay-server-host").value.trim() : "127.0.0.1";
      if (!running && setupRole === "player") {
        if (!validPlayerAddress(host)) {
          setMsg("relay-msg", t("setup_invalid_ip"), true);
          $("relay-server-host").focus();
          return;
        }
        if (!$("relay-server-port").reportValidity()) return;
      }
      setupPending = "relay";
      setMsg("relay-msg", "");
      renderNodeControls();
      try {
        if (running) {
          const st = await apiJson("/api/relay/stop", "POST", {setup: setupRole});
          state.lastNodeStatus = st;
          setMsg("relay-msg", t("relay_disconnected"));
          renderNodeControls();
        } else {
          const wantCard =
            state.representation === "card" ||
            state.representation === "hybrid";
          const payload = {
            setup: setupRole,
            server_host: host,
            representation: state.representation,
            want_card: wantCard,
          };
          if (setupRole === "player") payload.control_port = $("relay-server-port").valueAsNumber;
          const st = await apiJson("/api/relay/start", "POST", payload);
          state.lastNodeStatus = st;
          renderNodeControls();
        }
      } catch (err) {
        setMsg("relay-msg", err.message, true);
        await refreshStatus();
      } finally {
        setupPending = "";
        renderNodeControls();
      }
    });

    $("cal-floor-cam").addEventListener("change", () => {
      resetFloorSelection();
      if (state.lastStatus && state.lastStatus.rig_summary) {
        $("cal-hero-badge").hidden = $("cal-floor-cam").value !== state.lastStatus.rig_summary.hero_camera_id;
      }
    });

    $("btn-floor-hero").addEventListener("click", () => chooseHero($("cal-floor-cam").value));

    const calCanvas = $("cal-canvas");
    calCanvas.addEventListener("pointerdown", (evt) => {
      if (!hasFloorPreview()) return;
      const [u, v] = canvasCoords(evt);
      const hitRadius = Math.max(16, calCanvas.width * 0.02);
      const hitIdx = state.corners.findIndex(
        (pt) => Math.hypot(pt[0] - u, pt[1] - v) <= hitRadius
      );
      if (hitIdx >= 0) {
        state.draggingIdx = hitIdx;
        calCanvas.setPointerCapture(evt.pointerId);
      } else if (state.corners.length < 4) {
        state.corners.push([u, v]);
        renderCalibrationPanel();
      }
    });

    calCanvas.addEventListener("pointermove", (evt) => {
      const pt = canvasCoords(evt);
      if (state.draggingIdx >= 0) {
        state.corners[state.draggingIdx] = pt;
        renderCalibrationPanel();
      } else {
        state.hoverPt = pt;
        if (state.corners.length > 0 && state.corners.length < 4) {
          drawCalibrationCanvas();
        }
      }
    });

    calCanvas.addEventListener("pointerup", () => {
      state.draggingIdx = -1;
    });
    calCanvas.addEventListener("pointerleave", () => {
      state.hoverPt = null;
      if (state.corners.length > 0 && state.corners.length < 4) {
        drawCalibrationCanvas();
      }
    });

    $("btn-floor-reset").addEventListener("click", () => {
      state.corners = [];
      $("cal-floor-result").hidden = true;
      setMsg("cal-floor-msg", "");
      renderCalibrationPanel();
    });

    $("btn-floor-save").addEventListener("click", async () => {
      if (!hasFloorPreview()) {
        setMsg("cal-floor-msg", t("floor_preview_wait"), true);
        return;
      }
      if (state.corners.length !== 4) {
        setMsg("cal-floor-msg", t("cal_need_4"), true);
        return;
      }
      const cameraId = $("cal-floor-cam").value;
      try {
        const res = await apiJson("/api/calibrate/floor_corners", "POST", {
          camera_id: cameraId,
          width_m: parseFloat($("cal-width").value),
          depth_m: parseFloat($("cal-depth").value),
          corners: state.corners,
        });
        if ($("cal-floor-cam").value !== cameraId) {
          await refreshStatus();
          await loadRigJson();
          return;
        }
        const ctr = res.camera_center_room.map((x) => Number(x).toFixed(3)).join(", ");
        const rb = res.room_bounds;
        const box = $("cal-floor-result");
        box.hidden = false;
        box.innerHTML =
          `<div><strong>${esc(res.camera_id)}</strong> · RMSE: <span class="mono">${res.rmse_px.toFixed(3)} px</span></div>` +
          `<div class="mono">Center (m): [${esc(ctr)}]</div>` +
          `<div class="mono">Bounds: X[${rb.min_x.toFixed(2)}, ${rb.max_x.toFixed(2)}] Z[${rb.min_z.toFixed(2)}, ${rb.max_z.toFixed(2)}]</div>`;
        setMsg("cal-floor-msg", `${t("cal_saved_ok")} (${res.rmse_px.toFixed(3)} px)`);
        await refreshStatus();
        await loadRigJson();
      } catch (err) {
        if ($("cal-floor-cam").value === cameraId) setMsg("cal-floor-msg", err.message, true);
      }
    });

    $("btn-streams").addEventListener("click", async () => {
      try {
        const res = await apiJson("/api/streams", "POST", {
          want_skeleton: $("stream-skeleton").checked,
          want_card: $("stream-card").checked,
          card_max_side: parseInt($("stream-max-side").value, 10),
          card_fps: parseInt($("stream-fps").value, 10),
        });
        applyStreamInputs(res.streams);
        setMsg("streams-msg", "OK");
        await refreshStatus();
      } catch (err) {
        setMsg("streams-msg", err.message, true);
      }
    });

    $("btn-rig-load").addEventListener("click", loadRigJson);
    $("btn-rig-save").addEventListener("click", async () => {
      try {
        const parsed = JSON.parse($("rig-json").value);
        const res = await apiJson("/api/rig", "POST", parsed);
        $("rig-json").value = JSON.stringify(res.rig, null, 2);
        state.lastRig = res.rig;
        setMsg("rig-msg", "Rig OK");
        await refreshStatus();
      } catch (err) {
        setMsg("rig-msg", err.message, true);
      }
    });

    /* SETUP_SCRIPT */
    /* CAMERA_PROFILE_SCRIPT */
    /* MANUAL_CALIBRATION_SCRIPT */
    /* LIVE_TRACKING_SCRIPT */
    /* LIVE_CAMERA_VIEWS_SCRIPT */
    const loadFloorPreview = makeCameraPreview($("cal-floor-cam"), (frame, cameraId) => {
      state.previewReady = Boolean(frame);
      state.previewImg = frame;
      state.previewCam = frame ? cameraId : null;
      renderCalibrationPanel();
    });
    applyLanguage();
    refreshStatus(true);
    loadRigJson();
    setInterval(() => {
      if ($("auto-refresh").checked && !setupPending) {
        refreshStatus(false);
        pollPreviewFrame();
        pollManualPreview();
      }
    }, 2000);
  </script>
</body>
</html>
""".replace("<!-- SETUP_CSS -->", SETUP_CSS).replace(
    "<!-- SETUP_HEADER -->", SETUP_HEADER
).replace("<!-- CAMERA_STEPS -->", CAMERA_STEPS).replace(
    "<!-- RELAY_STEPS -->", RELAY_STEPS
).replace("/* SETUP_SCRIPT */", SETUP_SCRIPT).replace(
    "<!-- CAMERA_PROFILE_FIELDS -->", CAMERA_PROFILE_FIELDS
).replace("/* CAMERA_PROFILE_SCRIPT */", CAMERA_PROFILE_SCRIPT).replace(
    "<!-- MANUAL_CALIBRATION_CSS -->", MANUAL_CALIBRATION_CSS
).replace("<!-- MANUAL_CALIBRATION_HTML -->", MANUAL_CALIBRATION_HTML).replace(
    "/* MANUAL_CALIBRATION_SCRIPT */", MANUAL_CALIBRATION_SCRIPT
).replace("<!-- LIVE_TRACKING_HTML -->", LIVE_TRACKING_HTML).replace(
    "<!-- LIVE_CAMERA_VIEWS_HTML -->", CAMERA_VIEWS_HTML
).replace("<!-- LIVE_TRACKING_CSS -->", LIVE_TRACKING_CSS).replace(
    "<!-- LIVE_CAMERA_VIEWS_CSS -->", CAMERA_VIEWS_CSS
).replace("/* LIVE_TRACKING_SCRIPT */", LIVE_TRACKING_SCRIPT).replace(
    "/* LIVE_CAMERA_VIEWS_SCRIPT */", CAMERA_VIEWS_SCRIPT
)


class PerceptionWebUI:
    """Thread-safe local HTTP control and monitoring UI for a multi-sensor RoomRig."""

    def __init__(
        self,
        rig: RoomRig,
        server: PerceptionServer | None = None,
        rig_path: str | Path | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        get_extra_status: Callable[[], dict[str, Any]] | None = None,
        get_preview_jpeg: Callable[[str], bytes | None] | None = None,
        on_rig_updated: Callable[[RoomRig], None] | None = None,
        node_manager: Any = None,
    ) -> None:
        if not isinstance(rig, RoomRig):
            raise ValueError("rig must be a RoomRig instance")
        if not isinstance(host, str) or not host.strip():
            raise ValueError("host must be a non-empty string")
        if type(port) is not int or not (0 <= port <= 65535):
            raise ValueError("port must be an int in 0..65535")

        self._rig = rig
        self._server = server
        self._rig_path = Path(rig_path) if rig_path is not None else None
        self._host = require_private_host(host, allow_bind_all=True, label="web_ui host")
        self._port = port
        self._bound_port = port
        self._get_extra_status = get_extra_status
        self._node_manager = node_manager
        if get_preview_jpeg is None and node_manager is not None:
            self._get_preview_jpeg = node_manager.get_preview_jpeg
        else:
            self._get_preview_jpeg = get_preview_jpeg
        self._on_rig_updated = on_rig_updated

        self._lock = threading.RLock()
        self._streams_override = StreamConfig()
        self._httpd: _ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return self._bound_port

    @property
    def host(self) -> str:
        return self._host

    @property
    def url(self) -> str:
        return f"http://{self._host}:{self._bound_port}/"

    @property
    def rig(self) -> RoomRig:
        if self._node_manager is not None:
            return self._node_manager.rig
        with self._lock:
            return self._rig

    def start(self) -> PerceptionWebUI:
        with self._lock:
            if self._httpd is not None:
                return self

            handler_cls = self._make_handler()
            httpd = _ThreadingHTTPServer((self._host, self._port), handler_cls)
            self._httpd = httpd
            self._bound_port = int(httpd.server_address[1])
            thread = threading.Thread(
                target=httpd.serve_forever,
                kwargs={"poll_interval": 0.1},
                name="PerceptionWebUI-http",
                daemon=True,
            )
            self._thread = thread
            thread.start()
            return self

    def stop(self) -> None:
        with self._lock:
            httpd = self._httpd
            thread = self._thread
            self._httpd = None
            self._thread = None

        if httpd is not None:
            httpd.shutdown()
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        if httpd is not None:
            httpd.server_close()

    def __enter__(self) -> PerceptionWebUI:
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()

    def _build_status_payload(self) -> dict[str, Any]:
        with self._lock:
            rig = self.rig
            local_streams = _stream_config_to_dict(self._streams_override)

        rig_summary = {
            "schema_version": rig.schema_version,
            "camera_count": len(rig.cameras),
            "hero_camera_id": rig.hero_camera_id,
            "room_bounds": rig.room_bounds.to_dict(),
            "cameras": [
                {
                    "camera_id": entry.camera_id,
                    "kind": entry.kind,
                    "enabled": entry.enabled,
                    "rotation_deg": entry.rotation_deg,
                    "center_room": [
                        float(v) for v in entry.camera_center_room().tolist()
                    ],
                }
                for entry in rig.cameras
            ],
        }

        active_server = self._active_server()
        server_info: dict[str, Any] | None = None
        if active_server is not None:
            server_info = {
                "host": active_server.host,
                "control_port": active_server.control_port,
                "card_port": active_server.card_port,
                **active_server.stats(),
            }
            streams_info = _stream_config_to_dict(active_server.stream_config())
        else:
            streams_info = local_streams

        extra: dict[str, Any] = {}
        if self._get_extra_status is not None:
            raw_extra = self._get_extra_status()
            if isinstance(raw_extra, dict):
                extra = raw_extra

        return {
            "rig_summary": rig_summary,
            "server": server_info,
            "streams": streams_info,
            "backends": _probe_backends(),
            "privacy": dict(PRIVACY_POLICY),
            "extra": extra,
        }

    def _get_rig_dict(self) -> dict[str, Any]:
        return self.rig.to_dict()

    def _active_server(self) -> PerceptionServer | None:
        if self._server is not None:
            return self._server
        if self._node_manager is not None:
            return getattr(self._node_manager, "server", None)
        return None

    def _notify_rig_updated(self, updated_rig: RoomRig) -> None:
        if self._node_manager is not None:
            self._node_manager.update_rig(updated_rig)
        if self._on_rig_updated is not None:
            self._on_rig_updated(updated_rig)

    def _apply_rig(self, new_rig: RoomRig) -> RoomRig:
        with self._lock:
            if self._rig_path is not None:
                new_rig.save_json(self._rig_path)
            self._rig = new_rig
            self._notify_rig_updated(new_rig)
        return new_rig

    def _handle_post_rig(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise ValueError("request body must be a JSON object")
        new_rig = RoomRig.from_dict(body)
        self._apply_rig(new_rig)
        return {"ok": True, "rig": new_rig.to_dict()}

    def _handle_post_hero(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise ValueError("request body must be a JSON object")
        camera_id = body.get("camera_id")
        if not isinstance(camera_id, str) or not camera_id.strip():
            raise ValueError("camera_id must be a non-empty string")

        with self._lock:
            current = self.rig
            current.camera(camera_id)
            updated_rig = RoomRig(
                cameras=list(current.cameras),
                hero_camera_id=camera_id,
                room_bounds=current.room_bounds,
                schema_version=current.schema_version,
            )
            if self._rig_path is not None:
                updated_rig.save_json(self._rig_path)
            self._rig = updated_rig
            self._notify_rig_updated(updated_rig)
        return {"ok": True, "hero_camera_id": camera_id}

    def _update_camera_extrinsics(
        self,
        camera_id: str,
        extrinsics_room: Any,
        room_bounds: RoomBounds | None = None,
    ) -> tuple[CameraRigEntry, RoomRig]:
        with self._lock:
            current = self.rig
            entry_current = current.camera(camera_id)
            updated_entry = CameraRigEntry(
                camera_id=entry_current.camera_id,
                kind=entry_current.kind,
                intrinsics=entry_current.intrinsics,
                extrinsics_room=extrinsics_room,
                rotation_deg=entry_current.rotation_deg,
                enabled=entry_current.enabled,
            )
            updated_cameras = [
                updated_entry if cam.camera_id == camera_id else cam
                for cam in current.cameras
            ]
            updated_rig = RoomRig(
                cameras=updated_cameras,
                hero_camera_id=current.hero_camera_id,
                room_bounds=room_bounds if room_bounds is not None else current.room_bounds,
                schema_version=current.schema_version,
            )
            if self._rig_path is not None:
                updated_rig.save_json(self._rig_path)
            self._rig = updated_rig
            self._notify_rig_updated(updated_rig)
        return updated_entry, updated_rig

    def _handle_post_calibrate_correspondences(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise ValueError("request body must be a JSON object")
        camera_id = body.get("camera_id")
        if not isinstance(camera_id, str) or not camera_id.strip():
            raise ValueError("camera_id must be a non-empty string")
        if "points_room_3d" not in body or "pixels_2d" not in body:
            raise ValueError("points_room_3d and pixels_2d are required")

        with self._lock:
            entry_snapshot = self.rig.camera(camera_id)

        extrinsics_room, rmse_px = calibrate_camera_from_correspondences(
            body["points_room_3d"],
            body["pixels_2d"],
            entry_snapshot.intrinsics,
        )
        updated_entry, _ = self._update_camera_extrinsics(camera_id, extrinsics_room)

        return {
            "ok": True,
            "camera_id": camera_id,
            "rmse_px": float(rmse_px),
            "camera_center_room": [
                float(v) for v in updated_entry.camera_center_room().tolist()
            ],
        }

    def _handle_post_calibrate_floor_corners(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise ValueError("request body must be a JSON object")
        camera_id = body.get("camera_id")
        if not isinstance(camera_id, str) or not camera_id.strip():
            raise ValueError("camera_id must be a non-empty string")

        raw_width = body.get("width_m")
        raw_depth = body.get("depth_m")
        if not _is_finite_number(raw_width):
            raise ValueError("width_m must be a finite number")
        if not _is_finite_number(raw_depth):
            raise ValueError("depth_m must be a finite number")
        width_m = float(raw_width)
        depth_m = float(raw_depth)
        if not (0.0 < width_m <= 100.0):
            raise ValueError("width_m must be in (0, 100]")
        if not (0.0 < depth_m <= 100.0):
            raise ValueError("depth_m must be in (0, 100]")

        raw_corners = body.get("corners")
        if not isinstance(raw_corners, (list, tuple)) or len(raw_corners) != 4:
            raise ValueError("corners must be a list of 4 [u, v] pairs")

        pixels_2d: list[list[float]] = []
        for idx, pair in enumerate(raw_corners):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"corners[{idx}] must be a [u, v] pair")
            u_raw, v_raw = pair[0], pair[1]
            if not (_is_finite_number(u_raw) and _is_finite_number(v_raw)):
                raise ValueError(f"corners[{idx}] coordinates must be finite numbers")
            pixels_2d.append([float(u_raw), float(v_raw)])

        with self._lock:
            entry_snapshot = self.rig.camera(camera_id)

        half_w = width_m / 2.0
        pts_3d = [
            [-half_w, 0.0, depth_m],
            [half_w, 0.0, depth_m],
            [half_w, 0.0, 0.0],
            [-half_w, 0.0, 0.0],
        ]
        extrinsics_room, rmse_px = calibrate_camera_from_correspondences(
            pts_3d,
            pixels_2d,
            entry_snapshot.intrinsics,
        )
        new_bounds = RoomBounds(-half_w, half_w, 0.0, depth_m)
        updated_entry, updated_rig = self._update_camera_extrinsics(
            camera_id,
            extrinsics_room,
            room_bounds=new_bounds,
        )

        return {
            "ok": True,
            "camera_id": camera_id,
            "rmse_px": float(rmse_px),
            "camera_center_room": [
                float(v) for v in updated_entry.camera_center_room().tolist()
            ],
            "room_bounds": updated_rig.room_bounds.to_dict(),
        }

    def _handle_post_streams(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise ValueError("request body must be a JSON object")

        active_server = self._active_server()
        if active_server is not None:
            with active_server._lock:
                updated = _stream_config_from_dict(body, base=active_server._streams)
                active_server._streams = updated
        else:
            with self._lock:
                updated = _stream_config_from_dict(body, base=self._streams_override)
                self._streams_override = updated

        return {"ok": True, "streams": _stream_config_to_dict(updated)}

    def _handle_get_node_status(self) -> dict[str, Any]:
        if self._node_manager is None:
            return {"available": False}
        return self._node_manager.status()

    def _handle_get_camera_profile(self) -> dict[str, Any]:
        status = self._handle_get_node_status()
        return {
            "camera_profile": status["camera_profile"],
            "camera_profile_path": status["camera_profile_path"],
            "camera_profile_error": status["camera_profile_error"],
        }

    def _handle_post_camera_profile(self, body: Any) -> dict[str, Any]:
        self._node_manager.save_camera_profile(body)
        return self._handle_get_camera_profile()

    def _handle_post_node_start(self, body: Any) -> dict[str, Any]:
        if self._node_manager is None:
            raise ValueError("node_manager is not configured")
        if body is not None and not isinstance(body, dict):
            raise ValueError("request body must be a JSON object")
        return self._node_manager.start_server(body or {})

    def _handle_post_node_stop(self, _body: Any) -> dict[str, Any]:
        if self._node_manager is None:
            raise ValueError("node_manager is not configured")
        return self._node_manager.stop_server()

    def _handle_post_relay_start(self, body: Any) -> dict[str, Any]:
        if self._node_manager is None:
            raise ValueError("node_manager is not configured")
        if body is not None and not isinstance(body, dict):
            raise ValueError("request body must be a JSON object")
        return self._node_manager.start_relay(body or {})

    def _handle_post_relay_stop(self, _body: Any) -> dict[str, Any]:
        if self._node_manager is None:
            raise ValueError("node_manager is not configured")
        return self._node_manager.stop_relay()

    def _get_preview_bytes(self, camera_id: str) -> bytes | None:
        if self._get_preview_jpeg is None:
            return None
        data = self._get_preview_jpeg(camera_id)
        if not data:
            return None
        return bytes(data)

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        ui = self

        class _RequestHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_bytes(
                self,
                status: int,
                content_type: str,
                body: bytes,
                no_store: bool = True,
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                if no_store:
                    self.send_header(
                        "Cache-Control",
                        "no-store, no-cache, must-revalidate, max-age=0",
                    )
                    self.send_header("Pragma", "no-cache")
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def _send_json(self, status: int, payload: Any) -> None:
                encoded = json.dumps(payload, allow_nan=False).encode("utf-8")
                self._send_bytes(status, "application/json; charset=utf-8", encoded)

            def _send_no_content(self) -> None:
                self.send_response(204)
                self.send_header(
                    "Cache-Control",
                    "no-store, no-cache, must-revalidate, max-age=0",
                )
                self.send_header("Pragma", "no-cache")
                self.end_headers()

            def _check_local_lan_client(self) -> bool:
                peer_host = str(self.client_address[0]) if self.client_address else ""
                if not is_private_or_loopback_host(peer_host, allow_bind_all=False):
                    self._send_json(
                        403,
                        {"ok": False, "error": "blocked by local-LAN privacy policy"},
                    )
                    return False
                return True

            def _read_json_body(self, allow_empty: bool = False) -> Any:
                raw_len = self.headers.get("Content-Length")
                if raw_len is None:
                    if allow_empty:
                        return {}
                    raise ValueError("missing Content-Length header")
                try:
                    length = int(raw_len)
                except ValueError as exc:
                    raise ValueError("invalid Content-Length header") from exc
                if length < 0 or length > _MAX_REQUEST_BODY_BYTES:
                    raise ValueError("invalid Content-Length size")
                if length == 0:
                    if allow_empty:
                        return {}
                    raise ValueError("empty JSON body")
                raw = self.rfile.read(length)
                try:
                    return json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError(f"invalid JSON body: {exc}") from exc

            def do_GET(self) -> None:
                if not self._check_local_lan_client():
                    return
                path = urlparse(self.path).path
                if path in ("/", "/index.html"):
                    self._send_bytes(
                        200,
                        "text/html; charset=utf-8",
                        _INDEX_HTML.encode("utf-8"),
                        no_store=False,
                    )
                    return

                if path == "/api/status":
                    try:
                        self._send_json(200, ui._build_status_payload())
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": str(exc)})
                    return

                if path == "/api/rig":
                    try:
                        self._send_json(200, ui._get_rig_dict())
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": str(exc)})
                    return

                if path == "/api/node/status":
                    try:
                        self._send_json(200, ui._handle_get_node_status())
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": str(exc)})
                    return

                if path == "/api/camera/profile" and ui._node_manager is not None:
                    if ui._node_manager.is_camera_node:
                        self._send_json(200, ui._handle_get_camera_profile())
                        return

                if path == "/api/devices":
                    try:
                        self._send_json(200, {"devices": scan_cameras()})
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": str(exc)})
                    return

                if path.startswith("/api/live/") and ui._node_manager is not None:
                    manager = ui._node_manager
                    camera_match = _LIVE_CAMERA_PATH_RE.fullmatch(path)
                    try:
                        if path == "/api/live/pose":
                            payload = manager.live_pose()
                        elif path == "/api/live/card":
                            payload = manager.live_card()
                        elif camera_match is not None:
                            payload = manager.live_camera(unquote(camera_match.group(1)))
                        else:
                            self._send_json(404, {"ok": False, "error": "not found"})
                            return
                    except KeyError:
                        self._send_json(404, {"ok": False, "error": "camera not found"})
                        return
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": str(exc)})
                        return
                    self._send_json(200, payload)
                    return

                match = _PREVIEW_PATH_RE.fullmatch(path)
                if match is not None:
                    camera_id = unquote(match.group(1))
                    try:
                        jpeg = ui._get_preview_bytes(camera_id)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": str(exc)})
                        return
                    if jpeg is None:
                        self._send_no_content()
                    else:
                        self._send_bytes(200, "image/jpeg", jpeg)
                    return

                self._send_json(404, {"ok": False, "error": "not found"})

            def do_POST(self) -> None:
                if not self._check_local_lan_client():
                    return
                path = urlparse(self.path).path
                routes = {
                    "/api/rig": ui._handle_post_rig,
                    "/api/hero": ui._handle_post_hero,
                    "/api/calibrate/correspondences": ui._handle_post_calibrate_correspondences,
                    "/api/calibrate/floor_corners": ui._handle_post_calibrate_floor_corners,
                    "/api/streams": ui._handle_post_streams,
                    "/api/node/start": ui._handle_post_node_start,
                    "/api/node/stop": ui._handle_post_node_stop,
                    "/api/relay/start": ui._handle_post_relay_start,
                    "/api/relay/stop": ui._handle_post_relay_stop,
                }
                if ui._node_manager is not None and ui._node_manager.is_camera_node:
                    origin = self.headers.get("Origin")
                    host = self.headers.get("Host", "").lower()
                    if origin and origin.lower() not in (f"http://{host}", f"https://{host}"):
                        self._send_json(
                            403, {"ok": False, "error": "Open the Camera PC panel first."}
                        )
                        return
                    routes["/api/camera/profile"] = ui._handle_post_camera_profile
                handler_fn = routes.get(path)
                if handler_fn is None:
                    self._send_json(404, {"ok": False, "error": "not found"})
                    return

                is_node_route = path.startswith(("/api/node/", "/api/relay/", "/api/camera/"))
                try:
                    body = self._read_json_body(allow_empty=is_node_route)
                    if (
                        path.startswith("/api/relay/")
                        and isinstance(body, dict)
                        and body.get("setup") is not None
                        and self.client_address[0] != "127.0.0.1"
                    ):
                        self._send_json(403, {
                            "ok": False,
                            "error": "Open the local control panel on the Player PC (127.0.0.1).",
                        })
                        return
                    result = handler_fn(body)
                except (ValueError, KeyError, TypeError, FileNotFoundError) as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    if is_node_route:
                        self._send_json(400, {"ok": False, "error": str(exc)})
                    else:
                        self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return

                self._send_json(200, result)

        return _RequestHandler

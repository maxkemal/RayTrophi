#include "PlayerOperatorWidgets.h"
#include "../Atmosphere/StudioAtmosphere.h"
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <initializer_list>
#include <string_view>
#include <utility>

namespace PlayerConsole {
namespace {
struct Panel {
    bool studio = false;
    std::string error;
    rtapi::Result dispatch(const std::string& operation, const json& config, json& out) {
#ifndef RT_PLAYER
        if (studio) {
            return rtapi::studioAtmosphere(operation.substr(sizeof("atmosphere.") - 1),
                                           config, out);
        }
#endif
        return rtapi::playerOperator(operation, config, out);
    }
    json values;
    json preview = json::object();
    json patch = json::object();
    json savedField;
    json beforeFieldLoad;
    std::string fieldFeedback;
    double next = 0;
    double messageUntil = 0;
    std::string project;
    char profile[97]{};
    std::string pending;
    std::string target;
    std::string feedback;
    double feedbackUntil = 0;

    float reading(const char* key) const {
        return preview.value(key, values.at(key).get<float>());
    }

    bool invoke(const char* operation) {
        json output;
        const auto result = dispatch(operation, patch, output);
        patch = json::object();
        if (!result.ok) {
            if (studio) {
                error = result.error;
            } else {
                ui.error = result.error;
            }
            return false;
        }
        if (std::string_view(operation) != "atmosphere.status") {
            error.clear();
        }
        values = std::move(output);
        next = ImGui::GetTime() + .20;
        return true;
    }
};

void number(Panel& page, const char* key, const char* title, float lo, float hi,
            const char* format, bool integer = false, ImGuiSliderFlags flags = 0) {
    ImGui::PushID(key);
    wrapped(title);
    ImGui::SetNextItemWidth(-1.f);
    auto* store = ImGui::GetStateStorage();
    const ImGuiID id = ImGui::GetID("draft");
    const ImGuiID editing = ImGui::GetID("held");
    float value = store->GetBool(editing) ? store->GetFloat(id) : page.values.at(key).get<float>();
    bool changed;
    if (integer) {
        int i = static_cast<int>(value);
        changed = ImGui::SliderInt("##number", &i, static_cast<int>(lo), static_cast<int>(hi),
                                   format, ImGuiSliderFlags_AlwaysClamp);
        value = static_cast<float>(i);
    } else {
        changed = ImGui::SliderFloat("##number", &value, lo, hi, format,
                                     ImGuiSliderFlags_AlwaysClamp | flags);
    }
    const bool active = ImGui::IsItemActive();
    if (active && !ImGui::IsKeyPressed(ImGuiKey_Escape)) {
        page.preview[key] = value;
    }
    if (changed) {
        store->SetFloat(id, value);
    }
    if ((changed && !active) || ImGui::IsItemDeactivatedAfterEdit()) {
        if (!ImGui::IsKeyPressed(ImGuiKey_Escape)) {
            page.patch[key] = integer ? json(static_cast<int>(value)) : json(value);
        }
    }
    store->SetBool(editing, active && (changed || store->GetBool(editing)));
    ImGui::PopID();
}

void toggle(Panel& page, const char* key, const char* name) {
    bool value = page.values.at(key).get<bool>();
    ImGui::PushID(key);
    if (ImGui::Checkbox(name, &value)) {
        page.patch[key] = value;
    }
    ImGui::PopID();
}

struct Option {
    const char* key;
    const char* title;
};

void choice(Panel& page, const char* key, const char* title, std::initializer_list<Option> options) {
    const auto selected = page.values.at(key).get<std::string>();
    const char* preview = selected.c_str();
    for (const auto& item : options) {
        if (selected == item.key) {
            preview = item.title;
        }
    }
    ImGui::PushID(key);
    wrapped(title);
    ImGui::SetNextItemWidth(-1.f);
    if (ImGui::BeginCombo("##options", preview)) {
        for (const auto& item : options) {
            if (ImGui::Selectable(item.title, selected == item.key, 0, ImVec2(0, ui.touch_min))) {
                page.patch[key] = item.key;
            }
            if (selected == item.key) {
                ImGui::SetItemDefaultFocus();
            }
        }
        ImGui::EndCombo();
    }
    ImGui::PopID();
}

void panorama(const Panel& page, ImDrawList* draw, ImVec2 p, float width, float h) {
    const auto& v = page.values;
    const float cover = page.reading("coverage");
    const bool storm = v.at("storm_enabled").get<bool>() && page.reading("storm_intensity") > 0;
    const float rain = page.reading("rain_mm_h");
    const float wind = page.reading("wind_mps");
    const float floor = h - ImGui::GetFontSize() - S(12);
    const float top = ImGui::GetFontSize() + S(16);
    const float room = floor - top;
    draw->PushClipRect(add(p, 0, top), add(p, width, floor), true);
    // Two ridges give the height and fog controls a stable visual reference.
    for (int layer = 0; layer < 2; ++layer) {
        const auto ridge = [&](int i) {
            float t = i / 56.f;
            float y = .77f + layer * .12f + .085f * std::sin(13 * t + layer)
                + .046f * std::cos(29 * t) + .023f * std::sin(134 * t);
            return add(p, t * width, top + room * y);
        };
        for (int i = 0; i < 56; ++i) {
            const auto a = ridge(i);
            const auto b = ridge(i + 1);
            draw->AddQuadFilled(a, b, ImVec2(b.x, p.y + floor), ImVec2(a.x, p.y + floor),
                layer ? IM_COL32(17, 34, 55, 235) : IM_COL32(56, 77, 101, 210));
        }
    }
    const auto bank = [&](float x, float y, float radius, float rise, ImU32 tint) {
        const auto mid = add(p, x, y);
        draw->AddRectFilled(add(mid, -radius, -rise * .4f), add(mid, radius, rise * .34f),
                            tint, rise * .35f);
        for (int i = -2; i <= 2; ++i) {
            const float r = rise * (.62f - .12f * std::abs(i));
            draw->AddCircleFilled(add(mid, radius * i * .36f, -r * .43f), r, tint);
        }
    };
    const float lift = std::clamp(page.reading("cloud_base_m") / 4500.f, 0.f, 1.f);
    const float thickness = std::sqrt(page.reading("cloud_thickness_m") / 15000.f);
    const float rise = room * (.09f + .24f * thickness + .06f * page.reading("cloud_type"));
    const float base = top + room * (.43f - .18f * lift);
    const int count = int(std::ceil(cover * 7));
    for (int i = 0; i < count; ++i) {
        const float x = width * ((i * 3 + 1) % 7 + .5f) / 7;
        bank(x, base + S(5) * std::sin(i * 4.f), width * (.034f + cover * .06f),
             rise, IM_COL32(168, 196, 216, 255));
    }
    if (v.at("low_enabled").get<bool>()) {
        const float amount = page.reading("low_coverage");
        for (int i = 0; i < int(std::ceil(4 * amount)); ++i) {
            bank(width * (.13f + .25f * i), top + room * .58f, width * .12f,
                 S(5) + S(8) * amount, IM_COL32(108, 146, 170, 255));
        }
    }
    if (storm) {
        const float r = width * std::clamp(page.reading("storm_radius_m") / 10000.f, .08f, .32f);
        bank(width * .72f, base, r, room * (.15f + .17f * page.reading("storm_intensity")),
             IM_COL32(51, 60, 90, 255));
    }
    if (rain > 0) {
        const bool snow = v.at("form") == "snow";
        const int drops = int(width / S(8) * std::min(1.f, std::sqrt(rain / 32.f))) + 1;
        for (int i = 0; i < drops; ++i) {
            const auto q = add(p, width * std::fmod(.618034f * i + .13f, 1.f),
                               base + room * (.08f + .43f * ((i * 47) % 101) / 101.f));
            if (snow) {
                draw->AddCircleFilled(q, S(1.6f), ink);
            } else {
                draw->AddLine(q, add(q, S(wind * .24f), S(9)), IM_COL32(158, 224, 255, 200), S(1.4f));
            }
        }
    }
    if (storm && page.reading("lightning_per_minute") > 0 && page.reading("lightning_intensity") > 0) {
        const auto a = add(p, width * .73f, base);
        const ImVec2 bolt[] = {a, add(a, -S(10), S(19)), add(a, S(1), S(16)),
                              add(a, -S(12), S(40))};
        draw->AddPolyline(bolt, 4, IM_COL32(198, 179, 255, 100), 0, S(7));
        draw->AddPolyline(bolt, 4, ink, 0, S(2));
    }
    if (v.at("valley_enabled").get<bool>() || page.reading("fog_density") > 0) {
        float valley = v.at("valley_enabled").get<bool>() ?
            page.reading("valley_fog") * page.reading("valley_strength") : 0.f;
        int alpha = int(175 * std::min(1.f, valley * .5f + page.reading("fog_density") * 40));
        const auto haze = IM_COL32(189, 220, 224, alpha);
        const float depth = room * (.28f + .4f * page.reading("valley_lift"));
        draw->AddRectFilledMultiColor(add(p, 0, floor - depth), add(p, width, floor),
                                      0, 0, haze, haze);
    }
    draw->PopClipRect();
}

void skyControls(Panel& page, float width) {
    struct Track {
        const char* key;
        const char* title;
        float lo, hi;
        const char* format;
        ImU32 tint;
    };
    const auto blue = IM_COL32(122, 204, 255, 255);
    const Track tracks[] = {
        {"coverage", tr("player.atm.skycover", "Clouds"), 0, 1, "%.2f", blue},
        {"cloud_thickness_m", tr("player.atm.skydepth", "Thickness"), 10, 15000, "%.0f m", blue},
        {"wind_mps", tr("player.atm.skywind", "Wind"), 0, 60, "%.1f m/s", mint},
        {"rain_mm_h", tr("player.atm.skyrain", "Rain"), 0, 200, "%.1f mm/h", blue},
        {"valley_fog", tr("player.atm.skyfog", "Fog"), 0, 1, "%.2f", muted},
        {"lightning_per_minute", tr("player.atm.skyflash", "Lightning"), 0, 60, "%.1f / min", violet}
    };
    const float unit = std::max(S(114), ImGui::GetFontSize() * 7.4f);
    const int count = width >= unit * 6 ? 6 : width >= unit * 3 ? 3 : width >= unit * 2 ? 2 : 1;
    if (ImGui::BeginTable("##sky_tracks", count, ImGuiTableFlags_SizingStretchSame)) {
        ImGui::PushID("quick");
        for (const auto& t : tracks) {
            ImGui::TableNextColumn();
            ImGui::PushStyleColor(ImGuiCol_SliderGrab, t.tint);
            number(page, t.key, t.title, t.lo, t.hi, t.format);
            ImGui::PopStyleColor();
        }
        ImGui::PopID();
        ImGui::EndTable();
    }
}

void skyDial(Panel& page) {
    const auto& v = page.values;
    const float width = ImGui::GetContentRegionAvail().x;
    if (width < S(108)) {
        return;
    }
    const float h = S(157) + 2 * ImGui::GetFontSize();
    const auto p = ImGui::GetCursorScreenPos();
    const auto id = ImGui::GetID("solar_scrub");
    const float margin = S(13);
    const float span = width - margin * 2;
    const bool enabled = v.at("nishita").get<bool>();
    ImGui::BeginDisabled(!enabled);
    ImGui::InvisibleButton("##solar", ImVec2(width, h), ImGuiButtonFlags_EnableNav);
    auto* storage = ImGui::GetStateStorage();
    float hour = v.at("hour").get<float>();
    if (ImGui::IsItemActive() && ImGui::IsMouseDown(0)) {
        hour = 24 * std::clamp((ImGui::GetMousePos().x - p.x - margin) / span, 0.f, .9999f);
        storage->SetFloat(id, hour);
    }
    if (ImGui::IsItemDeactivated() && ImGui::IsMouseReleased(0)) {
        page.patch["hour"] = storage->GetFloat(id, hour);
    }
    if (ImGui::IsItemFocused() && enabled) {
        const int delta = int(ImGui::IsKeyPressed(ImGuiKey_RightArrow)) -
                          int(ImGui::IsKeyPressed(ImGuiKey_LeftArrow));
        if (delta != 0) {
            page.patch["hour"] = std::fmod(hour + 24.f + delta / 12.f, 24.f);
        }
    }
    const bool focus = ImGui::IsItemFocused() || ImGui::IsItemHovered();
    ImGui::EndDisabled();
    auto* draw = ImGui::GetWindowDrawList();
    const auto night = IM_COL32(16, 26, 50, 255);
    const auto day = IM_COL32(44, 103, 137, 255);
    const auto horizon = IM_COL32(199, 119, 82, 255);
    const auto amber = IM_COL32(255, 209, 128, 255);
    const auto dusk = IM_COL32(60, 49, 77, 255);
    for (int i = 0; i < 4; ++i) {
        const ImU32 top[] = {night, dusk, day, dusk, night};
        const ImU32 base[] = {night, horizon, day, horizon, night};
        draw->AddRectFilledMultiColor(add(p, width * i / 4, 0), add(p, width * (i + 1) / 4, h),
                                      top[i], top[i + 1], base[i + 1], base[i]);
    }
    panorama(page, draw, p, width, h);
    page.preview.clear();
    const auto point = [&](float t) {
        return add(p, margin + span * t, h * .56f + S(36) * std::cos(t * 6.2831853f));
    };
    draw->AddLine(add(p, margin, h * .56f), add(p, width - margin, h * .56f),
                  IM_COL32(255,255,255,80));
    for (int i = 0; i < 72; ++i) {
        draw->AddLine(point(i / 72.f), point((i + 1) / 72.f),
                      i >= 18 && i < 54 ? amber : muted, S(1.6f));
    }
    const auto marker = point(hour / 24.f);
    draw->AddCircleFilled(marker, S(11), IM_COL32(255, 219, 130, 48));
    draw->AddCircleFilled(marker, S(6), hour >= 6 && hour <= 18 ? amber : ink);
    char time[32];
    const int minutes = static_cast<int>(hour * 60 + .5f) % 1440;
    std::snprintf(time, sizeof(time), "%02d:%02d", minutes / 60, minutes % 60);
    draw->AddText(add(p, margin, S(10)), ink, time);
    if (width > S(245)) {
        char weather[80];
        std::snprintf(weather, sizeof(weather), "%.1f m/s    %.1f mm/h",
                      page.reading("wind_mps"), page.reading("rain_mm_h"));
        const float x = width - margin - ImGui::CalcTextSize(weather).x;
        if (x > margin + ImGui::CalcTextSize(time).x + S(8)) {
            draw->AddText(add(p, x, S(10)), ink, weather);
        }
    }
    for (int i = 0; i < 5; ++i) {
        if (width < S(185) && (i % 2)) {
            continue;
        }
        const char* ticks[] = {"00", "06", "12", "18", "24"};
        const float x = margin + span * i / 4 - ImGui::CalcTextSize(ticks[i]).x * .5f;
        draw->AddText(add(p, x, h - ImGui::GetFontSize() - S(5)), ink, ticks[i]);
    }
    if (focus) {
        draw->AddRect(p, add(p, width, h), mint, 0, 0, S(2));
    }
    skyControls(page, width);
    if (page.preview.contains("valley_fog") && !v.at("valley_enabled").get<bool>()) {
        wrapped(tr("player.atm.fogoff", "Fog is off. Enable valley fog in Clouds & fog."));
    }
    if (page.preview.contains("lightning_per_minute") && !v.at("storm_enabled").get<bool>()) {
        wrapped(tr("player.atm.sequencehint", "Lightning needs an active storm cell. Set one up in Storm first."));
    }
}

template<class Left, class Right>
void columns(Left left, Right right) {
    if (ImGui::GetContentRegionAvail().x >= S(540)) {
        if (ImGui::BeginTable("##atmosphere_grid", 2, ImGuiTableFlags_SizingStretchSame)) {
            ImGui::TableNextColumn();
            left();
            ImGui::TableNextColumn();
            right();
            ImGui::EndTable();
        }
    } else {
        left();
        ImGui::Separator();
        right();
    }
}

void sunlight(Panel& p) {
    if (!p.values.at("nishita").get<bool>()) {
        wrapped(tr("player.atm.nishita", "Sun controls require a Nishita sky."));
        return;
    }
    columns([&] {
        label(tr("player.atm.orbit", "DAY CYCLE"), mint);
        toggle(p, "cycle", tr("player.atm.run", "Run clock"));
        number(p, "hour", tr("player.atm.hour", "Local solar time"), 0, 24, "%.3f h");
        number(p, "day_minutes", tr("player.atm.duration", "Full day in minutes"), 1, 1440, "%.1f");
        number(p, "peak", tr("player.atm.peak", "Noon elevation"), 1, 90, "%.1f°");
        number(p, "noon_azimuth", tr("player.atm.noon", "Noon azimuth"), 0, 360, "%.1f°");
    }, [&] {
        label(tr("player.atm.sun", "SUN"), mint);
        number(p, "sun_intensity", tr("player.atm.energy", "Daylight intensity"), 0, 100, "%.2f");
        number(p, "sun_elevation", tr("player.atm.height", "Elevation"), -90, 90, "%.2f°");
        number(p, "sun_azimuth", tr("player.atm.bearing", "Azimuth"), 0, 360, "%.2f°");
        wrapped(tr("player.atm.hint", "Drag the sky to change time. Manual angles pause the clock."));
    });
}

void surfaceField(Panel& p) {
    if (!ImGui::CollapsingHeader(tr("player.atm.field", "Local surface"))) {
        return;
    }
    const auto& info = p.values.at("surface_field");
    if (!info.at("active").get<bool>()) {
        wrapped(tr("player.atm.field_off", "Enable a surface and run the simulation."));
        return;
    }
    const auto& center = info.at("center");
    bool objects = info.value("object_snow_enabled", true);
    if (ImGui::Checkbox(tr("player.atm.object_snow", "Snow on objects"), &objects)) {
        json result;
        const auto reply = p.dispatch("atmosphere.field_object_snow", {{"enabled", objects}},
                                      result);
        p.fieldFeedback = reply.ok ? "" : reply.error;
        p.next = 0;
    }
    ImGui::TextWrapped("XZ %.1f / %.1f m   %d Hz", center[0].get<float>(),
                       center[1].get<float>(), info.at("update_hz").get<int>());
    wrapped(tr("player.atm.field_help",
        "Session snapshot. Loading affects only overlapping ground cells."));
    const auto capture = [&](json& target) {
        json result;
        const auto reply = p.dispatch("atmosphere.field_capture", json::object(), result);
        if (!reply.ok) {
            p.fieldFeedback = reply.error;
            return false;
        }
        target = std::move(result);
        return true;
    };
    const auto restore = [&](const json& data) {
        json result;
        const auto reply = p.dispatch("atmosphere.field_restore", data, result);
        p.fieldFeedback = reply.ok ? tr("player.atm.field_done", "Surface restored.") : reply.error;
        return reply.ok;
    };
    if (action(tr("player.atm.field_save", "Capture surface"), ImVec2(-1, 36)) &&
        capture(p.savedField)) {
        p.fieldFeedback = tr("player.atm.field_saved", "Surface captured for this session.");
    }
    ImGui::BeginDisabled(p.savedField.is_null());
    if (action(tr("player.atm.field_load", "Load surface"), ImVec2(-1, 36))) {
        json before;
        if (capture(before) && restore(p.savedField)) {
            p.beforeFieldLoad = std::move(before);
        }
    }
    ImGui::EndDisabled();
    ImGui::BeginDisabled(p.beforeFieldLoad.is_null());
    if (action(tr("player.atm.field_undo", "Undo surface load"), ImVec2(-1, 36)) &&
        restore(p.beforeFieldLoad)) {
        p.beforeFieldLoad = nullptr;
    }
    ImGui::EndDisabled();
    if (!p.fieldFeedback.empty()) {
        wrapped(p.fieldFeedback.c_str());
    }
}

void weather(Panel& p) {
    if (!p.values.at("storm_enabled").get<bool>()) {
        wrapped(tr("player.atm.sequencehint", "Lightning needs an active storm cell. Set one up in Storm first."));
    }
    if (p.values["timeline"].empty()) {
        if (action(tr("player.atm.storm", "Preview a storm over 90 seconds"), ImVec2(-1, 38))) {
            p.patch["timeline"] = json::array({
                {{"at_s", 30}, {"coverage", .72}, {"wind_mps", 6.0}, {"rain_mm_h", 3.0}},
                {{"at_s", 60}, {"coverage", .91}, {"wind_mps", 11.0}, {"rain_mm_h", 18.0},
                 {"lightning_per_minute", 4.0}},
                {{"at_s", 90}, {"coverage", p.values["coverage"]}, {"wind_mps", p.values["wind_mps"]},
                 {"rain_mm_h", p.values["rain_mm_h"]},
                 {"lightning_per_minute", p.values["lightning_per_minute"]}}
            });
        }
    } else {
        const double total = p.values["timeline"].back().at("at_s").get<double>();
        const double elapsed = p.values.at("elapsed_s").get<double>();
        ImGui::ProgressBar(static_cast<float>(elapsed / total), ImVec2(-1, S(7)), "");
        wrapped(tr("player.atm.playing", "A weather sequence is running. Editing weather stops it."));
        if (action(tr("player.atm.stop", "Stop sequence"))) {
            p.patch["timeline"] = json::array();
        }
    }
    columns([&] {
        label(tr("player.atm.air", "AIR"), mint);
        number(p, "temperature_c", tr("player.atm.temp", "Sea level temperature"), -60, 60, "%.1f °C");
        number(p, "wind_mps", tr("player.atm.wind", "Wind speed"), 0, 60, "%.1f m/s");
        number(p, "wind_angle", tr("player.atm.direction", "Wind direction"), 0, 360, "%.1f°");
        number(p, "fog_density", tr("player.atm.fog", "Ground fog density"),
               0, .1f, "%.5f", false, ImGuiSliderFlags_Logarithmic);
    }, [&] {
        label(tr("player.atm.rainfall", "PRECIPITATION"), mint);
        choice(p, "form", tr("player.atm.form", "Precipitation type"), {
            {"auto", tr("player.atm.climate", "Follow climate")},
            {"rain", tr("player.atm.rain", "Rain")}, {"snow", tr("player.atm.snow", "Snow")},
            {"drizzle", tr("player.atm.drizzle", "Drizzle")}, {"sleet", tr("player.atm.sleet", "Sleet")},
            {"hail", tr("player.atm.hail", "Hail")}});
        number(p, "rain_mm_h", tr("player.atm.rate", "Precipitation rate"), 0, 200, "%.1f mm/h");
        toggle(p, "auto_surface", tr("player.atm.dry", "Accumulate and dry"));
        ImGui::BeginDisabled(p.values.at("auto_surface").get<bool>());
        choice(p, "surface", tr("player.atm.surface", "Surface"), {
            {"none", tr("player.atm.bare", "Bare")}, {"wet", tr("player.atm.wet", "Wet")},
            {"snow", tr("player.atm.snow", "Snow")}, {"dust", tr("player.atm.dust", "Dust")}});
        number(p, "amount", tr("player.atm.amount", "Amount"), 0, 1, "%.2f");
        ImGui::EndDisabled();
        if (p.values.at("surface") == "snow" || p.values.at("form") == "snow") {
            const float ground = p.values.at("ground_temperature_c").get<float>();
            ImGui::TextWrapped("%s %.1f °C", tr("player.atm.ground", "Ground air"), ground);
            if (ground > 0.0f) {
                wrapped(tr("player.atm.thaw",
                    "Snow thaws from 0 to 2 °C. Lower the air temperature for full cover."));
            }
        }
    });
    if (p.values.at("shelter_material_id").get<int>() < 0) {
        wrapped(tr("player.atm.shelter", "No roof map. Surface effects also reach interiors."));
    }
    surfaceField(p);
}

void lensWeather(Panel& p) {
    if (!p.values.contains("lens_weather")) {
        wrapped(tr("player.atm.no_camera", "Select a camera to edit lens weather."));
        return;
    }
    Panel lens;
    if (p.values.value("lens_orthographic", false)) {
        wrapped(tr("player.atm.lens_ortho", "Use a perspective camera to see lens weather."));
    }
    lens.values = p.values.at("lens_weather");
    const auto camera = p.values.at("lens_camera").get<std::uint64_t>();
    ImGui::PushID(std::to_string(camera).c_str());
    toggle(lens, "enabled", tr("player.atm.lens_enable", "Follow precipitation"));
    wrapped(tr("player.atm.lens_help",
        "Rain, snow and ice follow the active camera and climate. Changes last for this session."));
    if (lens.values.at("enabled").get<bool>() && p.values.at("rain_mm_h") == 0) {
        wrapped(tr("player.atm.lens_dry", "No base precipitation. Set a rate in Weather."));
    }
    columns([&] {
        choice(lens, "coating", tr("player.atm.coating", "Lens coating"), {
            {"bare", tr("player.atm.uncoated", "Uncoated")},
            {"hydrophobic", tr("player.atm.hydrophobic", "Water repellent")}});
        number(lens, "diameter_mm", tr("player.atm.diameter", "Lens diameter"),
               10, 200, "%.1f mm");
        number(lens, "hood_deg", tr("player.atm.hood", "Hood angle"), 0, 89, "%.1f°");
    }, [&] {
        ImGui::BeginDisabled(!lens.values.at("enabled").get<bool>());
        if (action(tr("player.atm.lens_clear", "Clear lens"), ImVec2(-1, 38))) {
            p.invoke("atmosphere.lens_clear");
        }
        ImGui::EndDisabled();
        ImGui::BeginDisabled(!p.values.value("can_undo_lens", false));
        if (action(tr("player.atm.lens_undo", "Undo lens edit"), ImVec2(-1, 38))) {
            p.invoke("atmosphere.lens_undo");
        }
        ImGui::EndDisabled();
        wrapped(tr("player.atm.lens_history",
            "Clearing removes drops and ice. Undo restores settings only."));
    });
    ImGui::PopID();
    if (!lens.patch.empty()) {
        ui.error.clear();
        p.patch = std::move(lens.patch);
        p.invoke("atmosphere.lens_set");
    }
}

void layers(Panel& p) {
    columns([&] {
        label(tr("player.atm.deck", "MAIN CLOUDS"), mint);
        number(p, "coverage", tr("player.atm.cover", "Cloud coverage"), 0, 1, "%.2f");
        number(p, "cloud_base_m", tr("player.atm.base", "Cloud base"), -500, 20000, "%.0f m");
        number(p, "cloud_thickness_m", tr("player.atm.depth", "Thickness"),
               10, 15000, "%.0f m", false, ImGuiSliderFlags_Logarithmic);
        number(p, "cloud_type", tr("player.atm.shape", "Stratus to thunderhead"), 0, 1, "%.2f");
        toggle(p, "low_enabled", tr("player.atm.second", "Second cloud layer"));
        number(p, "low_base_m", tr("player.atm.lowbase", "Second layer base"), -500, 20000, "%.0f m");
        number(p, "low_thickness_m", tr("player.atm.lowdepth", "Second layer thickness"),
               10, 15000, "%.0f m", false, ImGuiSliderFlags_Logarithmic);
        number(p, "low_coverage", tr("player.atm.lowcover", "Second layer coverage"), 0, 1, "%.2f");
        wrapped(tr("player.atm.separate", "Keep active layers apart. Disable a layer to move it past another."));
    }, [&] {
        label(tr("player.atm.valley", "VALLEY FOG"), mint);
        toggle(p, "valley_enabled", tr("player.atm.manualfog", "Enable valley fog"));
        number(p, "valley_fog", tr("player.atm.bank", "Fog amount"), 0, 1, "%.2f");
        number(p, "valley_lift", tr("player.atm.lift", "Fog lift"), 0, 1, "%.2f");
        number(p, "valley_strength", tr("player.atm.strength", "Fog strength"), 0, 10, "%.2f");
        wrapped(tr("player.atm.foghelp", "Editing valley fog switches it to manual control."));
    });
}

void stormMap(Panel& p) {
    const auto& v = p.values;
    if (!v.contains("observer_xz")) {
        return;
    }
    const float width = ImGui::GetContentRegionAvail().x;
    const float height = std::min(S(174), width);
    if (height < S(106)) {
        return;
    }
    const auto corner = ImGui::GetCursorScreenPos();
    const auto origin = add(corner, width * .5f, height * .5f);
    const float ox = v.at("observer_xz").at(0).get<float>();
    const float oz = v.at("observer_xz").at(1).get<float>();
    float x = p.reading("storm_x");
    float z = p.reading("storm_z");
    const float radius = p.reading("storm_radius_m");
    const float range = std::max(3500.f, std::hypot(x - ox, z - oz) + radius);
    const float units = range / (height * .44f);
    ImGui::InvisibleButton("##storm_map", ImVec2(width, height), ImGuiButtonFlags_EnableNav);
    const bool focus = ImGui::IsItemFocused();
    auto* store = ImGui::GetStateStorage();
    const auto moving = ImGui::GetID("cell_drag");
    if (ImGui::IsItemActivated()) {
        store->SetBool(moving, ImGui::IsMouseDown(0));
    }
    if (ImGui::IsKeyPressed(ImGuiKey_Escape)) {
        store->SetBool(moving, false);
    }
    bool commit = false;
    if (store->GetBool(moving) && (ImGui::IsItemActive() || ImGui::IsItemDeactivated())) {
        const auto pointer = ImGui::GetMousePos();
        x = ox + (std::clamp(pointer.x, corner.x, corner.x + width) - origin.x) * units;
        z = oz + (std::clamp(pointer.y, corner.y, corner.y + height) - origin.y) * units;
        commit = ImGui::IsItemDeactivated() && ImGui::IsMouseReleased(0);
    } else if (focus) {
        const int dx = int(ImGui::IsKeyPressed(ImGuiKey_RightArrow)) -
                       int(ImGui::IsKeyPressed(ImGuiKey_LeftArrow));
        const int dz = int(ImGui::IsKeyPressed(ImGuiKey_DownArrow)) -
                       int(ImGui::IsKeyPressed(ImGuiKey_UpArrow));
        x += dx * 50.f;
        z += dz * 50.f;
        commit = dx || dz;
    }
    if (commit) {
        p.patch["storm_x"] = std::clamp(x, -1000000.f, 1000000.f);
        p.patch["storm_z"] = std::clamp(z, -1000000.f, 1000000.f);
    }
    auto* draw = ImGui::GetWindowDrawList();
    const auto end = add(corner, width, height);
    draw->PushClipRect(corner, end, true);
    draw->AddRectFilled(corner, end, panel, S(6));
    for (int i = 1; i <= 3; ++i) {
        draw->AddCircle(origin, height * .15f * i, border, 48);
    }
    draw->AddLine(add(corner, 0, height / 2), add(end, 0, -height / 2), border);
    draw->AddLine(add(corner, width / 2, 0), add(end, -width / 2, 0), border);
    const auto centre = add(origin, (x - ox) / units, (z - oz) / units);
    const float r = std::max(S(4), radius / units);
    draw->AddCircleFilled(centre, r, IM_COL32(166, 147, 255, 50), 48);
    draw->AddCircle(centre, r, violet, 48, S(1.5f));
    draw->AddCircleFilled(centre, S(4), violet);
    const auto& f = v.at("forward_xz");
    const float a = std::atan2(f.at(1).get<float>(), f.at(0).get<float>());
    draw->AddTriangleFilled(add(origin, S(15) * std::cos(a), S(15) * std::sin(a)),
        add(origin, S(7) * std::cos(a + 2.3f), S(7) * std::sin(a + 2.3f)),
        add(origin, S(7) * std::cos(a - 2.3f), S(7) * std::sin(a - 2.3f)), mint);
    char distance[48];
    std::snprintf(distance, sizeof(distance), "%.2f km", std::hypot(x - ox, z - oz) / 1000.f);
    draw->AddText(add(corner, S(8), S(6)), ink, distance);
    if (focus || ImGui::IsItemHovered()) {
        draw->AddRect(corner, end, mint, S(6), 0, S(2));
    }
    draw->PopClipRect();
    wrapped(tr("player.atm.map", "Drag the centre or use arrow keys. The mint marker shows the camera."));
}

void storm(Panel& p) {
    if (!p.values.at("nishita").get<bool>()) {
        wrapped(tr("player.atm.skyneeded", "Switch to a Nishita sky to see lightning."));
    }
    if (action(tr("player.atm.place", "Place storm ahead"), ImVec2(-1, 40), true)) {
        p.patch["storm_preset"] = true;
    }
    wrapped(tr("player.atm.placehelp", "Places the first cell 1.8 km ahead with 12 flashes/min. Rain and sound stay independent."));
    columns([&] {
        label(tr("player.atm.cell", "STORM CELL"), mint);
        stormMap(p);
        toggle(p, "storm_enabled", tr("player.atm.cells", "Enable storms"));
        toggle(p, "storm_column", tr("player.atm.column", "Tower and anvil"));
        number(p, "storm_intensity", tr("player.atm.power", "Cell strength"), 0, 1, "%.2f");
        number(p, "storm_radius_m", tr("player.atm.radius", "Radius"), 200, 30000, "%.0f m",
               false, ImGuiSliderFlags_Logarithmic);
        number(p, "storm_rain", tr("player.atm.widerain", "Rain outside the cell"), 0, 1, "%.2f");
        number(p, "storm_x", tr("player.atm.cellx", "Centre X"), -1000000, 1000000,
               "%.0f m", false, ImGuiSliderFlags_Logarithmic);
        number(p, "storm_z", tr("player.atm.cellz", "Centre Z"), -1000000, 1000000,
               "%.0f m", false, ImGuiSliderFlags_Logarithmic);
    }, [&] {
        label(tr("player.atm.flash", "LIGHTNING"), mint);
        if (!p.values.at("lightning_layer").get<bool>()) {
            wrapped(tr("player.atm.layerneeded", "Enable a cloud layer with positive density for lightning."));
        }
        number(p, "lightning_per_minute", tr("player.atm.bolts", "Flashes per minute"), 0, 60, "%.1f");
        number(p, "lightning_intensity", tr("player.atm.flashpower", "Flash intensity"),
               0, 10000, "%.1f", false, ImGuiSliderFlags_Logarithmic);
        number(p, "ground_fraction", tr("player.atm.strikes", "Ground strike fraction"), 0, 1, "%.2f");
        if (!p.values.at("storm_enabled").get<bool>() || p.values.at("storm_intensity") == 0 ||
            p.values.at("lightning_per_minute") == 0 || p.values.at("lightning_intensity") == 0) {
            wrapped(tr("player.atm.inactive", "Use Place storm ahead to activate a mature cell and lightning."));
        }
        label(tr("player.atm.audio", "THUNDER"), mint);
        const bool audio = p.values.at("thunder_available").get<bool>();
        ImGui::BeginDisabled(!audio);
        toggle(p, "thunder_enabled", tr("player.atm.listen", "Thunder after lightning"));
        number(p, "thunder_gain", tr("player.atm.volume", "Thunder volume"), 0, 4, "%.2f x");
        ImGui::EndDisabled();
        wrapped(audio ? tr("player.atm.delay", "Sound arrives after the flash. Delay depends on distance.")
                      : tr("player.atm.noaudio", "Audio is unavailable in this session."));
    });
}

void persistence(Panel& p) {
    const auto run = [&](const char* op, json request, const char* message) {
        ui.error.clear();
        p.feedback.clear();
        p.patch = std::move(request);
        if (p.invoke(op)) {
            p.feedback = message;
            p.feedbackUntil = ImGui::GetTime() + 5;
        }
        p.pending.clear();
    };
    const auto project = p.values.at("project").get<std::string>();
    const bool playback = p.values.at("has_playback").get<bool>();
    if (!p.values.at("timeline").empty()) {
        wrapped(tr("player.atm.snapshot", "Only the current conditions are saved. The running sequence is not included."));
    }
    if (!p.pending.empty()) {
        const bool projectSave = p.pending == "atmosphere.project_save";
        const bool deleting = p.pending == "atmosphere.profile_delete";
        label(projectSave ? tr("player.atm.saveproject", "Save to project") :
              deleting ? tr("player.atm.delete", "Delete profile") : tr("player.atm.overwrite", "Overwrite profile"), mint);
        wrapped(p.target.c_str());
        if (projectSave && playback) {
            wrapped(tr("player.atm.timelinewarn", "This replaces the existing playback and its timeline with the current conditions."));
        }
        if (action(tr("player.atm.cancel", "Cancel"), ImVec2(-1, 38)) ||
            ImGui::IsKeyPressed(ImGuiKey_Escape)) {
            p.pending.clear();
        } else if (action(tr("player.atm.confirm", "Confirm"), ImVec2(-1, 38), true)) {
            if (projectSave) {
                run("atmosphere.project_save", {{"project", p.target}, {"confirm", true},
                    {"replace_playback", playback}}, tr("player.atm.wrote", "Startup atmosphere saved."));
            } else if (deleting) {
                run("atmosphere.profile_delete", {{"name", p.target}}, tr("player.atm.removed", "Profile deleted."));
            } else {
                run("atmosphere.profile_save", {{"name", p.target}, {"overwrite", true}},
                    tr("player.atm.stored", "Profile saved."));
            }
        }
        return;
    }
    if (ImGui::GetTime() < p.feedbackUntil) {
        wrapped(p.feedback.c_str());
    }
    columns([&] {
        label(tr("player.atm.start", "PROJECT STARTUP"), mint);
        if (p.studio) {
            wrapped(tr("player.atm.startup_hint", "Save normally after updating startup. This replaces the previous playback settings."));
            if (action(tr("player.atm.startup", "Use current cycle and surface"), ImVec2(-1, 40), true)) {
                p.patch = {{"enabled", true}};
                p.invoke("atmosphere.startup");
            }
            if (playback && action(tr("player.atm.clear_playback", "Clear startup playback"), ImVec2(-1, 40))) {
                p.patch = {{"enabled", false}};
                p.invoke("atmosphere.startup");
            }
            return;
        }
        wrapped(project.c_str());
        wrapped(tr("player.atm.projectnote", "Save the current sky and weather as the startup atmosphere."));
        if (action(tr("player.atm.saveproject", "Save to project"), ImVec2(-1, 40), true)) {
            p.pending = "atmosphere.project_save";
            p.target = project;
        }
    }, [&] {
        label(tr("player.atm.library", "MY PROFILES"), mint);
        wrapped(p.studio ? tr("player.atm.session_profiles", "Profiles last for this Studio session. Loading can be undone.") :
            tr("player.atm.shared", "Available across projects on this device. Loading a profile can be undone."));
        const auto& names = p.values.at("profiles");
        if (!names.empty()) {
            ImGui::SetNextItemWidth(-1.f);
            if (ImGui::BeginCombo("##profiles", tr("player.atm.pick", "Choose a profile"))) {
                for (const auto& item : names) {
                    const auto& name = item.get_ref<const std::string&>();
                    ImGui::PushID(name.c_str());
                    if (ImGui::Selectable(name.c_str(), name == p.profile, 0, ImVec2(0, ui.touch_min))) {
                        std::snprintf(p.profile, sizeof(p.profile), "%s", name.c_str());
                    }
                    ImGui::PopID();
                }
                ImGui::EndCombo();
            }
        }
        wrapped(tr("player.atm.name", "Profile name"));
        ImGui::SetNextItemWidth(-1.f);
        ImGui::InputText("##profile_name", p.profile, sizeof(p.profile));
        const std::string name = p.profile;
        const bool exists = std::find(names.begin(), names.end(), name) != names.end();
        ImGui::BeginDisabled(name.empty());
        if (action(exists ? tr("player.atm.overwrite", "Overwrite profile") : tr("player.atm.create", "Save profile"),
                   ImVec2(-1, 38))) {
            if (exists) {
                p.target = name;
                p.pending = "atmosphere.profile_save";
            } else {
                run("atmosphere.profile_save", {{"name", name}}, tr("player.atm.stored", "Profile saved."));
            }
        }
        ImGui::EndDisabled();
        if (exists) {
            if (action(tr("player.atm.load", "Load profile"), ImVec2(-1, 38), true)) {
                run("atmosphere.profile_load", {{"name", name}}, tr("player.atm.loaded", "Profile loaded. Use Undo to return."));
            }
            if (action(tr("player.atm.delete", "Delete profile"), ImVec2(-1, 38))) {
                p.pending = "atmosphere.profile_delete";
                p.target = name;
            }
        }
    });
}

void quality(Panel& p) {
    choice(p, "quality", tr("player.atm.preset", "Atmosphere quality"), {
        {"scene", tr("player.atm.scene", "As authored")}, {"auto", tr("player.atm.auto", "Automatic")},
        {"low", tr("player.atm.low", "Low")}, {"medium", tr("player.atm.medium", "Medium")},
        {"high", tr("player.atm.high", "High")}, {"ultra", "Ultra"}, {"custom", tr("player.atm.custom", "Custom")}});
    columns([&] {
        label(tr("player.atm.raster", "RASTER CLOUDS"), mint);
        number(p, "steps", tr("player.atm.samples", "Ray steps"), 16, 128, "%d", true);
        number(p, "divisor", tr("player.atm.scale", "Cloud resolution"), 1, 8, "1 / %d", true);
        number(p, "interleave", tr("player.atm.spread", "Interleave"), 1, 4, "%d", true);
        toggle(p, "near_rain", tr("player.atm.near", "Nearby drops and flakes"));
    }, [&] {
        label(tr("player.atm.rt", "RAY TRACING"), mint);
        number(p, "rt_steps", tr("player.atm.rtsteps", "Cloud steps"), 16, 256, "%d", true);
        number(p, "rt_bounces", tr("player.atm.scatter", "Scattering bounces"), 1, 12, "%d", true);
        number(p, "wind_hz", tr("player.atm.hz", "Foliage updates (0 = every frame)"), 0, 120, "%d Hz", true);
    });
    if (!p.studio && action(tr("player.atm.save", "Save device quality"), ImVec2(-1, 40), true)) {
        ui.error.clear();
        if (p.invoke("atmosphere.save")) {
            p.messageUntil = ImGui::GetTime() + 3;
        }
    }
    if (ImGui::GetTime() < p.messageUntil) {
        wrapped(tr("player.atm.saved", "Quality saved for all games."));
    }
}
} // namespace

void visualMoodPresets(Panel& page, std::string& activePreset) {
    struct MoodPreset {
        const char* id;
        const char* key;
        const char* fallback;
        ImU32 skyTop;
        ImU32 skyBottom;
        ImU32 accent;
        int glyph; // 0=sun, 1=sunset, 2=partly, 3=fog, 4=overcast, 5=rain, 6=storm, 7=night
    };
    static constexpr MoodPreset kPresets[] = {
        {"clear", "player.atm.preset_clear", "Clear Day",
         IM_COL32(42, 108, 196, 255), IM_COL32(138, 196, 240, 255), IM_COL32(255, 226, 130, 255), 0},
        {"golden_hour", "player.atm.preset_golden", "Golden Hour",
         IM_COL32(62, 68, 132, 255), IM_COL32(236, 146, 86, 255), IM_COL32(255, 196, 110, 255), 1},
        {"scattered", "player.atm.preset_scattered", "Scattered",
         IM_COL32(54, 104, 168, 255), IM_COL32(156, 188, 214, 255), IM_COL32(232, 240, 248, 255), 2},
        {"misty_valley", "player.atm.preset_misty", "Misty Valley",
         IM_COL32(72, 92, 116, 255), IM_COL32(174, 190, 202, 255), IM_COL32(204, 224, 232, 255), 3},
        {"overcast", "player.atm.preset_overcast", "Overcast",
         IM_COL32(66, 76, 92, 255), IM_COL32(124, 136, 150, 255), IM_COL32(188, 198, 212, 255), 4},
        {"rainy", "player.atm.preset_rainy", "Rainy",
         IM_COL32(42, 56, 78, 255), IM_COL32(84, 108, 132, 255), IM_COL32(126, 198, 255, 255), 5},
        {"snow", "player.atm.preset_snow", "Snow",
         IM_COL32(113, 144, 171, 255), IM_COL32(201, 223, 242, 255), IM_COL32(255, 255, 255, 255), 8},
        {"storm", "player.atm.preset_storm", "Storm",
         IM_COL32(28, 32, 54, 255), IM_COL32(64, 60, 96, 255), IM_COL32(216, 186, 255, 255), 6},
        {"clear_night", "player.atm.preset_night", "Clear Night",
         IM_COL32(12, 18, 38, 255), IM_COL32(30, 46, 82, 255), IM_COL32(218, 232, 255, 255), 7},
    };
    const float avail = ImGui::GetContentRegionAvail().x;
    const float minCard = std::max(S(145), 9.5f * ImGui::GetFontSize());
    const int cols = avail >= 4 * minCard ? 4 : (avail >= 2 * minCard ? 2 : 1);
    const float cardH = S(58);
    label(tr("player.atm.mood_presets", "ATMOSPHERE PRESETS"), mint);
    if (ImGui::BeginTable("##atm_mood_cards", cols, ImGuiTableFlags_SizingStretchSame)) {
        for (const auto& preset : kPresets) {
            ImGui::TableNextColumn();
            const ImVec2 pos = ImGui::GetCursorScreenPos();
            const float w = std::max(1.0f, ImGui::GetContentRegionAvail().x);
            const std::string btnId = std::string("##mood_") + preset.id;
            if (ImGui::InvisibleButton(btnId.c_str(), ImVec2(w, cardH), ImGuiButtonFlags_EnableNav)) {
                page.patch = {{"name", preset.id}};
                if (page.invoke("atmosphere.preset")) {
                    activePreset = preset.id;
                }
            }
            const bool active = activePreset == preset.id;
            const bool hovered = ImGui::IsItemHovered() || ImGui::IsItemFocused();
            auto* draw = ImGui::GetWindowDrawList();
            const ImVec2 end = add(pos, w, cardH);
            draw->AddRectFilled(pos, end, panel, S(10));
            // Left visual sky gradient swatch
            const float swatchW = S(36);
            const ImVec2 sw0 = add(pos, S(6), S(6));
            const ImVec2 sw1 = add(pos, S(6) + swatchW, cardH - S(6));
            draw->AddRectFilledMultiColor(sw0, sw1, preset.skyTop, preset.skyTop,
                                          preset.skyBottom, preset.skyBottom);
            draw->AddRect(sw0, sw1, IM_COL32(255, 255, 255, 36), S(5), 0, 1.0f);
            // Tiny weather glyph inside swatch
            const ImVec2 gc = ImVec2((sw0.x + sw1.x) * 0.5f, (sw0.y + sw1.y) * 0.5f);
            if (preset.glyph == 0 || preset.glyph == 1) {
                draw->AddCircleFilled(gc, S(6.5f), preset.accent, 18);
            } else if (preset.glyph == 7) {
                draw->AddCircleFilled(gc, S(6.0f), preset.accent, 18);
                draw->AddCircleFilled(add(gc, S(2.8f), -S(1.8f)), S(5.0f), preset.skyTop, 18);
            } else if (preset.glyph == 3) {
                for (int i = -1; i <= 1; ++i) {
                    draw->AddLine(add(gc, -S(9), i * S(4.5f)), add(gc, S(9), i * S(4.5f)),
                                  preset.accent, S(2.0f));
                }
            } else {
                draw->AddCircleFilled(add(gc, -S(4), -S(1)), S(5.5f), preset.accent, 14);
                draw->AddCircleFilled(add(gc, S(3.5f), -S(2.5f)), S(6.0f), preset.accent, 14);
                draw->AddRectFilled(add(gc, -S(8), -S(1)), add(gc, S(8), S(4.5f)), preset.accent, S(3));
                if (preset.glyph == 5) {
                    draw->AddLine(add(gc, -S(4), S(6)), add(gc, -S(6), S(12)), IM_COL32(130, 210, 255, 240), S(1.6f));
                    draw->AddLine(add(gc, S(2), S(6)), add(gc, 0, S(12)), IM_COL32(130, 210, 255, 240), S(1.6f));
                } else if (preset.glyph == 8) {
                    for (int i = -1; i <= 1; ++i) {
                        draw->AddCircleFilled(
                            add(gc, static_cast<float>(i) * S(6.0f), S(i ? 8.0f : 12.0f)),
                            S(1.7f), preset.accent);
                    }
                } else if (preset.glyph == 6) {
                    draw->AddLine(add(gc, S(1), S(4)), add(gc, -S(3), S(10)), IM_COL32(255, 232, 130, 255), S(2.0f));
                    draw->AddLine(add(gc, -S(3), S(10)), add(gc, S(2), S(15)), IM_COL32(255, 232, 130, 255), S(2.0f));
                }
            }
            const char* title = tr(preset.key, preset.fallback);
            const float x = S(14) + swatchW;
            const float wrapWidth = std::max(1.0f, w - x - S(4));
            const float textH = ImGui::CalcTextSize(title, nullptr, false, wrapWidth).y;
            draw->PushClipRect(pos, end, true);
            draw->AddText(ImGui::GetFont(), ImGui::GetFontSize(),
                          add(pos, x, std::max(0.0f, (cardH - textH) * 0.5f)),
                          active ? mint : ink, title, nullptr, wrapWidth);
            draw->PopClipRect();
            draw->AddRect(pos, end, active ? mint : (hovered ? violet : border),
                          S(10), 0, active ? 1.8f : 1.0f);
        }
        ImGui::EndTable();
    }
    ImGui::Spacing();
}

static void drawAtmosphere(Panel& page, std::string& activePreset, bool& showAdvanced) {
    const auto project = page.studio ? std::string("studio") : ui.status.value("project", "");
    if (!page.studio && (project.empty() || AppRuntime::playerSceneLoad().presenting())) {
        wrapped(tr("player.atm.open", "Open a game to adjust its atmosphere."));
        return;
    }
    if (page.project != project || ImGui::GetTime() >= page.next) {
        if (page.project != project) {
            page.preview.clear();
            page.savedField = nullptr;
            page.beforeFieldLoad = nullptr;
            page.fieldFeedback.clear();
            page.pending.clear();
            page.feedback.clear();
            page.profile[0] = 0;
            activePreset.clear();
        }
        const auto previous = page.values.is_object() ? page.values.value("studio_revision", 0ull) : 0;
        if (!page.invoke("atmosphere.status")) {
            if (page.studio) {
                wrapped(page.error.c_str());
            }
            return;
        }
        if (page.studio && previous != page.values.value("studio_revision", 0ull)) {
            auto status = std::move(page.values);
            page = Panel{};
            page.studio = true;
            page.values = std::move(status);
            activePreset.clear();
        }
        page.project = project;
    }
    if (page.studio) {
        if (!page.error.empty()) {
            wrapped(page.error.c_str());
        }
        const bool running = page.values.value("preview", false);
        const auto* button = running ? tr("player.atm.pause", "Pause weather") :
                                      tr("player.atm.live", "Live weather");
        if (action(button, ImVec2(-1, 36), running)) {
            page.patch = {{"enabled", !running}};
            page.invoke("atmosphere.preview");
        }
        ImGui::TextWrapped("%.1f s   %.1f C   %.1f mm/h   %.1f m/s",
                           page.values.at("preview_seconds").get<double>(),
                           page.reading("temperature_c"), page.reading("rain_mm_h"),
                           page.reading("wind_mps"));
        wrapped(tr("player.atm.live_hint", "Pause the timeline for live weather. Edits affect the scene. For accumulation, open Weather."));
    } else {
        heading(tr("player.atm.title", "Atmosphere"),
                tr("player.atm.help", "Drag the sky dial or pick a mood card. Open Advanced for detailed controls."));
    }
    if (!page.values["warning"].get_ref<const std::string&>().empty()) {
        wrapped(page.values["warning"].get_ref<const std::string&>().c_str());
    }
    skyDial(page);
    visualMoodPresets(page, activePreset);
    const bool wide = ImGui::GetContentRegionAvail().x >= S(420);
    ImGui::BeginDisabled(!page.values["can_undo"].get<bool>());
    if (action(tr("player.atm.undo", "Undo"), ImVec2(wide ? 112.f : -1.f, 36))) {
        page.invoke("atmosphere.undo");
        activePreset.clear();
    }
    ImGui::EndDisabled();
    if (wide) {
        ImGui::SameLine();
    }
    if (action(tr("player.atm.reset", "Restore scene"), ImVec2(wide ? 148.f : -1.f, 36))) {
        page.invoke("atmosphere.reset");
        activePreset.clear();
    }
    if (wide) {
        ImGui::SameLine();
    }
    const char* advLabel = showAdvanced
        ? tr("player.atm.hide_advanced", "Hide advanced details")
        : tr("player.atm.show_advanced", "Advanced details (7 tabs)");
    if (action(advLabel, ImVec2(-1, 36), showAdvanced)) {
        showAdvanced = !showAdvanced;
    }
    if (showAdvanced) {
        ImGui::Spacing();
        if (ImGui::BeginTabBar("##atmosphere_tabs", ImGuiTabBarFlags_FittingPolicyScroll)) {
            if (ImGui::BeginTabItem(tr("player.atm.time", "Sun & time"))) {
                sunlight(page);
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem(tr("player.atm.weather", "Weather"))) {
                weather(page);
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem(tr("player.atm.lens", "Lens"))) {
                lensWeather(page);
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem(tr("player.atm.clouds", "Clouds & fog"))) {
                layers(page);
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem(tr("player.atm.lightning", "Storm"))) {
                storm(page);
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem(tr("player.atm.quality", "Quality"))) {
                quality(page);
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem(tr("player.atm.files", "Save & profiles"))) {
                persistence(page);
                ImGui::EndTabItem();
            } else {
                page.pending.clear();
            }
            ImGui::EndTabBar();
        }
    } else {
        page.pending.clear();
    }
    if (!page.patch.empty()) {
        ui.error.clear();
        activePreset.clear();
        page.invoke("atmosphere.apply");
    }
}
void atmospherePanel() {
    static Panel page;
    static std::string activePreset;
    static bool showAdvanced = false;
    drawAtmosphere(page, activePreset, showAdvanced);
}

#ifndef RT_PLAYER
void studioAtmospherePanel() {
    static Panel page;
    static std::string activePreset;
    static bool showAdvanced = false;
    page.studio = true;
    ImGui::PushID("studioAtmosphere");
    drawAtmosphere(page, activePreset, showAdvanced);
    ImGui::PopID();
}
#endif
} // namespace PlayerConsole

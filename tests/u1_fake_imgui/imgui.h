#pragma once
#include <cstdarg>
#include <cstdio>
#include <string>
#include <vector>

struct ImVec2 {
    float x = 0.0f, y = 0.0f;
    ImVec2() = default;
    ImVec2(float a, float b) : x(a), y(b) {}
};

struct ImGuiListClipper {
    int DisplayStart = 0;
    int DisplayEnd = 0;
    int total_ = 0;
    bool stepped_ = false;
    static inline int visible_window = 20;

    void Begin(int items_count) {
        total_ = items_count;
        stepped_ = false;
    }
    bool Step() {
        if (stepped_ || total_ <= 0) {
            return false;
        }
        DisplayStart = 0;
        DisplayEnd = total_ < visible_window ? total_ : visible_window;
        stepped_ = true;
        return true;
    }
};

namespace ImGui {
inline std::vector<std::string> g_texts;
inline std::string g_click_button;
inline int g_drawn_rows = 0;

inline void SeparatorText(const char*) {}
inline void TextUnformatted(const char* s) { g_texts.push_back(s ? s : ""); }
inline void Text(const char* fmt, ...) {
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    g_texts.push_back(buf);
    ++g_drawn_rows;
}
inline void TextWrapped(const char* fmt, ...) {
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    g_texts.push_back(buf);
}
inline bool Button(const char* label) {
    if (!g_click_button.empty() && g_click_button == label) {
        g_click_button.clear();
        return true;
    }
    return false;
}
inline bool Checkbox(const char*, bool* value) { if (value) *value = !*value; return false; }
inline bool BeginChild(const char*, ImVec2, bool) { return true; }
inline void EndChild() {}
inline void PushID(int) {}
inline void PopID() {}
inline void SameLine() {}
inline bool InputText(const char*, char*, size_t) { return false; }
inline bool InputInt2(const char*, int[2]) { return false; }
inline bool InputInt(const char*, int*) { return false; }
inline bool Combo(const char*, int*, const char* const[], int) { return false; }
inline bool InputDouble(const char*, double*) { return false; }
} // namespace ImGui

#pragma once

// Strict scope for synchronous texture edits only. A rejected slot should
// never turn a single property edit into an upload of the entire library.
struct RenderMaterialEdit {
    inline static thread_local RenderMaterialEdit* current = nullptr;
    RenderMaterialEdit* previous = current;
    bool rejected = false;

    RenderMaterialEdit() { current = this; }
    ~RenderMaterialEdit() { current = previous; }

    static bool rejectFallback() {
        if (!current) {
            return false;
        }
        current->rejected = true;
        return true;
    }
};

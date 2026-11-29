#include "Paint/PaintPlayerHooks.h"
#include "Api/RtApi.h" // complete rtapi::Result (RtApiPaintWet.h only forward-declares it)
#include "Api/RtApiPaintWet.h"
#include "Api/RtApiPlayerOperator.h"
#include "Core/PlayerBalloonInput.h"
#include "Game/GameModule.h"
#include "Paint/BalloonInteraction.h"
#include "Paint/BalloonMilestoneRewards.h"
#include "globals.h"
#include "json.hpp"

#include <SDL.h>
#include <string>

namespace Paint {

void installPlayerInputHooks(Game::ModuleHooks& hooks) {
    // Offered after the third-person actor and the bounded camera declined the
    // event. Clear-paint and gift-box controls consume their input; queued
    // balloon input allows later handling (debug camera accumulation).
    hooks.route_input = [](const SDL_Event& event, const Game::PlayerInputContext& ctx) {
        if (event.type == SDL_KEYDOWN && event.key.keysym.sym == SDLK_F8 &&
            !event.key.repeat && !ctx.scene_loading) {
            nlohmann::json output;
            const auto result = rtapi::playerOperator(
                "game.settings.clear_paint", nlohmann::json::object(), output);
            if (!result.ok) {
                SCENE_LOG_WARN("[Player] clear paint: " + result.error);
            }
            return true;
        }
        // Direct touch/mouse hit test for the floating 3D gift box (required on
        // Android where SDL_FINGERDOWN bypasses ImGui::InvisibleButton).
        if (!ctx.overlay_open && !ctx.scene_loading && balloonMilestones().gift_box_active) {
            float hit_nx = -1.0f;
            float hit_ny = -1.0f;
            if (event.type == SDL_FINGERDOWN) {
                hit_nx = event.tfinger.x;
                hit_ny = event.tfinger.y;
            } else if (event.type == SDL_MOUSEBUTTONDOWN &&
                       event.button.button == SDL_BUTTON_LEFT && ctx.window) {
                int win_w = 0;
                int win_h = 0;
                SDL_GetWindowSize(ctx.window, &win_w, &win_h);
                if (win_w > 0 && win_h > 0) {
                    hit_nx = static_cast<float>(event.button.x) / static_cast<float>(win_w);
                    hit_ny = static_cast<float>(event.button.y) / static_cast<float>(win_h);
                }
            }
            if (hit_nx >= 0.0f && balloonMilestones().hitTestGiftBoxNormalized(hit_nx, hit_ny)) {
                std::string gift_out;
                (void)rtapi::wetPaintDemoCommand("claim_gift", "{}", gift_out);
                return true;
            }
        }
        // Mouse and future tracked pointers share the balloon interaction service.
        if (!ctx.actor_interacts) {
            AppRuntime::queuePlayerBalloonInput(event, ctx.window,
                                                !ctx.overlay_open && !ctx.ui_captures_mouse);
        }
        return false;
    };
    hooks.flush_input = [](const Game::PlayerInputContext& ctx) {
        return AppRuntime::flushPlayerBalloonInput(!ctx.overlay_open && !ctx.ui_captures_mouse &&
                                                   ctx.window_focused);
    };
    hooks.cancel_input = [] { AppRuntime::cancelPlayerBalloonInput(); };
    hooks.input_captured = [] { return heldBalloon() >= 0; };
    hooks.attendant_reset = [](std::string& error) {
        // Same core as paint.wet_demo reset and the session's room.reset.
        std::string output;
        const auto result = rtapi::wetPaintDemoCommand("reset", "{}", output);
        if (!result.ok) {
            error = result.error;
        }
        return result.ok;
    };
}

} // namespace Paint

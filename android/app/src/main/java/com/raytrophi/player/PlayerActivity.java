package com.raytrophi.player;

import android.os.Bundle;
import android.os.Build;
import android.util.DisplayMetrics;
import android.view.View;
import android.view.WindowInsets;
import android.view.WindowManager;

import org.libsdl.app.SDLActivity;

/**
 * Entry activity of the RayTrophi Player. SDL owns the surface, the Vulkan window and input;
 * the native game loop is PlayerMain.cpp compiled into libmain.so (SDL_main).
 * The org.libsdl.app.* classes come from the SDL2 source tree (see android/README.md).
 */
public class PlayerActivity extends SDLActivity {
    private static native void nativeSetHudDeviceInsets(
        float left, float top, float right, float bottom);

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        // SDL2 hides the system bars for a fullscreen window but leaves the display cutout mode
        // at its default, which letterboxes a landscape window away from a camera hole: a black
        // strip on that short edge (observed on an Omix X700). Draw edge to edge instead.
        // minSdk is 29, so the API 28 attribute is always available.
        WindowManager.LayoutParams attributes = getWindow().getAttributes();
        attributes.layoutInDisplayCutoutMode =
            WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES;
        getWindow().setAttributes(attributes);
        super.onCreate(savedInstanceState);

        final View decor = getWindow().getDecorView();
        decor.setOnApplyWindowInsetsListener((view, insets) -> {
            publishHudDeviceInsets(view, insets);
            return insets;
        });
        decor.post(() -> decor.requestApplyInsets());
    }

    private static void publishHudDeviceInsets(View view, WindowInsets insets) {
        int left = 0;
        int top = 0;
        int right = 0;
        int bottom = 0;
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            final android.graphics.Insets bars = insets.getInsets(
                WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout());
            left = bars.left;
            top = bars.top;
            right = bars.right;
            bottom = bars.bottom;
        } else {
            left = insets.getSystemWindowInsetLeft();
            top = insets.getSystemWindowInsetTop();
            right = insets.getSystemWindowInsetRight();
            bottom = insets.getSystemWindowInsetBottom();
            if (insets.getDisplayCutout() != null) {
                final android.view.DisplayCutout cutout = insets.getDisplayCutout();
                left = Math.max(left, cutout.getSafeInsetLeft());
                top = Math.max(top, cutout.getSafeInsetTop());
                right = Math.max(right, cutout.getSafeInsetRight());
                bottom = Math.max(bottom, cutout.getSafeInsetBottom());
            }
        }

        int width = view.getWidth();
        int height = view.getHeight();
        if (width <= 0 || height <= 0) {
            final DisplayMetrics metrics = view.getResources().getDisplayMetrics();
            width = metrics.widthPixels;
            height = metrics.heightPixels;
        }
        if (width > 0 && height > 0) {
            nativeSetHudDeviceInsets(
                (float) left / width,
                (float) top / height,
                (float) right / width,
                (float) bottom / height);
        }
    }

    @Override
    protected String[] getLibraries() {
        // Order matters: dependencies first, the SDL_main library ("main") last.
        return new String[] {
            "c++_shared",
            "SDL2",
            "SDL2_image",
            "main"
        };
    }
}

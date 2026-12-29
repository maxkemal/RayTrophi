#pragma once
namespace VulkanRT {
    // Negative means normal Studio startup. The worker never enters the UI.
    int runRTOptimizerIfRequested(int argc, char** argv);
}

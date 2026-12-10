using TorchSharp;
using static TorchSharp.torch;

namespace osuVendetta.Core.Utility;

/// <summary>
/// Resolves the TorchSharp execution device based on the active build configuration
/// (WIN_CUDA / LINUX_CUDA vs WIN_CPU / LINUX_CPU) and runtime CUDA availability.
/// </summary>
public static class TorchDeviceHelper
{
    public static bool IsCudaBuild
    {
        get
        {
#if WIN_CUDA || LINUX_CUDA
            return true;
#else
            return false;
#endif
        }
    }

    public static DeviceType GetConfiguredDevice(out string statusMessage)
    {
        if (IsCudaBuild)
        {
            if (cuda.is_available())
            {
                EnableCudaOptimizations();
                statusMessage = $"CUDA enabled ({cuda.device_count()} GPU(s) detected, TF32)";
                return DeviceType.CUDA;
            }

            statusMessage = "CUDA configuration selected, but no compatible CUDA GPU was detected — falling back to CPU.";
            return DeviceType.CPU;
        }

        statusMessage = "CPU configuration selected";
        return DeviceType.CPU;
    }

    public static void EnableCudaOptimizations()
    {
        try
        {
            backends.cuda.matmul.allow_tf32 = true;
            backends.cudnn.allow_tf32 = true;
        }
        catch
        {
            // Ignore on CPU-only or older backends
        }
    }

    public static DeviceType GetConfiguredDevice()
    {
        return GetConfiguredDevice(out _);
    }
}


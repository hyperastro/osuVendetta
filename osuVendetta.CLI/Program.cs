using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using osuVendetta.CLI.Services;
using osuVendetta.Core.Anticheat.Benchmark;
using osuVendetta.Core.AntiCheat;
using osuVendetta.Core.Configuration;
using osuVendetta.Core.Replays;
using osuVendetta.VendettaNet;
using System.Reflection;
using System.Text;

namespace osuVendetta.CLI;

internal static class Program
{
    const int PreferredConsoleWidth = 150;
    const int PreferredConsoleHeight = 42;

    static async Task Main(string[] args)
    {
        Console.OutputEncoding = Encoding.UTF8;
        ApplyConfigBasePath();
        TryConfigureConsoleWindow();

        HostApplicationBuilder builder = Host.CreateApplicationBuilder(args);
        ConfigureServices(builder.Services);

        builder.Logging.ClearProviders();
        builder.Logging.SetMinimumLevel(LogLevel.Warning);
        builder.Logging.AddConsole(options =>
        {
            options.LogToStandardErrorThreshold = LogLevel.Error;
        });

        using IHost app = builder.Build();

        AppDomain.CurrentDomain.UnhandledException += (_, eventArgs) =>
        {
            if (eventArgs.ExceptionObject is Exception exception)
            {
                ILogger logger = app.Services.GetRequiredService<ILoggerFactory>().CreateLogger(nameof(Program));
                logger.LogCritical(exception, "An unhandled exception occurred");
            }
        };

        await app.RunAsync();
    }

    static void ConfigureServices(IServiceCollection services)
    {
        services.AddSingleton<IAntiCheatModel, VendettaNetModel>();
        services.AddSingleton<IReplayProcessor, ReplayProcessor>();
        services.AddSingleton<IAntiCheatBenchmarkRunner, AntiCheatBenchmarkRunner>();

        services.AddSingleton<ModelSession>();
        services.AddSingleton<IModelSession>(sp => sp.GetRequiredService<ModelSession>());
        services.AddHostedService(sp => sp.GetRequiredService<ModelSession>());

        services.AddSingleton<IInferenceService, InferenceService>();
        services.AddHostedService<MenuService>();
    }

    static void ApplyConfigBasePath()
    {
        // Support optional gitignored local ConfigDir.OverwriteConfigDir() if present
        Type? configDirType = typeof(Program).Assembly.GetType("osuVendetta.CLI.ConfigDir");
        MethodInfo? overwriteMethod = configDirType?.GetMethod(
            "OverwriteConfigDir",
            BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static);

        if (overwriteMethod is not null)
        {
            overwriteMethod.Invoke(null, null);
            return;
        }

        string? envBasePath = Environment.GetEnvironmentVariable("OSUVENDETTA_BASE_PATH");
        if (!string.IsNullOrWhiteSpace(envBasePath))
            BaseConfig.BasePath = envBasePath;
    }

    static void TryConfigureConsoleWindow()
    {
        if (!OperatingSystem.IsWindows())
            return;

        try
        {
            int targetWidth = Math.Min(PreferredConsoleWidth, Console.LargestWindowWidth);
            int targetHeight = Math.Min(PreferredConsoleHeight, Console.LargestWindowHeight);

            if (Console.WindowWidth < targetWidth || Console.WindowHeight < targetHeight)
            {
                int width = Math.Max(Console.WindowWidth, targetWidth);
                int height = Math.Max(Console.WindowHeight, targetHeight);
                Console.SetWindowSize(width, height);
            }
        }
        catch
        {
            // Ignore resize failures on redirected consoles or modern terminals (e.g. Windows Terminal)
        }
    }
}


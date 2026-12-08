using osuVendetta.CLI.Services;
using osuVendetta.Core.Configuration;
using osuVendetta.Core.IO.Dataset;
using osuVendetta.Core.Replays;
using Spectre.Console;

namespace osuVendetta.CLI.UI;

/// <summary>
/// Validated interactive Spectre.Console prompts with quote stripping, recovery loops, and clean cancellation.
/// </summary>
public static class ConsolePrompts
{
    public static string? PromptPath(
        string promptLabel,
        bool mustExistAsDirectory = false,
        bool mustExistAsFile = false,
        bool allowFileOrDirectory = false,
        string? defaultValue = null,
        bool allowEmptyToCancel = true,
        Func<string, ValidationResult>? customValidator = null)
    {
        bool hasDefault = !string.IsNullOrWhiteSpace(defaultValue);
        string hint = allowEmptyToCancel
            ? (hasDefault ? " [grey](Enter to keep current)[/]" : " [grey](leave blank to cancel)[/]")
            : string.Empty;

        TextPrompt<string> prompt = new TextPrompt<string>($"[cyan1]{Markup.Escape(promptLabel)}[/]{hint}:")
            .AllowEmpty();

        if (hasDefault)
            prompt.DefaultValue(defaultValue!);

        prompt.Validate(input =>
        {
            string cleaned = CleanPath(input);
            if (string.IsNullOrWhiteSpace(cleaned))
            {
                return allowEmptyToCancel
                    ? ValidationResult.Success()
                    : ValidationResult.Error("[indianred1]Path cannot be empty.[/]");
            }

            if (!TryValidatePathSyntax(cleaned, out string? syntaxError))
                return ValidationResult.Error($"[indianred1]Invalid path:[/] {Markup.Escape(syntaxError!)}");

            if (mustExistAsDirectory && !Directory.Exists(cleaned))
                return ValidationResult.Error($"[indianred1]Directory not found:[/] {Markup.Escape(cleaned)}");

            if (mustExistAsFile && !File.Exists(cleaned))
                return ValidationResult.Error($"[indianred1]File not found:[/] {Markup.Escape(cleaned)}");

            if (allowFileOrDirectory && !File.Exists(cleaned) && !Directory.Exists(cleaned))
                return ValidationResult.Error($"[indianred1]Path not found:[/] {Markup.Escape(cleaned)}");

            if (customValidator is not null)
                return customValidator(cleaned);

            return ValidationResult.Success();
        });

        string raw = AnsiConsole.Prompt(prompt);
        string result = CleanPath(raw);

        return string.IsNullOrWhiteSpace(result) ? null : result;
    }

    public static string? PromptDatasetArchivePath(
        string promptLabel,
        string? defaultValue = null,
        bool allowEmptyToCancel = true)
    {
        string? safeDefault = DatasetArchive.TryValidate(defaultValue, out _, out _)
            ? defaultValue
            : null;

        return PromptPath(
            promptLabel,
            mustExistAsFile: true,
            defaultValue: safeDefault,
            allowEmptyToCancel: allowEmptyToCancel,
            customValidator: path =>
            {
                return DatasetArchive.TryValidate(path, out string? error, out _)
                    ? ValidationResult.Success()
                    : ValidationResult.Error($"[indianred1]{Markup.Escape(error ?? "Invalid DatasetArchive v2 file.")}[/]");
            });
    }

    public static string? PromptReplayDirectoryPath(
        string promptLabel,
        bool requireReplayFiles = true,
        string? defaultValue = null,
        bool allowEmptyToCancel = true)
    {
        string? safeDefault = IsValidReplayDirectory(defaultValue, requireReplayFiles)
            ? defaultValue
            : null;

        return PromptPath(
            promptLabel,
            mustExistAsDirectory: true,
            defaultValue: safeDefault,
            allowEmptyToCancel: allowEmptyToCancel,
            customValidator: path =>
            {
                if (requireReplayFiles && !ContainsReplayFiles(path))
                    return ValidationResult.Error($"[indianred1]No .osr or .txt replay files found in:[/] {Markup.Escape(path)}");

                return ValidationResult.Success();
            });
    }

    public static string? PromptOutputFilePath(
        string promptLabel,
        string? defaultValue = null,
        bool allowEmptyToCancel = true)
    {
        return PromptPath(
            promptLabel,
            defaultValue: defaultValue,
            allowEmptyToCancel: allowEmptyToCancel,
            customValidator: path =>
            {
                if (Directory.Exists(path))
                    return ValidationResult.Error("[indianred1]That path is an existing directory — please include a filename (e.g. trainDataset.bin).[/]");

                return ValidationResult.Success();
            });
    }

    /// <summary>
    /// Prompts for a model checkpoint (.bin) file and attempts to load it into the active session.
    /// Loops on invalid/corrupted weights until a valid checkpoint is loaded or the user cancels.
    /// </summary>
    public static bool PromptAndLoadWeights(
        IModelSession session,
        CLIConfig config,
        bool offerSaveToConfig = true)
    {
        while (true)
        {
            string? path = PromptPath(
                "Model weights (.bin) path",
                mustExistAsFile: true,
                allowEmptyToCancel: true);

            if (path is null)
                return false;

            if (session.TryLoadWeights(path, out string? error))
            {
                string fullPath = Path.GetFullPath(path);
                AnsiConsole.MarkupLine($"[springgreen2]Loaded model weights:[/] [white]{Markup.Escape(fullPath)}[/]");

                if (offerSaveToConfig)
                {
                    OfferSaveConfig(
                        config,
                        "as default ModelPath",
                        cfg => cfg.ModelPath = fullPath,
                        defaultValue: true);
                }

                return true;
            }

            AnsiConsole.MarkupLine($"[indianred1]Failed to load weights:[/] {Markup.Escape(error ?? "Invalid checkpoint file.")}");
            AnsiConsole.MarkupLine("[grey]Please choose another weights file or leave blank to cancel.[/]");
            AnsiConsole.WriteLine();
        }
    }

    /// <summary>
    /// If no weights are currently loaded (unset or failed load), offers the user an immediate
    /// prompt to supply a weights path, continue untrained, or return to the previous page.
    /// Returns true if the caller should proceed, false to cancel back to the previous page.
    /// </summary>
    public static bool EnsureWeightsOrContinue(IModelSession session, CLIConfig config, out bool loadedNewWeights)
    {
        loadedNewWeights = false;

        if (session.HasLoadedWeights)
            return true;

        ConsoleTheme.RenderUntrainedWarningIfNeeded(session);

        while (true)
        {
            string choice = AnsiConsole.Prompt(
                new SelectionPrompt<string>()
                    .Title("[cyan1]Model weights are not loaded. How would you like to proceed?[/]")
                    .AddChoices(
                        "Load model weights (.bin) now",
                        "Continue with untrained weights",
                        "Back to Main Menu"));

            if (choice == "Load model weights (.bin) now")
            {
                if (PromptAndLoadWeights(session, config, offerSaveToConfig: true))
                {
                    loadedNewWeights = true;
                    return true;
                }

                AnsiConsole.WriteLine();
                continue;
            }

            return choice == "Continue with untrained weights";
        }
    }

    public static bool OfferSaveConfig(
        CLIConfig config,
        string settingDescription,
        Action<CLIConfig> applyChange,
        bool defaultValue = true)
    {
        if (!AnsiConsole.Confirm($"[grey]Save {Markup.Escape(settingDescription)} in CLIConfig?[/]", defaultValue: defaultValue))
            return false;

        applyChange(config);
        BaseConfig.Save(config);
        AnsiConsole.MarkupLine("[springgreen2]Saved to CLIConfig.json.[/]");
        return true;
    }

    public static bool ContainsReplayFiles(string? directoryPath) =>
        ReplayProcessor.ContainsReplayFiles(directoryPath);

    public static int CountReplayFiles(string? directoryPath) =>
        ReplayProcessor.CountReplayFiles(directoryPath);

    public static bool IsValidReplayDirectory(string? directoryPath, bool requireReplayFiles = true)
    {
        if (string.IsNullOrWhiteSpace(directoryPath) || !TryValidatePathSyntax(directoryPath, out _))
            return false;

        if (!Directory.Exists(directoryPath))
            return false;

        return !requireReplayFiles || ContainsReplayFiles(directoryPath);
    }

    public static bool TryValidatePathSyntax(string path, out string? errorMessage)
    {
        try
        {
            _ = Path.GetFullPath(path);
            errorMessage = null;
            return true;
        }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException or PathTooLongException)
        {
            errorMessage = ex.Message;
            return false;
        }
    }

    public static string FormatSafeFullPath(string? path, string emptyText = "(not set)")
    {
        if (string.IsNullOrWhiteSpace(path))
            return emptyText;

        try
        {
            return Path.GetFullPath(path);
        }
        catch
        {
            return path;
        }
    }

    public static string CleanPath(string? path)
    {
        return string.IsNullOrWhiteSpace(path)
            ? string.Empty
            : path.Trim().Trim('"').Trim('\'');
    }
}

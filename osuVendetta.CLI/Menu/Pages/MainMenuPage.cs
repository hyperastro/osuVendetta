using osuVendetta.CLI.Services;
using osuVendetta.CLI.UI;
using osuVendetta.Core.Configuration;
using Spectre.Console;

namespace osuVendetta.CLI.Menu.Pages;

public sealed class MainMenuPage : MenuPage
{
    const string LoadWeightsChoice = "Load Weights    [gold1]Select a valid model checkpoint (.bin)[/]";
    const string InferenceChoice = "Inference       [grey]Analyze .osr / .txt replay(s) with MIL timeline[/]";
    const string BenchmarkChoice = "Benchmark       [grey]Evaluate Normal vs Relax directories[/]";
    const string TrainingChoice = "Training        [grey]Train model with live metrics dashboard[/]";
    const string CreateDatasetChoice = "Create Dataset  [grey]Build DatasetArchive v2 (.bin) from .osr / .txt folders[/]";
    const string SettingsChoice = "Settings        [grey]Configure paths, thresholds & load weights[/]";
    const string ExitChoice = "Exit";

    readonly IModelSession _session;

    public override string Title => "Main Menu";

    public MainMenuPage(IModelSession session)
    {
        _session = session;
    }

    public override Task<MenuPageResponse> DisplayAsync(CancellationToken cancellationToken = default)
    {
        ConsoleTheme.RenderPageHeader("Main Menu", _session, _session.DeviceStatusMessage);

        bool hasLoadError = !string.IsNullOrEmpty(_session.LastLoadError);
        if (hasLoadError)
        {
            Panel errPanel = new Panel(new Markup($"[gold1]{Markup.Escape(_session.LastLoadError!)}[/]"))
                .Header("[gold1 bold] Weights Notice [/]")
                .Border(BoxBorder.Rounded)
                .BorderStyle(new Style(Color.Gold1));

            AnsiConsole.Write(errPanel);
            AnsiConsole.WriteLine();
        }

        List<string> choices = [];
        if (hasLoadError)
            choices.Add(LoadWeightsChoice);

        choices.AddRange([
            InferenceChoice,
            BenchmarkChoice,
            TrainingChoice,
            CreateDatasetChoice,
            SettingsChoice,
            ExitChoice
        ]);

        string choice = AnsiConsole.Prompt(
            new SelectionPrompt<string>()
                .Title("[cyan1 bold]Select an action:[/]")
                .HighlightStyle(new Style(Color.Cyan1, decoration: Decoration.Bold))
                .AddChoices(choices));

        if (choice == LoadWeightsChoice)
        {
            CLIConfig config = BaseConfig.Load<CLIConfig>();
            ConsolePrompts.PromptAndLoadWeights(_session, config, offerSaveToConfig: true);
            return Task.FromResult(MenuPageResponse.Retry());
        }

        MenuPageResponse response = choice switch
        {
            InferenceChoice => MenuPageResponse.NextPage<InferenceMenuPage>(),
            BenchmarkChoice => MenuPageResponse.NextPage<BenchmarkMenuPage>(),
            TrainingChoice => MenuPageResponse.NextPage<TrainingMenuPage>(),
            CreateDatasetChoice => MenuPageResponse.NextPage<CreateDatasetPage>(),
            SettingsChoice => MenuPageResponse.NextPage<SettingsMenuPage>(),
            ExitChoice => MenuPageResponse.Exit(),
            _ => MenuPageResponse.Retry()
        };

        return Task.FromResult(response);
    }
}

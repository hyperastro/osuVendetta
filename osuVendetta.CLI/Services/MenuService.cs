using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using osuVendetta.CLI.Menu;
using osuVendetta.CLI.Menu.Pages;
using Spectre.Console;

namespace osuVendetta.CLI.Services;

/// <summary>
/// Interactive page navigation host managing menu lifecycle and DI scopes.
/// </summary>
public sealed class MenuService : BackgroundService
{
    readonly Stack<(MenuPage Page, IServiceScope Scope)> _pageStack = new();
    readonly IServiceProvider _serviceProvider;
    readonly IHostApplicationLifetime _lifetime;

    public MenuService(IServiceProvider serviceProvider, IHostApplicationLifetime lifetime)
    {
        _serviceProvider = serviceProvider;
        _lifetime = lifetime;
    }

    public async Task<bool> DisplayAsync(CancellationToken cancellationToken)
    {
        (MenuPage currentPage, _) = _pageStack.Peek();

        AnsiConsole.Clear();

        MenuPageResponse pageResponse;
        try
        {
            pageResponse = await currentPage.DisplayAsync(cancellationToken);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            return true;
        }
        catch (Exception ex)
        {
            RenderPageException(currentPage.Title, ex);
            pageResponse = _pageStack.Count > 1
                ? MenuPageResponse.PreviousPage()
                : MenuPageResponse.Retry();
        }

        switch (pageResponse.ResponseType)
        {
            case MenuPageResponseType.ToMainMenu:
                NavigateToMainMenu();
                return false;

            case MenuPageResponseType.Retry:
                return false;

            case MenuPageResponseType.PreviousPage:
                NavigateBack();
                return false;

            case MenuPageResponseType.NextPage:
                if (pageResponse.NextMenuPageType is null)
                    throw new InvalidOperationException("NextMenuPageType cannot be null when ResponseType is NextPage.");

                NavigateTo(pageResponse.NextMenuPageType);
                return false;

            case MenuPageResponseType.Exit:
                _lifetime.StopApplication();
                return true;

            default:
                throw new InvalidOperationException($"Unknown menu response: {pageResponse.ResponseType}");
        }
    }

    public void NavigateBack()
    {
        if (_pageStack.Count <= 1)
            return;

        (_, IServiceScope scope) = _pageStack.Pop();
        scope.Dispose();
    }

    public void NavigateTo(Type menuPageType)
    {
        IServiceScope serviceScope = _serviceProvider.CreateScope();

        try
        {
            MenuPage menuPage = (MenuPage)ActivatorUtilities.CreateInstance(serviceScope.ServiceProvider, menuPageType);
            _pageStack.Push((menuPage, serviceScope));
        }
        catch
        {
            serviceScope.Dispose();
            throw;
        }
    }

    public void NavigateTo<TMenuPage>()
        where TMenuPage : MenuPage
    {
        NavigateTo(typeof(TMenuPage));
    }

    public void NavigateToMainMenu()
    {
        while (_pageStack.Count > 1)
        {
            (_, IServiceScope scope) = _pageStack.Pop();
            scope.Dispose();
        }
    }

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        try
        {
            // Yield once so startup hosted services complete cleanly before first render
            await Task.Yield();

            NavigateTo<MainMenuPage>();

            bool shouldExit = false;
            while (!shouldExit && !stoppingToken.IsCancellationRequested)
            {
                shouldExit = await DisplayAsync(stoppingToken);
            }
        }
        finally
        {
            DisposeAllPages();
            _lifetime.StopApplication();
        }
    }

    void DisposeAllPages()
    {
        while (_pageStack.Count > 0)
        {
            (_, IServiceScope scope) = _pageStack.Pop();
            scope.Dispose();
        }
    }

    static void RenderPageException(string pageTitle, Exception ex)
    {
        AnsiConsole.WriteLine();
        Panel panel = new Panel(
            new Markup($"[red bold]{Markup.Escape(ex.GetType().Name)}:[/] {Markup.Escape(ex.Message)}"))
            .Header($"[red bold] Error in {Markup.Escape(pageTitle)} [/]")
            .Border(BoxBorder.Rounded)
            .BorderStyle(new Style(Color.Red));

        AnsiConsole.Write(panel);
        AnsiConsole.MarkupLine("[grey]Press Enter to return...[/]");
        Console.ReadLine();
    }
}

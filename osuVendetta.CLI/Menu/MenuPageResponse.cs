namespace osuVendetta.CLI.Menu;

public sealed class MenuPageResponse
{
    public required MenuPageResponseType ResponseType { get; init; }
    public Type? NextMenuPageType { get; init; }

    public static MenuPageResponse ToMainMenu() => new() { ResponseType = MenuPageResponseType.ToMainMenu };
    public static MenuPageResponse Retry() => new() { ResponseType = MenuPageResponseType.Retry };
    public static MenuPageResponse PreviousPage() => new() { ResponseType = MenuPageResponseType.PreviousPage };
    public static MenuPageResponse Exit() => new() { ResponseType = MenuPageResponseType.Exit };

    public static MenuPageResponse NextPage(Type nextPageType) => new()
    {
        ResponseType = MenuPageResponseType.NextPage,
        NextMenuPageType = nextPageType
    };

    public static MenuPageResponse NextPage<TNextMenuPageType>()
        where TNextMenuPageType : MenuPage => NextPage(typeof(TNextMenuPageType));
}

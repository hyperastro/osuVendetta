namespace osuVendetta.CLI.Menu;

public abstract class MenuPage
{
    public virtual string Title => GetType().Name;

    public abstract Task<MenuPageResponse> DisplayAsync(CancellationToken cancellationToken = default);
}

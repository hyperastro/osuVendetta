using System.Collections;

namespace osuVendetta.Core.IO.Dataset;

public class ReplayDatasetEnumerator : IEnumerator<ReplayDatasetEntry>
{
    public ReplayDatasetEntry Current { get; private set; } = null!;
    object IEnumerator.Current => Current;

    readonly IReplayDatasetProvider _provider;
    readonly bool _shuffle;
    readonly int[] _order;
    int _position = -1;

    public ReplayDatasetEnumerator(IReplayDatasetProvider provider, bool shuffle)
    {
        _provider = provider;
        _shuffle = shuffle;
        _order = new int[provider.TotalReplays];
        BuildOrder();
    }

    void BuildOrder()
    {
        for (int i = 0; i < _order.Length; i++)
            _order[i] = i;

        if (_shuffle)
        {
            // O(N) Fisher-Yates shuffle
            for (int i = _order.Length - 1; i > 0; i--)
            {
                int j = Random.Shared.Next(i + 1);
                (_order[i], _order[j]) = (_order[j], _order[i]);
            }
        }
    }

    public bool MoveNext()
    {
        _position++;
        if (_position >= _order.Length)
            return false;

        Current = _provider.GetReplay(_order[_position]);
        return true;
    }

    public void Reset()
    {
        _position = -1;
        BuildOrder();
    }

    public void Dispose()
    {
    }
}
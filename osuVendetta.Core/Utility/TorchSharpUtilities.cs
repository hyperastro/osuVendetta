using System.Text;
using TorchSharp;
using TorchSharp.Utils;
using static TorchSharp.torch;

public static class TorchSharpUtilities
{
    public static string ToShapeString(this Dictionary<string, Tensor> stateDict)
    {
        StringBuilder result = new StringBuilder();

        foreach (KeyValuePair<string, Tensor> pair in stateDict)
            result.AppendLine($"{pair.Key}, {string.Join(", ", pair.Value.shape)}");

        return result.ToString();
    }

    public static T[] ToArray<T>(this Tensor tensor)
        where T : unmanaged
    {
        using Tensor cpuContiguous = tensor.detach().cpu().contiguous();
        using Tensor flattened = cpuContiguous.flatten();
        using TensorAccessor<T> accessor = flattened.data<T>();

        return accessor.ToArray();
    }
}

import torch


def accelerate(model):
    net = model.predictor.model.backend.model
    original = net.forward
    cache = {}

    def forward(x, *args, **kwargs):
        if not x.is_cuda or x.shape[0] != 1 or cache.get("failed"):
            return original(x, *args, **kwargs)
        if "graph" not in cache:
            try:
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    static = x.clone()
                    for _ in range(3):
                        original(static, *args, **kwargs)
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    y = original(static, *args, **kwargs)
                cache.update(graph=graph, x=static, y=y)
            except RuntimeError:
                cache["failed"] = True
                return original(x, *args, **kwargs)
        if x.shape != cache["x"].shape:
            return original(x, *args, **kwargs)
        cache["x"].copy_(x)
        cache["graph"].replay()
        return (
            cache["y"][0].clone()
            if isinstance(cache["y"], tuple)
            else cache["y"].clone()
        )

    net.forward = forward

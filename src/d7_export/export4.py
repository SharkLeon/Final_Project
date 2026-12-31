"""D7. Export an inference-only network and compare it to eager execution."""

from src.d0_core.release4 import weights, release, base
import torch
from ultralytics import YOLO

if __name__ == "__main__":
    torch.set_num_threads(3)
    s = release()["size"]
    net = YOLO(str(weights())).model.float().cpu().eval()
    head = net.model[-1]
    head.export = True
    head.format = "onnx"
    head.dynamic = False
    head.shape = None
    x = torch.rand(1, 3, s, s)
    with torch.no_grad():
        net(x)
        target = net(x)
        exported = torch.export.export(net, (x,), strict=False)
        f = weights().with_name("network.pt2")
        with f.open("wb") as stream:
            torch.export.save(exported, stream)
        with f.open("rb") as stream:
            out = torch.export.load(stream).module()(x)
        torch.testing.assert_close(out, target)
        print("verified", out.shape)

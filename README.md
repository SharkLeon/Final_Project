# PrintGuard

基于 YOLOv8n 和 PySide6 的 FDM 3D 打印缺陷监测桌面应用。支持炒面、层间错位、拉丝和翘边四类缺陷。

**Windows x64**  ·  **Python 3.13**  ·  **uv**  ·  **SQLite**

[架构与复现](docs/architecture.md) · [验证集记录](reports/validation.json) · [测试报告](reports/test4.json) · [训练曲线](reports/训练曲线.html)

![PrintGuard 桌面检测界面](reports/preview.jpg)

## 运行

下载源码与成果包并解压，双击「启动系统.cmd」。使用命令行时，在项目根目录执行以下命令。

~~~powershell
uv sync --locked
uv run --locked main.py desktop
~~~

Git 仓库只保存代码、环境配置与轻量报告。仅克隆仓库可执行模型选优单元测试。运行桌面端需从对应版本的成果包取出 artifacts/examples 和 artifacts/runs 下的权重，确保 reports/model.json 指向同一版本。复训还需要 work/base.pt 与四类训练数据包中的 datasets 目录。

## 功能

- **检测**　用内置样例对照参考框与预测结果，或导入本地视频。
- **告警**　同类缺陷连续出现达到阈值时，暂停视频并保存截图。系统仅模拟暂停，不连接打印机。
- **复核**　查看历史记录、标记误报并导出 CSV。
- **评估**　查看测试集的逐类精确率、召回率和 AP。

## 模型表现

| 阶段 | 验证 mAP50–95 | 测试精确率 | 测试召回率 | 测试 mAP50 | 测试 mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 初训 · 18 轮 | 46.35% | 65.31% | 63.81% | 68.43% | 36.70% |
| 微调 · 10 轮（默认） | **52.72%** | 64.53% | 71.45% | 72.65% | 40.07% |
| 整图微调 · 4 轮 | 52.57% | 70.50% | 72.03% | **75.09%** | **42.74%** |

默认模型按验证集 mAP50–95 选择。运行 `uv run --locked main.py desktop --candidate` 体验[第三阶段模型](reports/stage3.json)。它在测试集上的拉丝 AP50 从 84.03% 提升到 91.65%，炒面 AP50 从 14.00% 降到 11.76%。

数据集共 2,895 张，训练、验证、测试分别为 2,134、454、307 张。新增三类使用关键帧与插值框，测试集也采用相同方式标注。开发阶段重复使用过测试集，结果不能直接代表其他打印机或机位的效果。

## 开发

| 命令 | 用途 |
| --- | --- |
| uv run --locked python -m unittest src.tests.test_selection | 验证模型选择逻辑，无需数据或 GPU |
| uv run --locked main.py check | 数据质检与桌面集成测试 |
| uv run --locked main.py train | 独立实验中训练、选优、测试和导出 |
| uv run --locked main.py rebuild | 从本地 raw 原始材料重新构建数据集 |
| uv run --locked package.py | 在完整交付目录中生成曲线和提交包 |

默认 uv 环境使用 CPU。历史训练使用本机 CUDA 环境，详见[环境与数据说明](docs/architecture.md)。模型、框架与数据各自的许可及来源见同一文档。


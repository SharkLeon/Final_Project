# PrintGuard | FDM 打印四类缺陷监测系统

双击「启动系统.cmd」演示。Windows x64 安装 uv 后，可在根目录运行 uv sync --locked 初始化 Python 3.13。首次安装可能联网。双击「检查项目.cmd」检查数据与界面。双击「完整重训.cmd」会实际执行三阶段训练，默认锁定的 CPU 环境耗时较长，演示不必训练。

## 按老师的三份参考资料读项目

docs/架构参考 中的项目教程对应下表的输入输出，架构图册对应依赖关系与追溯记录，扩展指南对应告警复核与三阶段对比。采用桌面方向，按模块职责独立实现，未照搬 ODPlatform 全部注册表、指令、Web 分支或驱动。

    main.py 统一入口 → D1 建立实验副本 → D2 转换 → D3 分组划分 → D4 校验
                                                            ↓
    D9 界面与复核 ← D8 推理和告警 ← D5 最优权重 → D6 测试、D7 导出
    D0 为各层提供路径与模型配置。D9 读取 D6 的报告，D8 可使用 D7 的加速器。

|源码目录|职责与交接文件|
|---|---|
|src/d0_core|runtime 管理工作区，release4 根据 reports/model.json 选择权重与输入尺寸|
|src/d1_workspace|新实验存入 experiments，按实验名移入 archive 并可恢复，不覆盖同名实验|
|src/d2_conversion|thumb 缩图，boxes 将多边形转检测框|
|src/d3_dataset|prepare4 按序列插值、分组去重，写 datasets/fdm4 下的图片、标签、manifest.csv、data.yaml|
|src/d4_quality|audit4 检查边界、类别与跨集合哈希，在 reports 生成 qa0–2.jpg|
|src/d5_training|train4 初训，tune4 微调，fullframe 整图微调，select4 比较三个阶段验证集 mAP50–95|
|src/d6_evaluation|evaluate4 在测试集逐类打分，写 reports/test4.json 和 artifacts/examples|
|src/d7_export|export4 导出 network.pt2 并对比张量，accelerator 提供可选 GPU 加速|
|src/d8_inference|detector 和 engine4 负责预测、画框、同类连续帧判定与后台处理|
|src/d9_desktop|desktop 接收 Qt 信号并排除过期结果，store4 在 records 保存 SQLite、截图与复核记录|
|src/tests|test4 验证图片、视频模拟暂停、误报标记、CSV 导出与指标页|

## 从一次预测反查训练

1. 查看 reports/model.json。按验证集 mAP50–95 选优。界面加载 artifacts/runs/<run>/weights/best.pt，其中 run 由 model.json 指定。network.pt2 是单独导出的网络，输入为 1×3×416×416 的 RGB 浮点张量，仍需后处理。
2. 三个阶段都保留 args.yaml、results.csv、weights/best.pt 和 last.pt。打开 reports/训练曲线.html 查看逐轮变化。logs/train4.log、tune4.log 与 fullframe.log 是原控制台输出，args.yaml 和历史日志保留原机路径，运行时代码从新目录定位数据。新命令退出状态写入 logs/history.jsonl。
3. 初训读取 work/base.pt，冻结前 8 层，384 像素、18 轮、学习率 0.0007。微调读取初训 best.pt，冻结前 4 层，416 像素、10 轮、学习率 0.00012。第三阶段从 fdm4tune 最佳权重开始，保持 416 像素、冻结前 4 层，关闭 Mosaic，缩放幅度 0.2、平移幅度 0.05，学习率 0.00008，共 4 轮。均使用 AdamW、batch 24、seed 42。多项参数一起变化，不能把提升归因于某一项。
4. reports/stage1.json 和 test4.json 是开发阶段的测试结果。按 manifest.csv 的 id 可反查原文件、划分和标注方式。原始下载材料在 raw，来源元数据在 work/meta.json。

## 复现与实验管理

从根目录执行。每条命令独立运行。重建从 raw 产生单独副本，重训默认使用随附的合并数据。重训先质检，再初训、微调、整图微调、选优、测试和导出。新实验不改变演示模型。用实际目录名替换 NAME。

    uv run --locked main.py check
    uv run --locked main.py rebuild
    uv run --locked main.py train
    uv run --locked main.py desktop --experiment NAME
    uv run --locked main.py recycle --experiment NAME
    uv run --locked main.py restore --experiment NAME

仅对已结束的实验执行归档。重跑测试集命令 uv run --locked main.py evaluate 会更新当前报告与样例。原始训练使用 RTX 4070 Laptop、Python 3.14、torch 2.15.0+cu132、Ultralytics 8.4.268，uv 锁定的便携环境为 Windows CPU torch 2.16，结果可能存在差异。训练调用 Ultralytics 的 YOLO.train，框架内部优化循环由 uv 安装的上游依赖提供。

## 提交范围

提交包中源码与成果 ZIP 可单独演示。要复训，把四类训练数据 ZIP 解压到同一根目录。仅从头构建标注时才需另带 raw 原始材料。无需提交本机 .venv。运行 uv run --locked package.py 可重新生成训练曲线和两个包。

## 数据集

共有 2895 张，训练 2134、验证 454、测试 307。0 炒面，1 层间错位，2 拉丝，3 翘边。manifest 中 -1 表示无框背景，标签文件为空。炒面数据抽取自 SpaghettiDetect v10，按 .rf. 前缀分组，优先保留测试、验证，训练每组最多两张。不是所有 8915 张增强图都进入训练。
新增 1349 张原图按时间及外观分 30 段。首尾 60 个区域框按抽样画面在 180×120 参考坐标中设定，中间 1289 个框线性插值。错层框覆盖接缝，拉丝框覆盖柱间区域，翘边框覆盖接触底缘。并非逐张人工精标。reports/qa*.jpg 为抽查拼图。喷头遮挡、相机变化和增强翻转会导致偏差。新增三类测试集也使用同一插值方法，模型可能学习固定场景或位置。评价只反映与这批参考框的一致性。已检查跨集合图片内容哈希，不能排除近重复或同一打印件出现在不同时间段。

## 前两阶段实验记录
从 YOLOv8n 通用预训练权重开始。先训练 18 轮 384 像素，后微调 10 轮 416 像素。按验证集 mAP50–95 选择微调第 8 轮。两轮训练的测试 mAP50 分别 68.43% 与 72.65%，mAP50–95 分别 36.70% 与 40.07%。测试集重复使用，属于开发对比。最终平均精确率 64.53%，平均召回率 71.45%。相对首轮精确率略降，召回率提高。指标由 Ultralytics 计算，P 与 R 取最佳平均 F1 工作点，和界面默认置信度 0.25 不同。

|类别|测试参考框|P|R|AP50|
|---|---:|---:|---:|---:|
|炒面|72|27.7%|15.3%|14.0%|
|层间错位|62|94.7%|85.8%|95.3%|
|拉丝|93|57.7%|84.9%|84.0%|
|翘边|75|78.1%|99.7%|97.3%|

炒面漏检明显。后续优先补充不同机位、材料颜色和早期缺陷，并对新采集打印任务逐图独立标注。不要把本项目当作无人值守安全装置。

## 来源与贡献说明
- SpaghettiDetect v10，CC BY 4.0，https://universe.roboflow.com/spaghettidetect/3d-printing-flaws/dataset/10 。筛选、重命名，多边形转外接框。许可 https://creativecommons.org/licenses/by/4.0/
- Hu 等，FDM-3D-Printing-Defect-Dataset，https://www.kaggle.com/datasets/wengmhu/fdm-3d-printing-defect-dataset 。使用三个分类目录，缩图并新增区域框。原项目许可见随附元数据与作者仓库 https://github.com/wengmhu/FDM-3D-Printing-Defect-Dataset
- Ultralytics YOLOv8n 初始权重 https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt 。分发请遵守上游模型、框架及数据许可证。代码、标注和实验整理使用 AI 辅助，答辩时应按学校要求说明实际贡献。


## 第三阶段与桌面切换

本次第三阶段由 uv 调用本机 Anaconda CUDA 解释器，额外依赖位于本机 .gpu-deps。使用默认 uv 环境重训时不需要这个目录。三阶段 csv 与 reports/validation.json 记录了独立的验证集选优过程，第三阶段在第 4 轮达到最高验证 mAP50–95 52.57%，低于第二阶段 52.72%。默认版使用第二阶段。第三阶段测试 mAP50 为 75.09%，mAP50–95 为 42.74%，逐类结果见 reports/stage3.json。测试分数不参与选模。

用 uv run --locked main.py desktop --candidate 仅在当前进程内切换到第三阶段，报告与权重由 D0 同步选择。用 uv run --locked main.py test --candidate 检查这一模式。候选模式同样使用 records 保存复核数据。测试视频使用低置信度与重复帧检查暂停逻辑，不能用作精度证明。

# 视觉综合考核任务：数字 0～9 检测（YOLO11n，含选做门框）

这个仓库放视觉综合考核的提交内容。根目录对应原来的工作目录 `rbwokd`，主项目在 `final_digit_yolo/`，指定网站的页面存档和 `Camera.zip` 解压在 `downloads/`。数字检测的完整说明见 [`final_digit_yolo/README.md`](final_digit_yolo/README.md)，选做门框的说明见 [`final_digit_yolo/optional_gate/README.md`](final_digit_yolo/optional_gate/README.md)。

文中的原工作目录路径 `C:\Users\fgz\Desktop\rbwokd` 对应本仓库根目录。`.venv/`、`cache/`、`_work/` 和下载缓存没有提交；训练、评估、推理用仓库里已有的数据、权重和视频即可，重采或重录时才需要按文档重建环境。`.venv` 建在仓库根目录，并安装 `final_digit_yolo/requirements.txt`；`data.yaml` 里的 `path` 是原机器的绝对路径，换机器后改成自己这里 `final_digit_yolo/data/...` 的实际路径。

## 结果

| 项目 | 结果 |
|---|---|
| 最终数据集（Round 3） | train 802 图 / 1125 框，val 190 图 / 267 框，heldout 148 图 / 205 框；旧 test 182 图 / 249 框 |
| 最终权重 | `final_digit_yolo/runs/round3_hard_n_640_e40/weights/best.pt`（YOLO11n） |
| 旧独立 test（Ultralytics 口径） | Precision 0.9883，Recall 0.9968，mAP50 0.9950，mAP50-95 0.9328 |
| 新 heldout（conf 0.25、匹配 IoU 0.5） | TP 202 / 205，漏检 0，错分 3（1→7、2→9、6→9），FP 5；P 0.9759 / R 0.9854 / F1 0.9806 |
| Round 3 完整推理视频 | 4 段新录 1280×720@30fps，共 3348 帧 / 111.6 s；逐目标 P 0.9878 / R 0.9689 / F1 0.9782 |
| 选做门框 v5 | 旧 test mAP50-95 0.9666；新录 72 s 视频按可见门框口径统计，P 0.9978 / R 0.9894 / F1 0.9936 |

数字任务这一轮补了 7/9 的小目标、斜视和细下划线样本，仍有一个未参与训练的新 heldout 和 4 段新视频；输入尺寸对比、阈值选择、逐类错误和 6/9 混淆分析见主 README 第 11 节。门框的 v4→v5 迭代、输入尺寸对比和未解决的误报见门框 README 第 7、8 节。两部分的画面都来自课程网站 AquaVision 的渲染场景，不是真实水下实拍。

## 目录结构

```text
.
├── README.md                     # 仓库入口
├── .gitignore
├── downloads/
│   ├── aquavision_site/          # 指定网站页面与脚本存档
│   └── Camera/                   # Camera.zip 解压内容
└── final_digit_yolo/
    ├── README.md                 # 数字检测完整文档
    ├── requirements.txt
    ├── data/                     # 数字数据集（Round 2 与 Round 3）及 data.yaml
    ├── splits/                   # 划分清单与 manifest
    ├── scripts/                  # 采集、标注、训练、评估、推理、视频分析
    ├── runs/                     # 训练产物（best.pt、曲线、混淆矩阵、验证图）
    ├── reports/                  # 指标、逐类统计、错例、对比实验、标注示例
    ├── videos/                   # 原始视频、推理视频与逐帧真值
    └── optional_gate/            # 选做：门框识别、测距与方位角
```

## 环境与运行

环境是 Windows 11 x64、Python 3.12、PyTorch 2.9.1（CUDA 12.8 轮子）、Ultralytics 8.3.253，显卡是 RTX 5060 Laptop 8 GB。安装与复现步骤见 `final_digit_yolo/README.md` 第 9 节和 11.6 节，门框部分见 `optional_gate/README.md` 第 6、7.5 节。

网站存档已经在 `downloads/aquavision_site/`。重新采集前，在该目录运行 `python -m http.server 8765 --bind 127.0.0.1`。采集和录屏脚本需要 Node 的 `playwright-core`：在 `final_digit_yolo/optional_gate` 执行一次 `npm install`，把 `NODE_PATH` 指向它的 `node_modules` 再运行 `final_digit_yolo/scripts/` 下的采集脚本（命令见主 README 11.6）。已有数据和权重时不用重采。

最终验收视频是 `final_digit_yolo/videos/round3_new/inference_final/` 里的 4 段完整视频，以及其中的合并版 `all_four_full.mp4`（82.3 MB）。旧版 5 段合并的 `videos/inference_final/all_five_full.mp4` 有 105 MB，超过 GitHub 单文件 100 MB 的限制，没有提交；需要时可用 `final_digit_yolo/concat_list.txt` 和主 README 第 8.1 节的 ffmpeg 命令从 5 个分段拼回来。

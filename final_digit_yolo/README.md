# 视觉综合考核任务：数字 0～9 检测（YOLO11n）

本仓库是《视觉综合考核任务》的独立提交仓库，根目录相当于原工作目录 `rbwokd`：主项目在 `final_digit_yolo/`，网站素材在 `downloads/`，入口说明见根目录 [README.md](../README.md)。下文命令沿用原目录的写法，在仓库根目录运行并保留 `final_digit_yolo\` 前缀即可；`.venv` 建在仓库根目录并安装 `final_digit_yolo/requirements.txt`，`data.yaml` 的 `path` 改成自己机器上 `final_digit_yolo/data/...` 的实际路径。原工作目录的 `cache/`、`_work/` 不随仓库提交，只有重采、重录或重训时才需要按文内说明重建。

## 0. 结果概览

这个项目从课程指定的 AquaVision 网站取水下数字画面，做 YOLO 边界框数据集，训练 YOLO11n，完成独立测试、控制变量对比和错误分析，再用最终模型对未参与训练的视频做完整推理。下面的结果以补采 7/9 难例后的 Round 3 为最终版本，Round 2 作为基线保留在对应章节里。

| 项目 | 结果 |
|---|---|
| 最终数据集（Round 3） | train 802 图 / 1125 框，val 190 图 / 267 框，heldout 148 图 / 205 框；旧 test 182 图 / 249 框保持不变 |
| 最终权重 | `runs/round3_hard_n_640_e40/weights/best.pt`（YOLO11n，40 epochs，训练 640，验证/推理 960） |
| 旧独立 test（Ultralytics 口径） | Precision 0.9883，Recall 0.9968，mAP50 0.9950，mAP50-95 0.9328（Round 2 为 0.9137） |
| 旧独立 test（conf 0.25、匹配 IoU 0.5） | 249 个 GT：TP 249，错误 0，漏检 0，重复框 4（P 0.9842 / R 1.0 / F1 0.9920）；6、9 各 25/25 |
| 新 heldout（未参与训练，conf 0.25、IoU 0.5） | 205 个 GT：TP 202，错分 3（1→7、2→9、6→9），漏检 0，FP 5；P 0.9759 / R 0.9854 / F1 0.9806 |
| 完整推理视频（Round 3） | 4 段新录 1280×720@30fps，共 3348 帧 / 111.6 s；逐目标 Precision 0.9878、Recall 0.9689、F1 0.9782；6→6 486、9→9 519 |
| 已知短板 | 视频里 8 的召回最低（0.914，34 次错分到 3/9/5），贴边小目标漏检 110 个；大角度斜视时 6 仍会错成 9（下划线可见也会发生）；只验证了这一个仿真场景 |

先交代画面来源。指定网站是一个 three.js 水下 3D 场景，视觉画面由浏览器实时渲染，没有可以直接下载的现成图片或视频附件。我保存了网站页面源码，在本机用无头 Edge 打开存档，通过页面自身的 `setDigits`、水况选项和相机位姿摆出不同画面，再从相机 canvas 取 1280×720 帧。数字牌、下划线、水况、光照、相机运动都来自该网站，没有用公开数据集，也没有修改站点源码。所以这些画面是课程指定仿真场景内的自采数据，不是真实水下实拍；模型换到真实水体、真实数字牌或新布置后效果如何，还没有验证过。

## 1. 数据获取与划分

### 1.1 网站资源与画面来源

网站：`https://green-leaf-55cb.ovo-wxy07.workers.dev/`。页面资源存档：`downloads/aquavision_site/`（`index.html`、`app.js`、`props.js`、`rov.js`、`water.js`、`world.js`、`style.css`、`build/three.min.js`，共 8 个文件）；`Camera.zip` 解压在其同级 `downloads/Camera/`。采集脚本在 `scripts/`：`capture_dataset.js`（初采 8 个会话）、`capture_extra_train.js`（第一次补采）、`capture_extra2_train.js`（第二次补采）、`record_videos.js`（5 段推理视频）。脚本用 Node + `playwright-core` 驱动本机 Edge，打开本地静态服务 `http://127.0.0.1:8765/`（目录 `downloads/aquavision_site`）。每帧 1280×720 JPEG（quality 0.95），取自 `#cam` canvas。采集时控制号牌顺序、随机倾角、水况（training / clear / green / overcast）和相机位置、航向、俯仰，不读现成图片。需要重新采集时，先在 `downloads/aquavision_site` 下运行 `python -m http.server 8765 --bind 127.0.0.1`，再运行上述脚本；入口和输出位置写在脚本顶部。采集和录屏脚本用 Node 的 `playwright-core` 驱动 Edge，它不在 Python 依赖里：在 `final_digit_yolo\optional_gate` 执行一次 `npm install`，然后把环境变量 `NODE_PATH` 指向该目录下的 `node_modules`（见 11.6）。本文实验使用的是项目内已保存的数据，复现训练、评估、推理不需要重新采集。

### 1.2 标注方式

标注用“投影反算 + 抽查复核”的流程，没有用 LabelImg 逐个手拖：`props.js` 里 0～9 是画在 768×768 纹理上的印刷数字；6 和 9 额外画了一条下划线，纹理 y 范围到 0.835938，其他数字约到 0.7669。`DIGIT_UV`（见采集脚本）是对每张纹理实测的暗像素包围框，6、9 的 y 上界单独取到下划线底部。取框时把印刷平面的四个角投影到 1280×720 相机平面，再求外接矩形，并加 `PAD_M = 0.0015` 的余量。框包含数字和 6/9 的整条下划线，不做中心裁剪，也不遮挡数字。文字标签写 `class x_center y_center width height`（归一化到 0～1），类别 0～9 对应 `data.yaml` 的 names，每张图配同名 `.txt`。出画面、太小或两框严重重叠的帧整帧丢弃，不保留半截标注：要求框宽 ≥ 10 px、框高 ≥ 15 px、框边缘离画面至少 4 px；两框交叠超过小框面积 12% 的帧丢弃。6 和 9 的下划线保留在框内，裁剪后仍可见。

标注示例在 `reports/annotation_examples/`：`class_0.jpg`～`class_9.jpg`、`class_6_20.jpg`。其中 `class_6_20.jpg` 是 20 张含 6 的原图与框，可以核对下划线是否都被框住。逐张复核还看过 `_work/annotation_review/` 的整图拼图（内部审阅材料，不随项目提交），核对过漏标、错标、框偏和 6/9 的下划线，没有发现漏框或类别写反。

![6 类标注示例（框含下划线）](reports/annotation_examples/class_6_20.jpg)

### 1.3 清洗与近重复剔除

三段收集的候选帧数和保留数如下。筛选都在投影框生成之后、写入数据集之前完成，留下的图片和标签一一对应。

| 阶段 | 初采（tr_a–d / val_a–b / test_a–b） | 补采 1（tr_e–h） | 补采 2（tr_i–l） | 合计 |
|---|---:|---:|---:|---:|
| 候选帧 | 832 | 416 | 424 | 1672 |
| 通过画面尺寸/可见性检查 | 759 | 380 | 345 | 1484 |
| 近重复剔除 | 173 | 273 | 128 | 574 |
| 最终保留 | 586 | 107 | 217 | 910 |

近重复按“同一水况 + 相机位姿接近 + 灰度图接近”判定：相机位置差 < 0.25 m、航向/俯仰差 < 0.13 rad、灰度缩略图平均绝对误差（0～255）< 12；三条同时满足才删。补采 1、补采 2 还把新帧与已有 val/test 的位姿逐一比对，避免把训练画面选到离测试机位太近。记录的剔除数分别是 173、273、128 条（`reports/near_duplicate_exclusion.json`、`reports/extra_merge.json`、`reports/extra2_merge.json`）。val、test 的 190、182 张图没有做任何剔除。

另外用 8×8 dHash 做了粗筛审计（`reports/similarity_audit.json`）：汉明距离 ≤ 4 的对有 188 对，其中跨集合 99 对；这 99 对里同水况的 17 对，位姿差最小 0.757 m，都不满足上面的三条规则。最近的几对是相同池底背景下的不同远景拍摄，不是同一帧或相邻帧，`reports/closest_pair_sheet.jpg` 保存了最近的 8 对。局限在于仿真泳池背景本身重复度高，dHash 对齐后的相似主要来自背景纹理；如果要做到连背景都不能相似，需要按水况/场景重新分组并重训，这一步没有做。

### 1.4 划分、数量与配置

划分按会话（一段连续机位采集）整组进出，不把同一会话的帧拆到不同集合；同一会话的相机轨迹、号牌顺序和倾角种子固定。train 的 12 个会话全部来自训练采集，val 2 个、test 2 个在采集时就是独立会话，测试会话只在最终评估、推理时用过，没有参与训练、调参或选权重。

| 集合 | 来源会话 | 图片 | 框 | 多数字同框图 | 各类别图片数（0～9） |
|---|---|---:|---:|---:|---|
| train | tr_a…tr_l（12 个） | 538 | 741 | 185 | 75, 79, 77, 67, 81, 68, 79, 68, 74, 73 |
| val | val_a, val_b | 190 | 267 | 66 | 25, 26, 30, 25, 23, 28, 26, 31, 26, 27 |
| test | test_a, test_b | 182 | 249 | 60 | 28, 25, 26, 25, 26, 20, 25, 25, 24, 25 |
| 合计 | 16 个会话 | 910 | 1257 | 311 | 128, 130, 133, 117, 130, 116, 130, 124, 124, 125 |

每张图同类最多一个数字，所以各类别图片数等于框数；三个集合都包含 0～9 全部类别。各集合内类别数量最多相差约 1.2～1.4 倍（train 67～81、val 23～31、test 20～28 张）；跨集合极值约 4.05 倍（train 的 4 类 81 张，test 的 5 类 20 张），所以测试集薄弱的 5 类需要单独看召回。没有复制图片凑数。框尺寸随距离、倾斜变化较大：全部数据框宽约 10.3～105.2 px、高约 15.2～120.7 px（逐类最小、中位、最大见 `reports/dataset_stats.json`）。

划分清单有 `splits/manifest.csv`（每张图的集合、会话、水况、号牌顺序、机位、目标/框信息）、`splits/train.txt`、`splits/val.txt`、`splits/test.txt`。图片在 `data/final_digit/images/{train,val,test}`，标签在 `data/final_digit/labels/{train,val,test}`，一一对应，共 1820 个文件。`manifest.csv` 的 `classes` 列由写文件时遍历每张图的类别集合生成，311 张多类图中有 169 张的类别顺序与 0→9 相反（如 `9 6` 而非 `6 9`）；它只是索引清单，训练、评估的类别以 `labels/*.txt` 和 `data.yaml` 为准，本文各类别统计均由标签重算。

`data/final_digit/data.yaml` 内容：

```yaml
path: C:/Users/fgz/Desktop/rbwokd/final_digit_yolo/data/final_digit
train: images/train
val: images/val
test: images/test
nc: 10
names: ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
```

`path` 是本机绝对路径，换机器时改成项目实际路径。`prepare_dataset.py` 负责校验图片、标签同名对应，统计类别，生成上面的 yaml 和 `splits/`。

## 2. 训练

### 2.1 环境与模型规模

系统：Windows 11，GPU 为 RTX 5060 Laptop（8 GB 显存，CUDA 12.8），ffmpeg 位于 `D:\ffmpeg\bin\ffmpeg.exe`。Python 3.12.13，独立虚拟环境 `.venv`（uv 创建），关键包：`ultralytics 8.3.253`、`torch 2.9.1+cu128`、`torchvision 0.24.1+cu128`、`numpy 1.26.4`、`opencv-python 4.10.0.84`、`pillow 11.0.0`、`matplotlib 3.9.2`、`polars 2.2.0`；完整列表见 `requirements.txt`。模型选 YOLO11n（官方预训练 `yolo11n.pt`，权重文件 5.4 MB），是参数量最小的一档。8 GB 显存足够跑 batch 16、640 输入，单次 40 epochs 约 3～5 分钟，能在有限机时内完成两轮训练加三个输入尺寸的验证对比。没有用更大模型，是设备和时间预算下的取舍；精度还能不能提升见第 6 节。训练数据在 640 输入下多为 16～40 px 的小目标；4 GB 级显存的机器不适合更大的 batch，这里只用本机 8 GB 完成。

```bash
cd C:\Users\fgz\Desktop\rbwokd
# 基线
.\.venv\Scripts\python.exe final_digit_yolo\scripts\train_yolo.py --name baseline_n_640_e40 --epochs 40 --imgsz 640 --batch 16 --workers 2
# 第二轮（补数据后，除 workers 外参数与基线相同）
.\.venv\Scripts\python.exe final_digit_yolo\scripts\train_yolo.py --name round2_extra_n_640_e40 --epochs 40 --imgsz 640 --batch 16 --workers 4
```

### 2.2 参数选择

`epochs=40`、`patience=25`、`batch=16`、`imgsz=640`、`seed=0`、`deterministic=True`、`amp=True`、`device=0`、`optimizer=auto`、`lr0=0.001`、`workers=2/4`。增强：mosaic=1.0、close_mosaic=10、scale=0.5、hsv_h=0.015、hsv_s=0.7、hsv_v=0.4；不做水平、垂直翻转（`fliplr=0`、`flipud=0`）、mixup=0、erasing=0、degrees=0。数字翻转后会变成不存在的符号，旋转也不改变数字身份，但这里只保留较小的随机缩放、颜色和亮度扰动以及 mosaic 组合，避免把 6/9 和下划线翻坏。

40 epochs 是根据样本量（538 张训练图、741 个框）和两轮曲线都收敛到末轮定的；验证指标在最后几轮已基本平稳，继续加到 100 轮没有依据，见 6.3。完整参数保存在 `runs/*/args.yaml`、`runs/*/train_args_cli.json`，耗时在 `wall_time.txt`：基线 172.4 s，第二轮 270.8 s。

### 2.3 训练结果

两轮都完整跑了 40 epochs，Ultralytics 按验证集 fitness 选出的 `best.pt` 都落在第 40 轮。本环境 Ultralytics 8.3.253 的 fitness 直接取 mAP50-95（`Metric.fitness` 的权重为 `[0, 0, 0, 1]`），两轮 `best.pt` 记录的 fitness 为 0.7563 / 0.88072，对应的 mAP50-95 也是 0.7563 / 0.88072。训练曲线见 `runs/baseline_n_640_e40/results.png`、`runs/round2_extra_n_640_e40/results.png`；训练 batch 图在各自 `train_batch*.jpg`。第二轮 640 输入在验证集上的最终指标（`runs/eval/round2_i640_val/metrics.json`）：P 0.9647、R 0.9329、mAP50 0.9813、mAP50-95 0.8867。基线同口径为 P 0.9043、R 0.7621、mAP50 0.8948、mAP50-95 0.7607。这组对比在第 6 节展开。

![第二轮训练曲线](runs/round2_extra_n_640_e40/results.png)

## 3. 评估口径与验证集结果

评估用 `scripts/eval_yolo.py` 调 Ultralytics `model.val`，与训练时的验证分开跑。本节和对比实验都在验证集（val）上做，独立测试集留到第 7 节方案冻结后再评估；除冻结后用同一权重、同一参数做的一次复算外，没有再用 test 做任何选择或调参。

```bash
cd C:\Users\fgz\Desktop\rbwokd
.\.venv\Scripts\python.exe final_digit_yolo\scripts\eval_yolo.py --weights final_digit_yolo\runs\round2_extra_n_640_e40\weights\best.pt --split val --imgsz 640 --conf 0.001 --iou 0.7 --name round2_i640_val --plots
```

```bash
cd C:\Users\fgz\Desktop\rbwokd
.\.venv\Scripts\python.exe final_digit_yolo\scripts\eval_yolo.py --weights final_digit_yolo\runs\round2_extra_n_640_e40\weights\best.pt --split val --imgsz 640 --conf 0.001 --iou 0.7 --name round2_i640_val --plots
```

两套统计的阈值不同，下面分开说明。Ultralytics 指标用 `conf=0.001`（保留大量低分预测来算 AP/PR 曲线）、预测 NMS IoU 0.7、batch 8、device 0；P/R/mAP50/mAP50-95 直接取 `metrics.json` 的 `results_dict`，mAP50-95 是 IoU 0.50:0.05:0.95 的平均 AP，混淆矩阵图也由这次验证生成。逐类计数用自写匹配：`scripts/predict_dataset.py` 输出 `conf=0.25`、NMS IoU 0.7 的预测，`scripts/analyze_predictions.py` 按 IoU=0.5、置信度从高到低做一对一贪心匹配，统计每类 TP、错分、漏检、误检。这个更高阈值下的计数用于错例分析，其 P/R/F1 与上面的 Ultralytics 指标不是同一组数，不要相加或互相校验。

100 多张小图的验证集在 conf=0.001 下，P/R 与 0.25 匹配口径也不是同一组数：例如 test 官方 P/R 为 0.9928/0.9838，而 conf 0.25、IoU 0.5 匹配为 P 0.9801、R 0.9880（TP 246 / GT 249）。报告同时保留两套结果，核心指标以官方 `metrics.json` 为准。

基线模型在 val 上（imgsz=640、conf 0.25、IoU 0.5）：267 个 GT，正确 207、错分 27、漏检 33、误检 35（其中 8 个重复框、27 个跨类框），P 0.8554、R 0.7753、F1 0.8134。逐类文件在 `reports/errors_baseline_val_i640/`；`reports/errors_baseline_val/` 是早先 imgsz=800 的旧诊断，不用于这里的 640 同口径对比。弱类集中在 9、8、0、6、7、5：

| 类别 | GT | 正确 | 错分 | 漏检 | 误检 | P | R |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 25 | 19 | 0 | 6 | 7 | 0.731 | 0.760 |
| 5 | 28 | 22 | 4 | 2 | 1 | 0.957 | 0.786 |
| 6 | 26 | 20 | 2 | 4 | 5 | 0.800 | 0.769 |
| 7 | 31 | 24 | 3 | 4 | 2 | 0.923 | 0.774 |
| 8 | 26 | 19 | 3 | 4 | 6 | 0.760 | 0.731 |
| 9 | 27 | 14 | 8 | 5 | 2 | 0.875 | 0.519 |

## 4. 对比实验（验证集，控制变量）

### 4.1 输入尺寸 imgsz

固定第二轮的 `best.pt`、数据、`conf=0.001`、NMS IoU=0.7、batch=8，只改 `--imgsz`，在 val 上各跑一次。命令形式：

```bash
.\.venv\Scripts\python.exe final_digit_yolo\scripts\eval_yolo.py --weights final_digit_yolo\runs\round2_extra_n_640_e40\weights\best.pt --split val --imgsz 800 --conf 0.001 --iou 0.7 --name round2_i800_val
```

`640`、`960` 两次把 `--imgsz` 与 `--name` 对应替换即可。三份 `metrics.json` 在 `runs/eval/round2_i{640,800,960}_val/`。

| imgsz | Precision | Recall | mAP50 | mAP50-95 | 预处理 ms/图 | 推理 ms/图 | 后处理 ms/图 | 评估总耗时 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 640 | 0.9647 | 0.9329 | 0.9813 | 0.8867 | 0.42 | 1.46 | 0.54 | 6.86 s |
| 800 | 0.9912 | 0.9653 | 0.9902 | 0.9128 | 0.64 | 2.09 | 0.56 | 6.99 s |
| 960 | 0.9897 | 0.9793 | 0.9930 | 0.9123 | 0.83 | 2.93 | 0.59 | 7.02 s |

选 960 作为最终推理尺寸：Recall 从 0.9653 提到 0.9793，mAP50 最高；mAP50-95 比 800 只低 0.0005，可视为同一水平，而 9 类等小目标更受益。代价是单图推理 2.93 ms 对 2.09 ms（约 1.4 倍），总量仍是几千分之一秒，远小于读帧、编码耗时，可以接受。基线模型也有同样趋势（640→960：R 0.7621→0.8617，mAP50-95 0.7607→0.8147），说明对小目标增大输入尺寸确实有帮助。

### 4.2 置信度阈值（辅助）

在 val 上用第二轮 960 的预测做了 conf=0.05～0.60 的扫描（`reports/conf_sweep_val.csv`）：conf 0.25 时 TP 264、FP 4、FN 3、F1 0.9869；0.30 时 TP 264、FP 2、FN 1、F1 0.9906；0.60 时 F1 0.9868。0.30 的 F1 只高 0.0037，差别相当于少两个重复框、多一个漏检；视频演示更怕漏掉目标，因此固定 conf=0.25 用于视频推理，并在最终测试前定下，没有拿 test 去扫阈值。最终配置在测试前冻结为：`round2_extra_n_640_e40/weights/best.pt`、`imgsz=960`、`conf=0.25`、`NMS IoU=0.7`。

## 5. 错误分析

### 5.1 基线在验证集上的错误

基线 640 的 val 错例在 `reports/errors_baseline_val_i640/`（`error_sheet_*.jpg`、`errors.json`）。错得最多的是 9、8、6，0、7、5 的召回也偏低：9 类 27 个 GT 里错 8、漏 5，只正确 14 个：错分里 4 次判成 0、4 次判成 6。9 和 6 字形只差方向，下划线在远景或倾斜时只有一两个像素，基线没有稳定利用它；9 被读成 0 的次数与读成 6 一样多，说明下划线和圆环在小目标上一起丢了，不只是 6/9 方向混淆。

6 类 26 个 GT 里错 2、漏 4：1 次判成 0、1 次判成 8，没有 6→9。8 类 26 个 GT 里错 3、漏 4，分别判成 0、1、4；受水纹、倾斜和低对比影响，8 的两个小圈在缩小后容易糊成一个，或与 0/1/4 的局部笔画混淆。7 类 31 个 GT 里错 3、漏 4，3 次错分全是 7→1（斜视时细长竖笔被读成 1）；5 类 28 个 GT 里错 4（1 次 5→4、3 次 5→8）、漏 2。0 类 25 个 GT 里漏 6，另有 7 个误检，主要是其他数字被判成 0，不是纯背景误报。这些是模型在小、斜、模糊条件下的错误；标注框本身完整包含下划线，不是标注把线切掉导致的（见 `reports/annotation_examples/class_6_20.jpg`）。

### 5.2 最终模型在验证集上的变化

补数据后的第二轮在 val（conf 0.25、IoU 0.5）只有 3 个错分、0 个漏检、4 个 FP（3 个跨类错分框 + 1 个重复框）；6 类 26/26 全对，9 类 26/27，唯一错误是一个 9 被读成 3。补采的远景、斜视、小目标样本把基线里最严重的 6/9 错分和远小漏检压下去了；但 8 类仍有 2 个错分，3 类有 3 个跨类 FP，说明近景、远景的类间边界还没完全干净。

### 5.3 完整视频里的错误

视频的逐帧预测在 `_work/video_infer/*/preds.json`，统计在 `reports/video_infer/`。整体 6765 个投影 GT 中正确 6567、错分 72、漏检 126、误检 44（P 0.9826、R 0.9707、F1 0.9819）。把目标和预测框按 IoU 0.5 贪心匹配后拆开看：完整目标与边缘目标差别很大：6419 个完整在画面内的 GT 只有 42 次错分、14 次漏检，逐目标召回约 99.13%；346 个已经部分出画、被截断的 GT 贡献了 112 次漏检和 30 次错分，占全部漏检的约 89%。整体 R 0.9707 主要被画面边缘截断拉低，不是完整目标都认不出来。9 类最弱：641 个 GT 中正确 600（93.6%），错分 26、漏检 15。完整目标的错分里，9→8 有 9 次、9→3 有 9 次；9 的框被读成 8 时，下划线要么只剩模糊的短横，要么被水纹、倾斜吞掉；读成 3 的多是远景小框。6 类完整目标没有错分，6→8（3 次）和 6→9（2 次）都发生在边缘截断样本里。6 类的视频正确率 97.9%，9 类 93.6%，差距真实存在。

其余错分主要在 8、3、5：完整目标里 3→2 有 7 次、8→4 有 5 次、8→3 有 4 次，5 也有少量 2/4/6/8 的混淆。多数出现在远景或斜视，8 和 3 都是双环，缩小后环形和开口只差几个像素。误检：44 个预测框没有匹配到 GT，其中 33 个是与已命中框高度重叠的重复框（按类别 NMS 后仍留下跨类别的重复框，如 6 与 5、9 与 3 同时出现在同一目标附近），其余是少量错分预测在预测类别上计的 FP。33 个重复框按“预测类别”统计为：9 类 7 个、8 类 7 个、2 类 6 个、3 类 5 个、5 类 3 个、4 类 2 个、6 类 2 个、7 类 1 个，0 类和 1 类没有，主要不是背景误报。明细见 `reports/video_infer/video_errors.json` 中 `reason` 为 `duplicate_fp` 的记录。置信度：72 次错分里 21 次预测置信度 ≤0.4，40 次 ≤0.5；一部分错例是低置信度下的犹豫，但仍有高置信度错分（例如远景 9→3），只靠提高阈值解决不了。典型错例图：`reports/video_review/misclass_cases*.jpg`、`reports/video_review/six_nine_zoom.png`；逐段缩略图 `vid_0x_overview.jpg`；原始错例数据 `reports/video_infer/video_errors.json`。测试集错例在 `reports/errors_final_test/`，见第 7 节。

## 6. 改进

### 6.1 改了什么

对比基线（214 张 train / 298 框）和最终（538 张 train / 741 框），改了三处：补采训练数据两次：`tr_e–tr_h` 和 `tr_i–tr_l` 共 840 个候选，清洗后保留 107 + 217 = 324 张。补采重点是更小、更远、斜视、目标靠边、多数字同框以及 green/overcast 水况；每批都按同样的位姿和灰度规则跟已有 val/test 去重，val/test 的图片和标签完全没动。输入尺寸从 640 提到 960（验证集控制变量，见第 4 节）。保留固定增强和小模型：没有加 epochs，也没有换大模型，避免把设备时间花在没有验证依据的地方。

### 6.2 效果

验证集 640 同口径（Ultralytics 指标，同时给出 conf 0.25 匹配计数）：

| 模型 | train 图/框 | P | R | mAP50 | mAP50-95 | conf .25 匹配：TP/错分/漏检/FP |
|---|---:|---:|---:|---:|---:|---|
| 基线 | 214 / 298 | 0.9043 | 0.7621 | 0.8948 | 0.7607 | 207 / 27 / 33 / 35 |
| 第二轮 | 538 / 741 | 0.9647 | 0.9329 | 0.9813 | 0.8867 | 264 / 3 / 0 / 4 |

逐类看，阈值 0.25 时基线→第二轮：6 类正确 20→26（GT 26）、9 类 14→26（GT 27）、8 类 19→24（GT 26）、1 类 22→26（GT 26）、7 类 24→31（GT 31）、0 类 19→25（GT 25）。基线中的 9→6 4 次在第二轮降为 0 次，6→9 两轮都是 0 次；9 仅剩 1 次 9→3。代价是 0.25 阈值下 3 类多了 3 个跨类 FP、8 类仍有 2 个 8→3 错分，所以不能算全好了。

补数据加输入尺寸后，最终模型在独立 test 上 P/R/mAP50/mAP50-95 = 0.9928/0.9838/0.9950/0.9137；视频中完整目标的召回约 99.1%。这两项是各自数据上的结果，不能拿视频目标级统计和图片级 mAP 直接比较。

### 6.3 为什么停在这里

两轮都在第 40 轮取得最佳验证 mAP50-95（也就是本版本的 fitness：0.7563 / 0.88072），曲线后段没有继续明显上升；补数据带来的提升远大于继续调 epoch 的预期。剩余错误集中在三类：视频边缘截断（贡献了约 89% 的漏检）、9 在远小斜视下的外观混淆（26 次错分中 18 次为完整目标的 9→8 或 9→3）、以及跨类别的重复框。前两类需要补更小、更斜、下划线只剩 1–2 px 的新训练样本，或者换更能利用细线的输入分辨率、模型；第三类可以在推理端试按类别无关 NMS 或再调 iou，但会牵动已验证的阈值，没有在最终测试后回头改。这些是下一步的优先项，当前版本不再继续加轮数。

## 7. 最终测试

配置冻结后，在独立 test（182 图、249 框，test_a/test_b 两个从未用于训练、验证或选参的采集会话）上完成最终评估。之后只把同一权重、同一命令原样重跑一次用于核对指标可复现，两次结果一致，没有据此改模型或阈值：

```bash
cd C:\Users\fgz\Desktop\rbwokd
.\.venv\Scripts\python.exe final_digit_yolo\scripts\eval_yolo.py --weights final_digit_yolo\runs\round2_extra_n_640_e40\weights\best.pt --split test --imgsz 960 --conf 0.001 --iou 0.7 --name final_test_round2_i960 --plots
```

### 7.1 核心指标

核心指标来源：`runs/eval/final_test_round2_i960/metrics.json`（Ultralytics `model.val`，conf 0.001、NMS IoU 0.7，match 由验证器内部完成；mAP50-95 为 IoU 0.50:0.05:0.95 的平均 AP）。Precision 0.99275、Recall 0.98384、mAP50 0.99500、mAP50-95 0.91372，评估耗时 8.91 s，推理速度 2.98 ms/图（batch 8 预处理+后处理另计）。

方案冻结后，我用同一权重、同一命令重跑了一次，输出单独保存在 `reports/recheck_final_test_metrics.json`（P 0.99275、R 0.98384、mAP50 0.99500、mAP50-95 0.91372，与前面的核心指标一致）；同一权重按 conf 0.25 重跑逐图预测并重新匹配，结果在 `reports/recheck_final_test_errors_summary.json`，249 GT、251 预测、246 TP、5 FP、3 FN，与 `reports/errors_final_test/summary.json` 一致。

逐类（同一次 val 输出的 `per_class`，conf 0.001 的 AP/PR 口径）：

| 类别 | Precision | Recall | F1 | AP50 | AP50-95 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.9936 | 1.0000 | 0.9968 | 0.9950 | 0.9148 |
| 1 | 0.9814 | 1.0000 | 0.9906 | 0.9950 | 0.8931 |
| 2 | 0.9860 | 1.0000 | 0.9930 | 0.9950 | 0.9248 |
| 3 | 1.0000 | 0.9485 | 0.9736 | 0.9950 | 0.9485 |
| 4 | 0.9914 | 1.0000 | 0.9957 | 0.9950 | 0.9124 |
| 5 | 0.9909 | 1.0000 | 0.9954 | 0.9950 | 0.9438 |
| 6 | 0.9942 | 1.0000 | 0.9971 | 0.9950 | 0.9469 |
| 7 | 1.0000 | 0.8899 | 0.9417 | 0.9950 | 0.8380 |
| 8 | 0.9916 | 1.0000 | 0.9958 | 0.9950 | 0.9273 |
| 9 | 0.9984 | 1.0000 | 0.9992 | 0.9950 | 0.8877 |

6 和 9 的 AP50 都是 0.9950，Recall 都是 1.0000；6 的 AP50-95 0.9469，9 为 0.8877（框定位和得分的整体稳定性略低于 6）。7 类 AP50-95 最低 0.8380，Recall 0.8899，是另一个薄弱类。

![最终测试 Ultralytics 混淆矩阵](runs/eval/final_test_round2_i960/confusion_matrix.png)

上图是 Ultralytics 在 `conf=0.001` 下生成的混淆矩阵（纵轴 Predicted，横轴 True，保留低分预测，所以右下有少量背景、低置信格）；它与下面的 0.25 阈值匹配表不是同一组预测。

### 7.2 逐类正确/错分/漏检/误检

阈值：`conf=0.25`，NMS IoU 0.7，匹配 IoU 0.5（贪心一对一，按置信度从高到低）。来源：`reports/errors_final_test/per_class.csv`、`details.json`、`confusion_matrix_matching.png`。

| 类别 | GT | 正确 | 错分 | 漏检 | 误检（合计） | 其中跨类错分框 | 其中重复框 | P | R | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 28 | 28 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| 1 | 25 | 25 | 0 | 0 | 2 | 2 | 0 | 0.9259 | 1.0000 | 0.9615 |
| 2 | 26 | 26 | 0 | 0 | 1 | 1 | 0 | 0.9630 | 1.0000 | 0.9811 |
| 3 | 25 | 24 | 1 | 0 | 0 | 0 | 0 | 1.0000 | 0.9600 | 0.9796 |
| 4 | 26 | 26 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| 5 | 20 | 20 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| 6 | 25 | 25 | 0 | 0 | 1 | 0 | 1 | 0.9615 | 1.0000 | 0.9804 |
| 7 | 25 | 23 | 2 | 0 | 1 | 0 | 1 | 0.9583 | 0.9200 | 0.9388 |
| 8 | 24 | 24 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| 9 | 25 | 25 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| 合计 | 249 | 246 | 3 | 0 | 5 | 3 | 2 | 0.9801* | 0.9880* | — |

*合计 P/R 是按本表 TP/(TP+FP)、TP/(TP+FN) 复算的匹配口径值；其中 5 个 FP = 3 个错分框（已计入预测类别的 FP）+ 2 个重复框。核心指标以 7.1 的 Ultralytics P 0.99275、R 0.98384 为准。

5 个真实错误事件（`reports/errors_final_test/errors.json`，对应 `error_sheet_1.jpg`），按 4 张图列出如下：

1. `test_a_0052`：GT 7 → 预测 1，conf 0.353，IoU 0.861。框贴近但倾斜的 7 被判成 1，是唯一低于 0.4 的错分。
2. `test_a_0055`：GT 7 → 预测 1，conf 0.886，IoU 0.787；同一张图另有一个预测 7，conf 0.466，与这个 7 重叠（重复框），即“高置信度错成 1 + 跨类重复 7”叠加。
3. `test_a_0063`：GT 3 → 预测 2，conf 0.763，IoU 0.884。目标较小且偏斜，3 和 2 的开口在低分辨率下接近。
4. `test_b_0071`：GT 5 被正确识别的同时，叠了一个预测 6（conf 0.752，与 5 的 GT IoU 0.920）。这是跨类别重复框，不是把 5 认成 6。

6、9 在 test 上各 25/25 全对，conf 0.25 下没有漏检。官方矩阵在 conf 0.001 有少量低分背景、错分格，本表的“0 漏检”只指 0.25 阈值后没有再留漏检。

![最终测试错例](reports/errors_final_test/error_sheet_1.jpg)

### 7.3 最终错误归因

7→1（占 3 个错分中的 2 个）：两张 7 都倾斜且框较窄，7 的横画在低分辨率、水纹下像 1 的顶部小帽，模型把细长竖画当成 1。不是标注错，GT 框完整包含 7 的印刷区域。下一步应补拍、补渲染类似倾斜角度的 7，并在 7 与 1 的混淆上单独看验证集曲线。3→2：小目标，3 的开口被缩成接近闭合的弧；是外观和尺度混淆，不是下划线问题。重复 5/6 与 7/1：YOLO 默认按类别分别做 NMS，同一个数字位置上不同类别的框不会互相抑制，匹配时其中一个成为重复 FP。可以在推理端试类别无关 NMS 或降低 iou 阈值，但要重新在 val 上验证，本次没有在最终测试后调。

## 8. 完整推理视频

### 8.1 视频素材与生成方式

`videos/raw/` 是 5 段未参与训练的新录视频：`vid_01_clear`、`vid_02_green`、`vid_03_overcast`、`vid_04_training`、`vid_05_green_b`，都是 1280×720@30fps、每段 859 帧（28.6 s），H.264/yuv420p MP4。每段使用新的号牌顺序、新的倾角随机种子和不同水况，相机由 `record_videos.js` 的轨迹函数控制：每段 37 个停靠点（`buildStops`：L 阶段 10 个近景、M 阶段 10 个中景、H 阶段 10 个远景、O 阶段 7 个斜视），包含近景、中景、远景、左右移动、抬起、俯冲和斜视；脚本里没有遮挡相位，也没有专门制造遮挡。每个数字每段被安排为 3～4 个停靠点的目标，在停靠点之间的移镜过渡帧中也可能出现；这些号牌顺序、倾角种子和轨迹都没有出现在训练、验证、测试集采集脚本中。`videos/gt/vid_0x/{meta.json,frames.json}` 是对应的逐帧投影真值，只用于统计，不参与推理输入。

`infer_video.py` 用 OpenCV 读原始 MP4，逐帧送最终 `best.pt`，把检测框、类别数字和置信度画在帧上，再经 ffmpeg 编码为 H.264 MP4；不抽帧、不剪接、不删失败片段，每段 859 帧全部输出（5 段共 4295 帧）。标签放在框的上方、下方或侧边，避开其他框和 GT 区域；框线为 1～2 px，数字牌和下划线保持可见。合并版按原顺序把 5 段串成完整文件。

```bash
cd C:\Users\fgz\Desktop\rbwokd
.\.venv\Scripts\python.exe final_digit_yolo\scripts\infer_video.py --weights final_digit_yolo\runs\round2_extra_n_640_e40\weights\best.pt --imgsz 960 --conf 0.25 --iou 0.7
```

输出在 `videos/inference_final/`：`all_five_full.mp4` 是 5 段按顺序合并的完整推理视频（本地合并版，105.2 MB）；分段文件为 `videos/inference_final/vid_01_clear.mp4`（clear 水况完整推理，859 帧，19.0 MB）、`videos/inference_final/vid_02_green.mp4`（green，859 帧，23.1 MB）、`videos/inference_final/vid_03_overcast.mp4`（overcast，859 帧，19.0 MB）、`videos/inference_final/vid_04_training.mp4`（training，859 帧，20.7 MB）、`videos/inference_final/vid_05_green_b.mp4`（green 水况、另一组号牌/轨迹，859 帧，23.4 MB）。

查看时直接播放 `videos/inference_final/all_five_full.mp4`（约 2 分 23 秒，1080p 屏幕可以直接看）；想按水况看就点五个分段文件。GitHub 单文件限制 100 MB，所以 `all_five_full.mp4` 不纳入 Git，仓库中放 5 个分段文件和 `concat_list.txt`，播放这 5 个分段即可看到全部 4295 帧；需要单文件时按下面的命令合并：

```bash
# 在 final_digit_yolo 下执行；concat_list.txt 按顺序列 5 个分段
D:\ffmpeg\bin\ffmpeg.exe -y -f concat -safe 0 -i concat_list.txt -c copy videos/inference_final/all_five_full.mp4
```

`concat_list.txt` 的内容是 5 行 `file 'videos/inference_final/vid_0x_*.mp4'`，路径相对 `final_digit_yolo` 运行目录。我按上面的清单和命令在 `final_digit_yolo/` 下重跑过合并：输出 1280×720、30 fps、4295 帧，与交付的 `all_five_full.mp4` 逐帧 framemd5 对比无差异。

### 8.2 视频推理覆盖与效果

统计程序 `scripts/analyze_video.py` 读逐帧预测和投影 GT，GT 和预测均限制在完整 1280×720 画面内；`conf=0.25`、NMS IoU 0.7、匹配 IoU 0.5、贪心一对一。输出 `reports/video_infer/video_metrics.json`、`video_per_class.csv`、`video_errors.json`，以及 `reports/video_review/` 的逐段总览和错例图。GT 是投影真值，不是手工框；边缘截断的目标框是 clipped 后的框，会被统计，但单列为部分目标。

逐段总体：

| 视频 | 水况 | 帧 | GT | 预测 | 正确 | 错分 | 漏检 | 误检 | P | R | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vid_01_clear | clear | 859 | 1352 | 1337 | 1317 | 13 | 22 | 7 | 0.9850 | 0.9741 | 0.9843 |
| vid_02_green | green | 859 | 1359 | 1334 | 1305 | 20 | 34 | 9 | 0.9783 | 0.9603 | 0.9764 |
| vid_03_overcast | overcast | 859 | 1349 | 1340 | 1328 | 6 | 15 | 6 | 0.9910 | 0.9844 | 0.9899 |
| vid_04_training | training | 859 | 1353 | 1345 | 1318 | 16 | 19 | 11 | 0.9799 | 0.9741 | 0.9828 |
| vid_05_green_b | green | 859 | 1352 | 1327 | 1299 | 17 | 36 | 11 | 0.9789 | 0.9608 | 0.9760 |
| 合计 | — | 4295 | 6765 | 6683 | 6567 | 72 | 126 | 44 | 0.9826 | 0.9707 | 0.9819 |

逐类：

| 类别 | GT | 正确 | 错分 | 漏检 | 误检 | P | R | F1 | 正确帧数 | 正确出现的停靠点数 | 正确框宽范围（中位） | 正确框高范围（中位） |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0 | 741 | 730 | 0 | 11 | 8 | 0.9892 | 0.9852 | 0.9872 | 730 | 55 | 13.3–53.9 (17.2) | 13.4–77.2 (24.2) |
| 1 | 631 | 618 | 2 | 11 | 1 | 0.9888 | 0.9794 | 0.9841 | 618 | 44 | 9.4–45.8 (12.5) | 15.7–77.6 (23.5) |
| 2 | 679 | 662 | 3 | 14 | 7 | 0.9721 | 0.9750 | 0.9735 | 662 | 49 | 14.2–71.5 (19.7) | 15.4–86.6 (24.1) |
| 3 | 712 | 689 | 10 | 13 | 5 | 0.9691 | 0.9677 | 0.9684 | 689 | 51 | 13.3–63.1 (17.9) | 12.7–83.1 (23.7) |
| 4 | 578 | 564 | 0 | 14 | 2 | 0.9809 | 0.9758 | 0.9783 | 564 | 37 | 14.2–64.3 (19.6) | 16.5–78.5 (24.5) |
| 5 | 718 | 697 | 9 | 12 | 3 | 0.9873 | 0.9708 | 0.9789 | 697 | 49 | 13.0–58.4 (17.4) | 16.5–84.9 (24.6) |
| 6 | 656 | 642 | 6 | 8 | 2 | 0.9907 | 0.9787 | 0.9847 | 642 | 46 | 15.4–65.4 (19.5) | 12.0–87.5 (25.0) |
| 7 | 731 | 715 | 0 | 16 | 2 | 0.9972 | 0.9781 | 0.9876 | 715 | 54 | 15.2–59.2 (18.9) | 13.5–81.2 (23.9) |
| 8 | 678 | 650 | 16 | 12 | 7 | 0.9673 | 0.9587 | 0.9630 | 650 | 47 | 13.1–59.1 (17.6) | 16.5–81.9 (25.5) |
| 9 | 641 | 600 | 26 | 15 | 7 | 0.9836 | 0.9360 | 0.9592 | 600 | 46 | 13.4–62.9 (17.4) | 15.9–95.6 (28.9) |

“正确帧数/停靠点/框尺寸”来自 `video_metrics.json` 的 `coverage`：0～9 每类在 5 段视频里都有正确识别；表中“正确出现的停靠点数”按 `coverage.distinct_stops_total` 统计，是该类至少被正确检出一次的不同（视频, 停靠点）对数（包含停靠点之间的移镜过渡帧），各类覆盖 37～55 个，每类至少 3 个不同画面、位置、大小的样例，课程要求已满足。每段都有多数字同框（`_work/videos/*` 的覆盖计划与 `reports/video_infer/video_metrics.json` 中逐帧 GT 数）。`reports/video_review/vid_0x_overview.jpg` 每张拼了该段多个时刻，可以快速看到整段内容完整，框、类别和置信度都在图内。`all_five_full.mp4` 与 5 个分段都经 ffmpeg 解码检查，帧数、时长、分辨率、帧率一致。

6/9 的成功样例拼图：`reports/video_review/six_nine_zoom.png`，6 的框包含下方短横线，9 的框也包住下划线，说明标注方式在视频推理里保留了区分特征。9 的 26 次错分全部保留，没有删掉：其中 18 次发生在完整入镜的目标上（9→8 9 次、9→3 9 次，主要为远景或斜视小目标），其余 8 次与边缘截断有关（9→1 5 次，9→5、9→2、9→8 各 1 次）。

### 8.3 视频误差分析与改进方向

结合 test 和视频看，test 上 6/9 全对、指标接近饱和；视频整体仍有 72 次错分和 126 次漏检，其中 112 个漏检来自部分出画的边缘目标，完整目标召回约 99.1%。9 是视频里最不稳的类：下划线在远小斜视时容易丢，出现 9→8、9→3；6 在完整目标里稳定，只有边缘截断时才出现 6→8、6→9。另一个明显问题是同位置跨类别重复框（33 个），来自按类别 NMS。优先改进顺序：补“9 在下划线只剩 1–2 px、强斜视、远景”的训练、验证样本，或直接把输入提高到 1280 并重训（显存、时间足够才做）；重点监控 9→8、9→3。视频端对边缘目标做 padding、把越界目标排除出最终指标，或先裁剪再重推理；但最终展示要保留完整原视频和真实错误。推理端试类别无关 NMS，在 val 上确认不会误伤多数字相邻的情况（多数字本来就近），再更新视频。7 类的 test 错例（7→1）和 AP50-95 偏低，补倾斜 7 的样本；6/9 的 AP50 已经很高，继续提升主要靠定位质量与细线特征。

## 9. 复现与目录

### 9.1 目录

```text
final_digit_yolo/
├── README.md
├── requirements.txt
├── data/final_digit/        # data.yaml；images/labels 的 train/val/test；三份 caption_manifest
├── data/final_digit_v3/     # Round 3：train/val/heldout 与 data_heldout.yaml
├── splits/                  # manifest.csv, train.txt, val.txt, test.txt
├── scripts/                 # 采集、清洗合并、校验、训练、评估、匹配分析、推理与视频统计
├── runs/
│   ├── baseline_n_640_e40/             # 基线：best.pt、结果图、results.csv、args
│   ├── round2_extra_n_640_e40/         # 第二轮：best.pt、曲线、验证图、混淆矩阵、args
│   ├── round3_hard_n_640_e40/          # Round 3：best.pt、曲线、混淆矩阵、验证 batch 图
│   └── eval/                           # 各 imgsz 的 val、旧 test 与 heldout 评估
├── reports/                 # 数据集统计、近邻审计、标注示例、错例、视频评估、Round 3 结果
├── videos/
│   ├── raw/                 # 5 段未参与训练的原始视频
│   ├── gt/                  # 逐帧投影真值（统计用）
│   ├── inference_final/     # 5 段完整推理视频 + 本地合并版
│   └── round3_new/          # Round 3 新录 4 段：raw/、gt/、inferred/、inferred_preds/
├── optional_gate/           # 选做门框识别（数据、v5 权重、报告、视频）
└── concat_list.txt          # ffmpeg 合并 5 个分段的输入清单
```

`_work/` 在仓库根目录下，和 `final_digit_yolo/` 同级，放采集缓存、逐帧图、审阅中间件等，不提交。

### 9.2 常用命令汇总

在仓库根目录（原工作目录 `C:\Users\fgz\Desktop\rbwokd`）下运行，Python 用根目录的 `.venv`。训练命令见 2.1，最终测试命令见第 7 节，视频推理命令见 8.1；其余步骤如下：

```bash
# 校验数据集并重写 splits / data.yaml
.\.venv\Scripts\python.exe final_digit_yolo\scripts\prepare_dataset.py
# 验证集 imgsz 对比（固定 best.pt 与其它参数）
.\.venv\Scripts\python.exe final_digit_yolo\scripts\eval_yolo.py --weights final_digit_yolo\runs\round2_extra_n_640_e40\weights\best.pt --split val --imgsz 640 --conf 0.001 --iou 0.7 --name round2_i640_val
.\.venv\Scripts\python.exe final_digit_yolo\scripts\eval_yolo.py --weights final_digit_yolo\runs\round2_extra_n_640_e40\weights\best.pt --split val --imgsz 800 --conf 0.001 --iou 0.7 --name round2_i800_val
.\.venv\Scripts\python.exe final_digit_yolo\scripts\eval_yolo.py --weights final_digit_yolo\runs\round2_extra_n_640_e40\weights\best.pt --split val --imgsz 960 --conf 0.001 --iou 0.7 --name round2_i960_val
# 逐图预测 + 逐类匹配（conf 0.25、IoU 0.5）
.\.venv\Scripts\python.exe final_digit_yolo\scripts\predict_dataset.py --weights final_digit_yolo\runs\round2_extra_n_640_e40\weights\best.pt --split test --imgsz 960 --conf 0.25 --iou 0.7 --out final_digit_yolo\reports\preds_final_test_i960.json
.\.venv\Scripts\python.exe final_digit_yolo\scripts\analyze_predictions.py --preds final_digit_yolo\reports\preds_final_test_i960.json --labels final_digit_yolo\data\final_digit\labels\test --images final_digit_yolo\data\final_digit\images\test --conf 0.25 --iou 0.5 --outdir final_digit_yolo\reports\errors_final_test --tag final_test
# 基线 640 同口径逐图预测 + 逐类匹配（用于 5.1 的基线错例表）
.\.venv\Scripts\python.exe final_digit_yolo\scripts\predict_dataset.py --weights final_digit_yolo\runs\baseline_n_640_e40\weights\best.pt --split val --imgsz 640 --conf 0.25 --iou 0.7 --out final_digit_yolo\reports\preds_baseline_val_i640.json
.\.venv\Scripts\python.exe final_digit_yolo\scripts\analyze_predictions.py --preds final_digit_yolo\reports\preds_baseline_val_i640.json --labels final_digit_yolo\data\final_digit\labels\val --images final_digit_yolo\data\final_digit\images\val --conf 0.25 --iou 0.5 --outdir final_digit_yolo\reports\errors_baseline_val_i640 --tag baseline_val_i640
# 视频推理完成后做统计
.\.venv\Scripts\python.exe final_digit_yolo\scripts\analyze_video.py
```

`infer_video.py` 默认从项目内 `videos/gt/` 读投影真值、从 `videos/raw/` 读原始视频，不依赖 `_work`；重新推理会在仓库根 `_work/video_infer/` 重建逐段 `preds.json`，再跑 `analyze_video.py` 生成 `reports/video_infer/`。`_work` 位于仓库根，和 `final_digit_yolo/` 同级，临时文件、内部审阅目录不纳入提交。

### 9.3 环境安装

本机已经建好 `.venv`，要重建时：

```powershell
cd C:\Users\fgz\Desktop\rbwokd   # 换机器时改成自己的仓库根目录
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe torch==2.9.1+cu128 torchvision==0.24.1+cu128 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe -r final_digit_yolo\requirements.txt
```

PyTorch 要用 cu128 轮子；如果误装成其他 CUDA 版本，`torch.cuda.is_available()` 会变成 False，`torch.__version__` 也会变。本机曾无意升级到 cu130 导致 GPU 不可用，按上面的版本重装后恢复。没有 GPU 时可把 `train_yolo.py`、`eval_yolo.py`、`infer_video.py` 里的 `device=0` 改为 `cpu`，训练时间会明显变长，指标也可能因确定性、数值细节略有出入。

### 9.4 数据与视频的放置

- 仓库内保留全部复现所需文件：图片（230 MB）、原始视频（92 MB）、标签、`data.yaml`、划分清单、全部脚本、`runs`（含 `best.pt`、曲线、混淆矩阵、验证图）、`reports`、`videos/gt` 与 5 个完整推理分段视频。`all_five_full.mp4`（105 MB）是 5 个分段的合并便利版，超过 GitHub 单文件 100 MB 限制，被 `.gitignore` 排除，只在本地保留；用 8.1 的 ffmpeg 命令可从 5 个分段无损合并。虚拟环境、缓存、`_work` 和第三次任务的原始待采目录不入库。
- 另外还做了可选的 `optional_gate/` 门框识别。v5 用新采的近距离触边门和 overcast 墙面负样本重训，旧 test 的 mAP50-95 为 0.9666；新录 72 s 全片按可见门框口径统计，P 0.9978 / R 0.9894 / F1 0.9936。数据、输入尺寸对比、误报和没有解决的问题见 `optional_gate/README.md`。它同样只覆盖课程站点的渲染场景，没有真实水下实拍。

## 10. 已知局限与后续改进

全部画面来自同一个 AquaVision 仿真池，水况、光照由站点参数控制；真实水下图像的信噪比、颜色衰减、浊度和数字牌材质都不同，本模型没有在真实数据上验证过。视频 GT 是站点投影真值，适合逐帧统计，但边缘截断目标的目标框是裁剪后的，和完整目标的可检测性不能直接比。视频统计只代表这一个仿真场景。粗筛审计中 dHash 跨集合仍有 17 对同水况、视觉背景相近的远景；它们位姿差最小 0.757 m，不满足近重复阈值，没有删除或重新分组。它们不是相邻帧，但背景相似性对泛化估计的影响没有单独量化。重复框来自按类别 NMS；可以试类别无关 NMS，但本次没有在最终测试后改阈值、参数。

9 类在视频中的召回低于 6（0.936 对 0.979），test 集 9 的 AP50-95 也低于 6（0.888 对 0.947）；下划线特征在远小斜视下仍不稳定。除可重建的 `all_five_full.mp4` 外，仓库已包含全部数据、模型与推理分段。

## 11. Round 3：补齐 7/9 难例（最终模型）

Round 2 的主要短板是 7 和 9：旧 test 上 7 的召回只有 0.890、AP50-95 0.838；9 的 AP50-95 0.888，斜视、远小时会错成 8 或 3。Round 3 只针对这个问题补新数据，不动旧 test 和 val，也不从旧 test 的错例里挑图训练。

### 11.1 补采与划分

`scripts/capture_hard_round3.js` 控制同一站点新摆了 6 个 train 会话（`htr_a`–`htr_f`）和 4 个 heldout 会话（`hld_a`–`hld_d`），覆盖小目标、斜视、倾斜大牌、细下划线、牌面互叠等镜头；采集时按页面渲染掩膜取可见数字框（`MIN_W=10`、`MIN_H=15`、`EDGE_MARGIN=2`），同一帧里其他数字也一并写入标签。采集清单在 `_work/improve/hard_round3_{train,heldout}.json`。train 候选 276 帧（目标 7 有 70 帧、9 有 58 帧），按“同水况且位姿差 <0.25 m、角度差 <0.13 rad、灰度 MAE <12”剔除 12 帧；heldout 候选 188 帧，同规则剔除 40 帧，剩 148 帧。heldout 的 4 个会话只出现在新 heldout 集合，不参与训练或选阈值。旧 `data/final_digit/images/test` 未改，仍是 Round 2 的独立 test。

`scripts/build_round3_dataset.py` 在 Round 2 数据上只追加新 train：`data/final_digit_v3` 的 train 为 802 图 / 1125 框（538→802 图、741→1125 框），其中补采 264 图 / 384 框；val 保持 190 图 / 267 框，heldout 148 图 / 205 框。train 标签里 7 有 141 个、9 有 128 个；heldout 最终标签里 7 有 36 个、9 有 31 个（剔除前的候选框是 48 / 47）。跨集合近邻审计记录在 `reports/round3/round3_similarity_audit.json`：dHash≤10 的候选 4236 对、严格位姿规则可疑 0 对、低 MAE 候选 26 对；站点背景相似，不能把这些候选都当作同图，但这也是本轮隔离的残余局限。

### 11.2 训练与输入尺寸控制变量

仍用 YOLO11n 官方权重，沿用 Round 2 的 640 训练配方，只换数据：`epochs 40`、`imgsz 640`、`batch 16`、`workers 4`、`seed 0`、`patience 25`、mosaic 1.0、scale 0.5、不翻转不擦除。实际训练 396.9 s，best epoch 38；权重与曲线在 `runs/round3_hard_n_640_e40/`（`weights/best.pt`、`results.csv/png`、混淆矩阵、验证 batch 图）。没有盲加 epochs 或换大模型：先看补数据能不能解决 7/9，再决定要不要扩大模型。

固定该 `best.pt`、val 190 图 / 267 框、conf=0.001、NMS IoU=0.7、匹配 IoU 50:95，只改推理 `imgsz`：

| imgsz | Precision | Recall | mAP50 | mAP50-95 | 评测耗时 |
|---:|---:|---:|---:|---:|---:|
| 800 | 0.99217 | 0.98251 | 0.99086 | 0.92600 | 9.06 s |
| 960 | 0.98724 | 0.98911 | 0.99469 | 0.92768 | 8.68 s |
| 1024 | 0.99492 | 0.98674 | 0.99500 | 0.92708 | 8.58 s |

960 的 mAP50-95 最高，且与 Round 2 的最终输入一致，所以冻结为 960。耗时含模型加载与绘图，单帧推理约 3 ms，三者差距很小；三组均用 `--plots` 在 v3 val 上重跑，标准指标与此前一致，960 单次无绘图重跑为 7.20 s，首轮误用旧 val 配置的耗时为 9.07 s。对应结果在 `runs/eval/round3_i{800,960,1024}_val/`。阈值只在 val 上选：`sweep_conf.py --anchor 0.25`（F1 与最高值差 ≤0.002 时取最接近 0.25 者）在 0.20 和 0.25 的 F1 同为 0.9906 时选了 conf=0.25；0.15 的 F1 为 0.9888。完整扫描在 `reports/conf_sweep_round3_val.csv`。

### 11.3 最终评估：旧 test 与未参与训练的新 heldout

模型和 conf 都由 val 冻结后才评估 test、heldout。标准指标用 Ultralytics `model.val`（conf=0.001、NMS IoU=0.7）；操作点统计用 conf 0.25、NMS IoU 0.7、匹配 IoU 0.5 的贪心一对一匹配。

| 集合 | GT/框 | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| 旧 test，Round 2 基线 | 249 | 0.99275 | 0.98384 | 0.99500 | 0.91372 |
| 旧 test，Round 3 | 249 | 0.98834 | 0.99678 | 0.99500 | 0.93278 |
| 新 heldout，Round 3 | 205 | 0.98373 | 0.98288 | 0.98816 | 0.90864 |

旧 test 上 7 的召回 0.890→0.986、AP50-95 0.838→0.873；9 的 AP50-95 0.888→0.909。10 类标准指标（P / R / AP50-95）如下，完整表在 `runs/eval/final_test_round3_i960/metrics.json`：

| 类别 | Round 2 P / R / AP | Round 3 P / R / AP |
|---:|---|---|
| 0 | 0.994 / 1.000 / 0.915 | 0.993 / 1.000 / 0.947 |
| 1 | 0.981 / 1.000 / 0.893 | 0.996 / 1.000 / 0.888 |
| 2 | 0.986 / 1.000 / 0.925 | 0.982 / 1.000 / 0.951 |
| 3 | 1.000 / 0.949 / 0.949 | 1.000 / 0.982 / 0.965 |
| 4 | 0.991 / 1.000 / 0.912 | 0.991 / 1.000 / 0.932 |
| 5 | 0.991 / 1.000 / 0.944 | 0.986 / 1.000 / 0.959 |
| 6 | 0.994 / 1.000 / 0.947 | 0.957 / 1.000 / 0.948 |
| 7 | 1.000 / 0.890 / 0.838 | 1.000 / 0.986 / 0.873 |
| 8 | 0.992 / 1.000 / 0.927 | 0.989 / 1.000 / 0.956 |
| 9 | 0.998 / 1.000 / 0.888 | 0.989 / 1.000 / 0.909 |

操作点（conf 0.25、匹配 IoU 0.5，全部数字类别）。旧 test：TP 249、FP 4、FN 0，P 0.98419 / R 1.00000 / F1 0.99203；4 个 FP 全是同一目标的第二个框（1 类 2 个、2 类 1 个、6 类 1 个），0 个错分。heldout：TP 202、FP 5、FN 3，P 0.97585 / R 0.98537 / F1 0.98058；6→6 8、6→9 1、9→9 31，7 全部识别正确。heldout 标准指标里 7 为 P 0.968 / R 1.000 / AP 0.852，9 为 P 0.953 / R 1.000 / AP 0.879，6 为 P 1.000 / R 0.959 / AP 0.922。逐框记录在 `reports/round3/errors_test/`、`errors_heldout/`（`summary.json`、`per_class.csv`、`confusion_matrix_matching.png`、`errors.json`、裁剪图与拼图），可以直接从 `runs/eval/*/metrics.json` 和这些文件复算。

### 11.4 错例与原因

heldout 的 5 个错误事件集中在 4 帧（`errors_heldout/error_sheet_1.jpg`）：1→7（`hld_b_0005`，conf 0.97）：顶边 19×16 px 的小牌，斜视且下划线只剩极细一笔，外观与 7 接近；属于小目标加细下划线丢失。6→9（`hld_c_0014`，conf 0.976；同帧还多一个 conf 0.259 的重复 6 框）：大牌倾斜约 20°，下划线在图上仍清楚可见，没被裁掉或遮住，但 6 的环在旋转后与 9 的轮廓相近。这个案例不能归因于缺少下划线，是大角度外观混淆；同时模型对同一目标给出了 6/9 两个框，NMS 没有压掉。2→9（`hld_d_0039`，conf 0.276）：斜视，绳索压住牌边，2 的斜笔和 9 的单环接近，属于低对比、斜视下的外形混淆。

0→6（`hld_a_0005` 的 FP，conf 0.402）：小数字 0 在复合画面里被错判成 6；同时该图的 GT 7 正常检出。旧 test 的 4 个 FP 全是重复框，没有类别混淆；Round 2 的 7/9 错例（7↔1、9→8/3）在旧 test 上已被补采消除，但新 heldout 的 6→9 说明只补 7/9 小目标还不够，下划线在倾斜构图中会被轮廓几何压过。视频里则暴露出新的弱类 8（见 11.5）。试过的改进和效果：补难例（+264 train 图 / +384 框）使旧 test 的 AP50-95 从 0.9137 到 0.9328、7 的召回从 0.890 到 0.986、9 的 AP 从 0.888 到 0.909；但 heldout 总体 0.9086 仍低于旧 test 的 0.9328，说明新增的难构图更难，模型没有全学会。4 帧 heldout 错例中，1→7 与 2→9 主要是小目标、斜视下细下划线弱，6→9 是大角度轮廓混淆，0→6 是小 0 被误判；补小目标并没有解决大角度和遮挡问题。没有尝试更大模型或跨帧跟踪：视频里 8 又成为新的弱类（见 11.5），下一步应优先补倾斜、遮挡的 8 与贴边小目标，再考虑时域跟踪去重，而不是继续盲加 7/9 样本或直接换更大模型；本轮保留所有错例，没有用 heldout 调参。

### 11.5 新录完整推理视频

用 `record_round3_videos.js` 在冻结后新录了 4 段完全未见过的连续镜头，顺序与 Round 2 不同，也换了数字序列：clear `7391508624`、green `3860942751`、overcast `1947063825`、training `5082691473`。每段 837 帧、27.9 s、1280×720@30fps，共 3348 帧 / 111.6 s；每段多数字同框帧数分别为 355、314、353、315。原始视频在 `videos/round3_new/raw/`，逐帧 GT 在 `videos/round3_new/gt/`（每段一个目录，含 `meta.json` 与 `frames.json`），逐帧预测缓存在 `videos/round3_new/inferred_preds/`。

推理命令（`--raw-dir`、`--gt-names` 是本轮给 `infer_video.py` 新增的可选参数，旧默认行为不变）：

```powershell
.\.venv\Scripts\python.exe final_digit_yolo\scripts\infer_video.py --weights final_digit_yolo\runs\round3_hard_n_640_e40\weights\best.pt --imgsz 960 --conf 0.25 --iou 0.7 --gt-names vid_r3_01,vid_r3_02,vid_r3_03,vid_r3_04 --frames-dir final_digit_yolo\videos\round3_new\gt --raw-dir final_digit_yolo\videos\round3_new\raw --out-dir final_digit_yolo\videos\round3_new\inferred --work-dir final_digit_yolo\videos\round3_new\inferred_preds
.\.venv\Scripts\python.exe final_digit_yolo\scripts\analyze_round3_video.py
```

输出 4 个完整分段 `videos/round3_new/inferred/vid_r3_0{1..4}_*.mp4`，并用 `-c copy` 无损拼成 `videos/round3_new/round3_all_inference_30fps.mp4`（82.3 MB，H.264/yuv420p/1280×720/30fps/3348 帧/111.6 s；逐帧解码无报错，没有剪掉失败帧）。框上方写类别和置信度，标签在框外上方，数字的下划线保留在画面和框内。抽帧总览在 `reports/round3/round3_video_overview.jpg`，逐帧统计在 `reports/round3/round3_video_summary.json`，223 条错误在 `round3_video_errors.json`，错误拼图在 `round3_video_errors_sheet.jpg`。

| 视频 | 场景 | GT | TP | FP | FN | P | R | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| vid_r3_01 | clear | 1310 | 1280 | 19 | 30 | 0.98537 | 0.97710 | 0.98122 |
| vid_r3_02 | green | 1275 | 1208 | 20 | 67 | 0.98371 | 0.94745 | 0.96524 |
| vid_r3_03 | overcast | 1312 | 1273 | 12 | 39 | 0.99066 | 0.97027 | 0.98036 |
| vid_r3_04 | training | 1273 | 1248 | 11 | 25 | 0.99126 | 0.98036 | 0.98578 |
| 合计 | — | 5170 | 5009 | 62 | 161 | 0.98777 | 0.96886 | 0.97822 |

GT 含所有采集框（可见比例≥0.2、裁剪后宽高≥6 px）。223 个事件 = 漏检 110、错分 51、重复框 52（与已有 GT 框 IoU≥0.3）、背景误检 10。漏检里 72 个可见比例 <0.5、64 个宽或高 <20 px（中位 17.8×25.8 px），只有 4 个是完整目标：主要仍是门框、绳索遮挡与进出画面时的细小残片。FP 中 52 个是与真框重叠的重复框、10 个是背景；高置信重复框多来自数字牌、绳索边缘被拆成第二个目标。6/9 的情况：6→6 486、9→9 519；6→9 只有 1 次、9→5 1 次，另有 6→8 1 次、9→8 1 次；6 漏 9、9 漏 8。8 是新的最主要问题：544 个 8 里有 34 个被错分成 3（15 个）、9（14 个）、5（4 个）、6（1 个），召回 0.914；0 的召回 0.961 也偏低（漏 19、错 2）。7/9 的补采有效，但它们不是全部，下一步优先补倾斜、遮挡的 8 与贴边小目标，再考虑时域跟踪去重；本轮没有用跟踪，也没有删去出错片段。

### 11.6 Round 3 复现命令与文件

```powershell
# 重采/重录前装 Node 依赖：cd final_digit_yolo\optional_gate; npm install; cd ..\..；再把 NODE_PATH 指到它的 node_modules
$env:NODE_PATH = "C:\Users\fgz\Desktop\rbwokd\final_digit_yolo\optional_gate\node_modules"
# 先在 downloads\aquavision_site 起静态服务（8765 端口），再采 train 与 heldout 两批；清单由脚本写入 _work\improve
node final_digit_yolo\scripts\capture_hard_round3.js
node final_digit_yolo\scripts\capture_hard_round3.js --heldout
.\.venv\Scripts\python.exe final_digit_yolo\scripts\build_round3_dataset.py   # 目标目录已存在时会主动退出
.\.venv\Scripts\python.exe final_digit_yolo\scripts\train_yolo.py --name round3_hard_n_640_e40 --data final_digit_yolo\data\final_digit_v3\data.yaml --epochs 40 --imgsz 640 --batch 16 --workers 4 --seed 0 --patience 25
# 标准 mAP（旧 test / 新 heldout）与 val 输入尺寸对比；heldout 在 data_heldout.yaml 里映射到 test 字段
.\.venv\Scripts\python.exe final_digit_yolo\scripts\eval_yolo.py --weights final_digit_yolo\runs\round3_hard_n_640_e40\weights\best.pt --data final_digit_yolo\data\final_digit\data.yaml --split test --imgsz 960 --name final_test_round3_i960
.\.venv\Scripts\python.exe final_digit_yolo\scripts\eval_yolo.py --weights final_digit_yolo\runs\round3_hard_n_640_e40\weights\best.pt --data final_digit_yolo\data\final_digit_v3\data_heldout.yaml --split test --imgsz 960 --name round3_heldout_i960
.\.venv\Scripts\python.exe final_digit_yolo\scripts\eval_yolo.py --weights final_digit_yolo\runs\round3_hard_n_640_e40\weights\best.pt --data final_digit_yolo\data\final_digit_v3\data.yaml --split val --imgsz 800 --name round3_i800_val --plots
.\.venv\Scripts\python.exe final_digit_yolo\scripts\eval_yolo.py --weights final_digit_yolo\runs\round3_hard_n_640_e40\weights\best.pt --data final_digit_yolo\data\final_digit_v3\data.yaml --split val --imgsz 960 --name round3_i960_val --plots
.\.venv\Scripts\python.exe final_digit_yolo\scripts\eval_yolo.py --weights final_digit_yolo\runs\round3_hard_n_640_e40\weights\best.pt --data final_digit_yolo\data\final_digit_v3\data.yaml --split val --imgsz 1024 --name round3_i1024_val --plots
# 逐框预测：test 用默认图片目录；heldout 的 --split 是 heldout 并显式给图片目录；val 用于阈值扫描
.\.venv\Scripts\python.exe final_digit_yolo\scripts\predict_dataset.py --weights final_digit_yolo\runs\round3_hard_n_640_e40\weights\best.pt --split test --imgsz 960 --conf 0.001 --iou 0.7 --out _work\improve\round3_test_preds_c001.json
.\.venv\Scripts\python.exe final_digit_yolo\scripts\predict_dataset.py --weights final_digit_yolo\runs\round3_hard_n_640_e40\weights\best.pt --split heldout --images-dir final_digit_yolo\data\final_digit_v3\images\heldout --imgsz 960 --conf 0.001 --iou 0.7 --out _work\improve\round3_heldout_preds_c001.json
.\.venv\Scripts\python.exe final_digit_yolo\scripts\predict_dataset.py --weights final_digit_yolo\runs\round3_hard_n_640_e40\weights\best.pt --split val --imgsz 960 --conf 0.001 --iou 0.7 --out _work\improve\round3_val_preds_c001.json
# 阈值扫描（只用 val），再用 conf 0.25 / 匹配 IoU 0.5 统计 test 与 heldout 的逐框结果并画错例
.\.venv\Scripts\python.exe final_digit_yolo\scripts\sweep_conf.py --preds _work\improve\round3_val_preds_c001.json --labels final_digit_yolo\data\final_digit_v3\labels\val --out final_digit_yolo\reports\conf_sweep_round3_val.csv --anchor 0.25
.\.venv\Scripts\python.exe final_digit_yolo\scripts\analyze_predictions.py --preds _work\improve\round3_test_preds_c001.json --labels final_digit_yolo\data\final_digit\labels\test --images final_digit_yolo\data\final_digit\images\test --conf 0.25 --iou 0.5 --outdir final_digit_yolo\reports\round3\errors_test
.\.venv\Scripts\python.exe final_digit_yolo\scripts\analyze_predictions.py --preds _work\improve\round3_heldout_preds_c001.json --labels final_digit_yolo\data\final_digit_v3\labels\heldout --images final_digit_yolo\data\final_digit_v3\images\heldout --conf 0.25 --iou 0.5 --outdir final_digit_yolo\reports\round3\errors_heldout
```

主要产物：`runs/round3_hard_n_640_e40/weights/best.pt`、`runs/eval/final_test_round3_i960/`、`runs/eval/round3_heldout_i960/`、`runs/eval/round3_i{800,960,1024}_val/`、`reports/round3/`、`videos/round3_new/`、`data/final_digit_v3/`。完整数据集、主训练曲线、三组 val 与两张最终评估的曲线、混淆矩阵，以及新视频的原始视频、GT（`gt/`）和逐帧预测缓存（`inferred_preds/`）都放在仓库里。合并视频 82.3 MB，没有超过 GitHub 单文件 100 MB 的限制。

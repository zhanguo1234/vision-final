# 选做：门框识别

这部分位于仓库的 `final_digit_yolo/optional_gate/`，是在综合任务必做内容完成之后加的。下文命令沿用原工作目录的写法：从 `final_digit_yolo\optional_gate` 运行，解释器写 `..\..\.venv`，临时文件写 `..\..\_work`，在本仓库里这两处正好指向仓库根目录的 `.venv` 和 `_work`，不用改。如果只把 `optional_gate` 单独拿出来提交，再把这两处换成 `..\.venv` 和 `..\_work`。`.venv` 与 `_work` 都不随仓库提交，只有重采、重录或重训时才需要重建。门框是素材网站 gates 场景里立着的三套框状目标，每套由两根立柱和上下横梁组成，可以绕竖轴转动，有远有近，有时只露出一部分。网站上没有给门框标类别或位置，所以我把它做成单类检测：类别 0 为 `gate`，框尽量贴住可见门框外缘。除了检测框，推理视频里还显示了按框宽估算的距离 Z 和按水平位置估算的方位角 theta，两者都是近似值。

下面第 1–6 节是 v4 基线的数据、训练、测试和误差分析，第 7 节是 v5 的新增数据、训练、输入尺寸对比、测试与新一轮视频结果。看最终指标以第 7 节为准。

v5 最终结果：验证集 mAP50-95 0.9708（v4 0.9611）；独立测试集 mAP50-95 0.9666、Recall 0.9435（v4 0.9692、0.9572）。在验证集选出的 conf=0.35 下，新一轮 72 秒视频按“可见门框”口径统计为 P 0.9978、R 0.9894、F1 0.9936（GT 4155，TP 4111，FP 9，FN 44）；v4 在上一轮视频上为 P 0.9955、R 0.9829、F1 0.9892（GT 4095，TP 4025，FP 18，FN 70）。两轮视频是不同时间录制的，不能当作同一测试集逐帧比较。这个口径把只露出一条边的门也算作目标，FP 和漏检都原样保留在错误清单和错误拼图里。脚本把 v5 的 9 个 FP 都记为 `fp_background`，但逐框复核发现 9/9 与真门 GT 有重叠，其中 5 个与门边重叠 32.8%–42.6%，详见 7.4。

## 1. 数据获取和标注

素材用本地镜像的 `downloads/aquavision_site`，在项目根目录起静态服务后用 Edge 打开：

```powershell
.\.venv\Scripts\python.exe -m http.server 8765 --bind 127.0.0.1 --directory downloads\aquavision_site
```

采集脚本在 `scripts/`。`capture_gate_v2.js` 用 Playwright 控制无头 Edge，在 gates 场景里调用页面自身的 `setPose` 逐帧摆位并截取 1280×720 画面；`record_gate_video.js` 用同一场景连续走三段镜头，录下最终视频，不参与训练或测试。采样的位姿、视角、距离都记录在每段的 `captures/*.json` 里，所以后面可以重新算出框和可见比例。只有重采/重录需要 Node.js 和 `playwright-core`（`package.json` 已列版本，进目录执行一次 `npm install`），训练、评估和已有视频的推理不需要。

采集分六次独立会话，共尝试 1143 次，接收 1090 张：

| 会话 | 用途 | 接收图片 | 画面内容 |
|---|---|---:|---|
| train_aimed_a | train | 260 | clear、training、overcast 三种水况，正对或斜对门框，近中远都有 |
| train_aimed_b | train | 240 | 同上，换一组位姿和角度，三门同框较多 |
| train_roam | train | 180 | 连续移动视角，163 张有门，17 张纯背景 |
| train_hard_bg | train | 150 | 全是硬背景空图（球框边缘、墙面等）；尝试 193 次，其中 43 次画面里仍有门（has_gate），没有接收 |
| val_mix | val | 130 | 107 张有门，23 张纯背景，三种水况都有 |
| test_mix | test | 130 | 103 张有门，27 张纯背景，三种水况都有 |

前三个训练会话都有门，其中 roam 顺带留下了 17 张没门的画面；第四个 hard_bg 专门补 150 张容易误报的硬背景。纯背景图保留空标签，让模型知道没有门时不要输出框。六次会话合计 1143 次尝试、接收 1090 张，其中 873 张有门、217 张空标签。

划分。 按采集会话整组划分，同一段采集的全部帧只进一个集合，不按相邻帧拆。train 只来自上面四个 train 会话，val 只来自 val_mix，test 只来自 test_mix；三组水况在 val 和 test 中都有。最后录的 72 秒视频是另一个时间点单独录的，没有进任何集合。

清洗。 先按会话隔离，再对同一集合内部做近重复/近似视角去重。规则不只看哈希：比较同一水况下的摆位距离、视角夹角和灰度图的平均绝对差，阈值在 `audit_gate_neighbors.py` 里。满足任一条件就排除：摆位/视角很近（`dist<0.60 m` 且 `angle<0.25 rad`，或 `dist<0.70 m` 且 `angle<0.15 rad`，或 `dist<1.00 m` 且 `angle<0.06 rad`），或 `dist<0.80 m` 且 `angle<0.30 rad` 且灰度 MAE≤6。1090 张里有 264 张被排除（train 251、val 12、test 1），其中近位姿 225、近视角 94、图像近重复 33（原因可重叠）。排除清单在 `splits/exclusions.json`；被排除的 264 张原图和标签不在 dataset 里，1090 张的完整原始备份在 `_work/optional_gate/v2_capture_raw/` 备查。清洗后保留 826 张（624 张有门、202 张空标签）。

补充负样本。 另外用 `capture_gate_negatives.js` 单独采了 72 张完全看不到门框的画面（每水况 24 张：球门框边缘、墙面各 12 张），只加进 train，val/test 不加。记录里 `max_gate_visible_px=0`，统计在 `reports/dataset_neg_stats.json`。

最终 `dataset_v4` 是 898 张图、898 个同名标签、1400 个框，其中 274 张空标签、488 张多门、288 张三门同框：

| split | 图片 | 框 | 空标签 | 多门图 | 三门图 | 贴边门框 |
|---|---:|---:|---:|---:|---:|---:|
| train | 651 | 955 | 224 | 329 | 199 | 174 |
| val | 118 | 209 | 23 | 79 | 35 | 42 |
| test | 129 | 236 | 27 | 80 | 54 | 21 |
| 合计 | 898 | 1400 | 274 | 488 | 288 | 237 |

train 的 651 张 = 427 张有门图 + 152 张采集时本来就没有门的背景 + 72 张补充负样本。val 的 118 张 = 95 有门 + 23 背景，test 的 129 张 = 102 有门 + 27 背景。各类深度分箱、视角分箱、每根门框的框数在各 split 的统计都在 `reports/dataset_v4_stats.json`。test 的 129 张全部来自 test_mix 会话，没有一张进过训练或验证。

框是怎么得到的。 门框本身没有人工标注重担：页面里的门是两根立柱加顶/底横梁，`capture_gate_v2.js` 读三维几何和相机参数，把门框外轮廓投影到画面，取外接矩形；同时用页面渲染的可见掩膜算每个门真正露出的部分。门框完整时两者一致；贴边时投影矩形会伸出画面，v4 全部改用“可见掩膜的紧外接框”，保证框落在可见门框上。对于三个门完整可见但投影仍异常的个例（v4 查出 3 个），也用掩膜框覆盖。

一次返工。 先按投影框训练的 v3 在视频里有大门漏检，同时我按 `vis_ratio` 看标框时发现侧视很斜的门，投影外接框会异常拉高甚至触到画面上下边，框里一大半是柱子以外的背景。根因不是模型认不出，而是训练框本身偏了。于是对全部 1090 张的 1966 个原始框重算：310 个贴边框改用可见掩膜外接框，3 个完整可见但有投影异常的框同样修正；`reports/label_corrections_v4.json` 逐条保存旧框、新框、与掩膜框的 IoU 和原因。这 313 条修正覆盖全部采集（其中一些图后来在去重时被排除）；最终 dataset_v4 保留的 1400 个框里有 237 个贴边框。重建脚本是 `audit_capture_boxes.js` + `rebuild_capture_labels.js`，前者还检查了框是否超出画面、面积是否过小。

跨集合近邻审计。 `scripts/audit_split_similarity.py` 对最终 898 张做精确 md5 和跨 split 的 64 位 dHash：没有精确重复；176019 个跨集合图对中 hamming≤8 有 692 对（0.39%），其中灰度 MAE≤6 有 376 对，最低 hamming=3 是 `train_roam_00041`–`test_mix_00105`（MAE 9.04）。我看了 hamming 最小的三对：前两对两边都各有 2–3 个门，但位置不同（`train_aimed_b_00073` 的门 x≈0–236/261–548/584–757，`test_mix_00063` 在 x≈495–823/737–917/915–1083；`train_aimed_b_00193` 的门在 x≈278–483/472–604/641–750，`test_mix_00125` 在 x≈0–299/652–980）；第三对 `train_roam_00041` 右上有一扇门，`test_mix_00105` 是空背景。它们不是同一帧或同视角近邻，属于固定泳池背景下 dHash 的相近碰撞。审计结果在 `reports/split_similarity_audit.json`；这些低哈希对没有逐对删除，指标只代表课程站点这 6 次采集的分布。

复核。 `review_gate_annotations.py` 每个 split 挑 9 张图（三门、双门、贴边、近中远等）画成带框总览和原图：`reports/annotation_review/{train,val,test}_sheet.jpg` 与 `*_fullres.jpg`，选中清单与说明在 `annotation_review.json`；另外直接抽查了原始图里的负样本标签为空。我看过三张原尺寸拼图，确认框贴门框外缘，贴边框没有伸到画面外。标注不是第三方工具点的，而是“页面几何投影 + 可见掩膜 + 人工抽查”的流程；每张的框和可见比例都可由 `data_v2/captures` 重算。

## 2. 训练和迭代

环境：Windows 11，Python 3.12.13，PyTorch 2.9.1+cu128，Ultralytics 8.3.253，RTX 5060 Laptop GPU 8GB。预训练权重是官方的 `yolo11n.pt`，从综合任务已下载的权重复制到 `cache/weights/`。门框只有一类，训练数据最多 651 张，图里目标宽度从几十到上千像素不等。先用最小模型 YOLO11n 跑基线，没有换大模型：主要瓶颈在标注框和贴边难例，不在模型容量。

v4 的参数（`train_gate.py` 默认值，也保存到 `runs/gate_yolo11n_v4_clean/args.yaml` 与 `train_args_cli.json`）：

- epochs 40，patience 15，imgsz 800，batch 8，workers 2，seed 0，AMP，cache=False，device 0
- optimizer auto（lr0 0.001），mosaic 1.0，fliplr 0.5，flipud 0（上下翻转会把门框倒过来，实际场景没有），scale 0.5，hsv_h 0.015 / sat 0.7 / val 0.4，erasing 0，mixup 0，close_mosaic 10，degrees 0
- 输入不做裁掉顶部或底部的预处理，整幅 1280×720 直接缩放到 800 训练/推理；贴边的门靠负样本、贴边框和 fliplr 学

四轮用的都是同一份 val 和 test（v1 的旧划分不同，下面只把 v1 当起点看，不与后三行横比 test）：

| 轮次 | 改了什么 | epochs | val P | val R | val mAP50 | val mAP50-95 |
|---|---|---:|---:|---:|---:|---:|
| v1 | 只收完整门框的 625 张，基线 | 50 | 1.0000 | 0.9997 | 0.9950 | 0.9942 |
| v2 | 按新会话重采；加入贴边/部分遮挡的门框、硬背景，划分改为 train 579 / val 118 / test 129 图（框 955/209/236） | 40 | 0.9800 | 0.9474 | 0.9892 | 0.9586 |
| v3 | 针对 overcast 里把右墙/球框误认成门的问题，新增 72 张无门负样本，只进 train；train 从 579 图变 651 图 | 40 | 0.9798 | 0.9304 | 0.9846 | 0.9597 |
| v4 | 修 313 个贴边/异常框（见上节），用修正后的 dataset_v4 重训 | 40 | 0.9686 | 0.9522 | 0.9800 | 0.9611 |

v2、v3、v4 训练耗时分别约 510 s、551 s、434 s，best epoch 为 39、39、40。训练脚本：

```powershell
cd final_digit_yolo\optional_gate
..\..\.venv\Scripts\python.exe scripts\train_gate.py
```

v4 的曲线、混淆矩阵、验证 batch 预测图在 `runs/gate_yolo11n_v4_clean/`，`results.csv` 是逐 epoch 原始数。v1 的旧权重、曲线和旧划分在 `_work/optional_gate/v1_repo/` 留档；v2、v3 的中间权重和训练曲线在整理时没有保留，但它们的训练/评估原始日志已复制到 `reports/legacy_runs/`（`train_v2.log`、`train_v3.log`、`eval_v2.log`、`eval_v3.log`），v2 的视频和汇总评估在 `_work/optional_gate/v2_reports/`，v3 在视频上以 conf=0.70 跑出的 1728 帧结果在 `_work/optional_gate/v3_infer_out/`。v3 的 test 四位指标来自 `eval_v3.log` 的 `test val` 行（mAP50-95=0.96556）；v2 的测试 mAP50-95 是 0.96561，四舍五入后 v2/v3 都是 0.9656，表里 v3 的 0.9656 指 v3 日志，不是拿 v2 的数替代。v4 可用 `dataset_v4` 重新训练复现；第 1–6 节是 v4 基线，最终交付模型是第 7 节的 v5。

v2 的 val 指标比 v1 低，并不表示训练变差：v1 只有完整门框，v2 的 val 里包含了大量贴边、小目标和空图，评价对象更难。v3 加负样本后 val R 从 0.9474 降到 0.9304、mAP50-95 从 0.9586 升到 0.9597，P/R 的取舍更偏保守，说明“墙面误报”和“漏掉边缘门”是一对拉扯，单靠加负样本没有全解决。v4 修框后 val R 从 0.9304 回到 0.9522、mAP50-95 从 0.9597 升到 0.9611；val P 从 0.9798 降到 0.9686、mAP50 从 0.9846 降到 0.9800，是用一点精度换贴边门的召回。斜视门的框不再被投影拉得虚高。

## 3. 验证集选阈值、测试集评估

阈值只在 val 上选。 test 和最终视频都不参与阈值扫描。v4 在 val（118 图 209 框）上扫 conf，iou=0.5，match IoU=0.5：

| conf | TP | FP | FN | P | R | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 204 | 24 | 5 | 0.8947 | 0.9761 | 0.9336 |
| 0.20 | 202 | 17 | 7 | 0.9224 | 0.9665 | 0.9439 |
| 0.30 | 201 | 15 | 8 | 0.9306 | 0.9617 | 0.9459 |
| 0.35 | 201 | 13 | 8 | 0.9393 | 0.9617 | 0.9504 |
| 0.40 | 199 | 12 | 10 | 0.9431 | 0.9522 | 0.9476 |
| 0.55 | 195 | 8 | 14 | 0.9606 | 0.9330 | 0.9466 |
| 0.70 | 193 | 5 | 16 | 0.9747 | 0.9234 | 0.9484 |
| 0.75 | 193 | 4 | 16 | 0.9797 | 0.9234 | 0.9507 |
| 0.80 | 192 | 3 | 17 | 0.9846 | 0.9187 | 0.9505 |

完整 15 行在 `reports/metrics_summary.json` 的 `val_conf_sweep`。F1 最高是 0.75（0.9507），0.35 是 0.9504，只差 0.0003。`evaluate_gate.py` 的规则是：在 F1 与最高值相差不超过 0.001 的候选中取最接近 0.35 的阈值；命中的候选是 0.35、0.75、0.80，其中 0.35 的召回最高（0.9617 对 0.9234、0.9187），优先保住贴边门和远处小门的召回。选完后才在 test 上跑最终评估。这个选择在视频上的代价是低置信误报：0.35 下 18 个 FP，0.70 下 FP 只剩 1 个，但漏检从 70 增到 120（F1 0.9850）。这里没有回头用视频改阈值。

测试集标准指标。 用 `best.pt` 在独立 test（129 图、236 框）上调用 `model.val`，conf=0.001、NMS IoU=0.7、match IoU 0.50:0.95、imgsz=800、batch=8。这是 Ultralytics 的标准 mAP 口径，和下面的操作阈值统计不是同一组数：

| 指标 | 值 |
|---|---:|
| Precision | 0.9956 |
| Recall | 0.9572 |
| mAP50 | 0.9905 |
| mAP50-95 | 0.9692 |

`reports/legacy_runs/eval_v4_final/` 下有 v4 的 PR/F1 曲线、混淆矩阵及验证 batch 标签/预测对照图；v5 的对应文件在 `reports/eval/test_v5/`。注意 `test_predictions.csv` 和 `metrics_summary.json` 的 `test_at_chosen_conf` 是 conf=0.35、NMS IoU=0.5 下逐框匹配的结果，不是 mAP 的计算输入；这两个操作点统计以及上面的 val 扫描都用最终 `dataset_v4` 的框（`reports/labels_v4_by_name.json`），深度和角度仍从 `data_v2/captures` 的采集记录读取，`test_predictions.csv` 的 `gt_bbox`、`iou` 已按 v4 标签重算。移走旧 eval 目录是为了让 `reports/eval/test` 不再指向 v4；v5 复评写入新目录，原 v4 文件只在 `legacy_runs/eval_v4_final/`。

测试集在 conf=0.35、IoU=0.5 下的操作点： GT 236，TP 227，FP 5，FN 9，P 0.9784，R 0.9619，F1 0.9701。单类检测的“混淆矩阵”就是这张表：

| | 预测为 gate | 预测为背景 |
|---|---:|---:|
| GT 为 gate | TP 227 | FN 9 |
| GT 为背景 | FP 5 | 不计 TN |

按水况和门框位置拆开：

| 水况 | GT | TP | FP | FN | P | R |
|---|---:|---:|---:|---:|---:|---:|
| clear | 82 | 78 | 2 | 4 | 0.9750 | 0.9512 |
| training | 70 | 69 | 1 | 1 | 0.9857 | 0.9857 |
| overcast | 84 | 80 | 2 | 4 | 0.9756 | 0.9524 |
| 合计 | 236 | 227 | 5 | 9 | 0.9784 | 0.9619 |

| 门框 | GT | TP | FN |
|---|---:|---:|---:|
| gate_left | 71 | 67 | 4 |
| gate_center | 80 | 78 | 2 |
| gate_right | 85 | 82 | 3 |

5 个 FP 没有对应到真门，不能算到上表某一根门上。按 GT 深度看，9 个 FN 中 `<3m` 2、`3–4.5m` 2、`4.5–6m` 1、`6–8m` 0、`≥8m` 4；按相对方位角，`≤15°` 1、`15–30°` 2、`>30°` 6。也就是说，测试集漏检集中在斜视和较远的门，不是某一根固定位置的门。

距离和角度。 对匹配上的框，用框中心水平偏移算 `theta=atan((u-640)/fx)`，用框宽算 `Z=fx*1.556/w`（门框外宽 1.556 m，fx=762.722 px）。这只在近正对时近似成立：test 上 56 个近正对样本（相对方位角 ≤15°）的深度 MAE 0.294 m、中位误差 0.134 m；全部 227 个匹配框的深度 MAE 1.244 m、最大 19.37 m，斜视时框宽被压扁，公式会把距离估大。角度近正对 MAE 0.675°、全部 MAE 0.918°。这些量只是视频里的附加显示，不是本次检测指标的一部分，也没有专门训练距离回归。

相机参数来源和近似假设。 站点自己的 `downloads/aquavision_site/rov.js:54` 用 `fx=640/tan(40°)`，`world.js:6` 的透视相机也按同一个水平视场约 80° 构造；采集和推理沿用这个值，得到 `fx≈762.722 px`。按 1280×720、方形像素和主点在画面中心的针孔相机处理：`cx=640`、`cy=360`、`fy=fx`，渲染画面无镜头畸变；`theta` 和 `Z` 只用到水平方向的 `fx` 与 `u-640`，没有用框高，也没有建模相机俯仰或横滚。门框在 `world.js:93–117` 里两根立柱的轴线间距是 1.5 m（`u=±0.75`），检测框标到立柱、接头和底座的外沿，外沿宽按约 1.556 m 计，比题面的名义 1.5 m 大 3.7%；如果直接用 1.5 m 代入公式，估算的 Z 会同比小约 3.6%。推理时实际用到的 `fx`、外宽和公式记录在 `video/inference_meta.json`。

## 4. 完整推理视频

v4 的视频用 `runs/gate_yolo11n_v4_clean/weights/best.pt` 对一段新录的 72 秒连续镜头逐帧推理，没有剪掉任何帧：

```powershell
..\..\.venv\Scripts\python.exe scripts\infer_gate_video.py
```

- 原始录制：1280×720、24 fps、三段各 24 秒（576 帧），共 1728 帧。第 1 段 clear，第 2 段 training，第 3 段 overcast；每段都在三根门框之间移动视角，有宽画面三门全见、贴近左门、远离、遮挡和只剩一条边的阶段。录制摘要 `video/recording_summary.json`。
- 推理输出：`video/inference_records.jsonl` 是 1728 帧全部检测框（像素坐标、conf、估算 Z/theta）；`video/gate_full_inference_24fps.mp4` 是逐帧画框后的 H.264、yuv420p、1280×720、24 fps、1728 帧、72.0 s、CRF 20、faststart，46.97 MB，推理耗时约 52 s。编码命令在 `video/encode_command.txt`。`ffmpeg -v error -i ... -f null -` 全程解码无报错；我看了抽帧总览、各段抽帧和两轮错误拼图，完整视频本身也保留在仓库里。
- 画面上每帧左上角有 `v4 | conf 0.35 | iou 0.50 | imgsz 800` 的固定标记，左上第二行是门框计数和当前水况；每个框上方写 `gate 0.xx | Z=...m | theta=...deg | center=(u,v)`，文字底色压暗，不盖住门框本身。框的颜色按检测顺序区分，同一根门不保证跨帧同色。
- 没有做跟踪或跨帧平滑，因此偶尔会在同一真门旁边冒出重复/碎片框，这是后面误差分析的一部分。

抽帧总览 `reports/video_poster_sheet.jpg`（12 格：每种水况的宽画面、最近、最远、三门同框各一格，帧号见 `poster_frames.json`）可以直接看整体效果：

![最终推理抽帧总览](reports/video_poster_sheet.jpg)

视频统计口径。 旧的 `metrics_summary.json.video` 是按“完全可见、不贴边”的门算 recall，同时把所有贴边真门都算作 FP，既把正确检出的贴边门冤枉成误报，也没把只露一部分的门算进 GT，不能拿来说明最终效果。最终看 `metrics_summary.json.video_all_visible_gates`：GT 取每帧里在画面内至少露出 80 个像素、可见掩膜外接框裁到画面内后宽 ≥12、高 ≥20 的门；框用页面渲染的可见掩膜外接框（`rebuild_video_gt_all.js`），与检测框做 IoU≥0.5 的一对一贪心匹配（`greedy_match` 按 IoU 从高到低）。这样贴边的半扇门也算目标，GT 共 4095。这个口径是在 v3 暴露出投影框问题后按几何可见性定的，没有看预测来挑真门。

| 章节 | GT | TP | FP | FN | P | R |
|---|---:|---:|---:|---:|---:|---:|
| 01 clear | 1398 | 1383 | 0 | 15 | 1.0000 | 0.9893 |
| 02 training | 1346 | 1323 | 0 | 23 | 1.0000 | 0.9829 |
| 03 overcast | 1351 | 1319 | 18 | 32 | 0.9865 | 0.9763 |
| 全片 | 4095 | 4025 | 18 | 70 | 0.9955 | 0.9829 |

F1 0.9892。按门框合并三章：gate_left GT 888 / TP 849 / FN 39（R 0.9561），gate_center GT 1479 / TP 1448 / FN 31（R 0.9790），gate_right GT 1728 / TP 1728 / FN 0。旧口径下“完整且不贴边”的 3370 个门全部检出，另外 572 个部分/遮挡门被检出（共 581 个，漏 9 个），旧口径的 101 个“FP”里有 83 个其实是看得见但贴边的真门。

## 5. 误差分析

逐帧错误清单在 `reports/video_all_gates_errors.json`（70 个漏检 + 18 个误报，按帧列出漏检门框和误报预测框）。拼图 `reports/video_errors_sheet.jpg` 从 87 个出错帧里均匀抽 12 格，每格标了全局帧号；我逐格看过：

![视频错误案例拼图](reports/video_errors_sheet.jpg)

漏检 70 个的特征。 全部是左门 39 个、中门 31 个，右门 0；clear 15、training 23、overcast 32。对照 `video_gt_all_v2.jsonl` 的字段，这 70 个漏检门的 `clipped` 全为 true，`vis_ratio` 全为 1：它们在画面内的部分没有被其他物体遮住，都是外框被画面边界截断的近距离门。深度 0.67–2.45 m（中位 1.23 m；<1 m 24 个、1–1.5 m 25 个、1.5–2 m 20 个、2–2.5 m 1 个），没有一个是 2.5 m 以外的门。框宽 12–500 px（中位 38.5）：11 个 <20 px、38 个 20–50 px、10 个 50–100 px、11 个 ≥100 px；49 个触左边、0 个触右边、31 个触上边、42 个触下边（可重叠）。

看错误图，这些截断门有两种外形：

1. 门转到画面外，只剩左边一条窄柱或一个角。例如帧 300 左门 `[0,37,82,720]`（1.66 m），帧 307 左门 `[0,412,12,720]` 只剩左下角一小块。人在图上也不容易认出完整门形。
2. 近处大门超出画面上下沿，例如帧 1567 左门 `[0,0,500,720]`、帧 1042 左门 `[158,0,474,720]`。画面里的人眼能认出是门框，但模型对“被裁掉上下横梁的大框”把握不足。

和标注的关系：v4 已修掉投影框虚高的问题，剩下的漏检与训练框错误不是同一现象。全片触边的门共 721 个，检出 651 个（R 90.3%）；不触边的 3374 个门全部检出。70 个漏检都落在触边门里，且全是近门；训练集 955 个框里带 `clipped` 标记的有 174 个，近距离、只露一条边或上下被截断的大框样本相对少。overcast 段漏检 32 个最多，低对比度可能让边界处的框更难被判成完整目标。下一步优先补这类近距离截断门样本，再试 960/1024 输入，而不是继续只加普通完整门。

误报 18 个。 全部出现在第 3 段 overcast，置信度 0.353 到 0.7505，其中 10 个在帧 1496 及以后。按框与同帧 GT 的位置关系，18 个分成三类：

- 真门旁边的第二框或碎片框，11 个。 例如帧 1702 已有正确框 `[628,275,810,443]`，又在它右边多出 `[789,297,855,403]`；帧 1198 左缘真门 `[74,214,384,523]` 旁边还有 `[0,242,91,499]`；帧 1719 中线框中门 `[610,279,789,444]` 的右半又被 `[730,303,841,412]` 框了一次；帧 1683 的 `[826,287,918,408]` 跨在中门与右门之间。这些框多覆盖门框边缘的一根柱、一条亮边或两门相邻处，模型把同一片结构拆成了第二个目标；与真框 IoU 多数只有 0.02–0.28，NMS 压不掉。全程没有跟踪，帧间不共享 ID，所以这类碎片会在连续帧里反复出现。
- 墙面背景带上没有真门的框，6 个。 帧 1412、1425、1433、1435、1436、1518，例如 1412 的 `[316,296,441,397]` 落在左缘门 `[0,110,197,631]` 与右门 `[545,234,848,488]` 之间的墙面上，1518 的 `[294,302,387,396]` 也在同一条带子上。它们集中在 x≈233–441、y≈295–402，overcast 下墙面水波亮块与门框颜色接近，低阈值时被当成目标。
- 画面左缘孤立小框，1 个。 帧 1496 只有右侧一扇门 `[373,184,811,543]`，但最左缘 `[0,250,52,423]` 多出一个宽 52 px、conf 0.399 的框；框里只有一个小亮方块/墙缘标记，附近没有门柱，与上面 6 个墙面带框位置不连续，不计入“墙面带”那组。

测试集的 9 个漏检、5 个误报。 9 个漏检里 4 个在 ≥8 m、6 个在 >30° 斜视，和视频里远/斜的小框难检一致。5 个误报要单独说：它们的框都是贴着画面左右边界的窄竖条（宽 28–45 px，`x≤34` 或 `x≥1234`），置信度 0.607–0.835，分布 clear 2、training 1、overcast 2。抽查 `test_mix_00059`、`test_mix_00093`、`test_mix_00096` 可见边上确实有门柱的残条（另 2 个 `test_mix_00045`、`test_mix_00075` 未逐张放大目检残条，只按标签缺失和框位置统计）；`capture_gate_v2.js` 的 `validLabels` 对出画目标要求“裁后框面积/完整框面积 ≥0.18”，这些只露出不到 18% 的门没有写进标签，所以模型检出来也被计成 FP。test 中没有 6/9 这类外观混淆，因为门框不是数字任务的一部分；本任务的混淆只有门与墙面/柱边/门框碎片，以及“极边角残条算不算目标”的口径边界。

试过的改进和效果。

| 问题 | 改动 | 结果 |
|---|---|---|
| v1 在 overcast 把右墙和球框边缘当门，9 个 FP；边缘门漏 | 重采，加入贴边门、遮挡门、硬背景和负样本；v2 | 背景误报基本消失；但贴边/遮挡门样本变多后，val 指标从 1.0/0.999 降到 0.980/0.947（口径变难）；v2 视频在 conf 0.55 时旧口径 TP 3935 / FP 39 / FN 16，仍有贴边/部分门问题 |
| v2 仍有墙面误报，val 的 P 低 | v3 加 72 张独立负样本，只进 train；统一 40 epochs | v3 在视频上 conf 0.70 时 FP 降到 0，但 FN 122；val mAP50-95 0.9586→0.9597，提升有限，说明光加负样本把召回也压了 |
| v3 大门框虚高/漏检，框和可见门不一致 | 审计全部框，改用可见掩膜外接框，3 个完整异常框同步修；v4 重训 | val R 0.9304→0.9522、mAP50-95 0.9597→0.9611；test mAP50-95 0.9656→0.9692；视频在 .35 下 F1 0.9892。把 v4 的 1728 帧记录按 conf≥0.70 过滤复算，得 TP3975 / FP1 / FN120 / F1 0.9850，与 v3 .70 的 TP3973 / FP0 / FN122 / F1 0.9849 接近；视频多找回的门主要来自把阈值降到 .35 |
| 低阈值有重影/墙面 FP | 在 val 上比较 0.35 与 0.70/0.75；最终用 0.35 | 0.35 F1 0.9504 vs 0.75 0.9507，几乎持平；视频 0.35 F1 0.9892 vs 0.70 0.9850。为了贴边小目标召回，保留 0.35；18 个 FP 都保留在错误图和错误清单里 |

当时没做的：没有训练更大模型（YOLO11s/m）做规模对比，因为当前 YOLO11n 在 8 GB 卡上已够用，先把标注和负样本问题解决更划算；没有加 ByteTrack 之类的跨帧跟踪，重影框可以用跟踪后的稳定 ID 和时域投票去掉，但也会引入漏跟；没有专门为 `≥8 m` 小门做切片推理。当时的计划是先补 30–50 张近距离、被画面边界截断的门（含只剩一条边的和上下被切掉的大门），同时补 20 张 overcast 墙面硬负样本，再试 960/1024 输入，最后才考虑跟踪平滑。第 7 节就是沿着这个计划继续做的。

## 6. 复现与文件索引

环境在 `C:\Users\fgz\Desktop\rbwokd\.venv`，PyTorch/Ultralytics 已装，无需重新安装。以下命令都在 `final_digit_yolo\optional_gate` 目录下执行（用相对路径时）：

```powershell
cd final_digit_yolo\optional_gate

# 训练 v4（约 7 分钟；会自动写 runs\gate_yolo11n_v4_clean）
..\..\.venv\Scripts\python.exe scripts\train_gate.py

# 用 best.pt 在独立 test 上做标准 mAP 评估 + val 阈值扫描 + 全片视频 GT 匹配统计
..\..\.venv\Scripts\python.exe scripts\evaluate_gate.py

# 对最终录制逐帧推理，输出 mp4、records、meta
..\..\.venv\Scripts\python.exe scripts\infer_gate_video.py

# 重新生成抽帧总览、错误拼图和 poster_frames.json
..\..\.venv\Scripts\python.exe scripts\make_video_figures.py
```

`evaluate_gate.py` 的视频部分和 `infer_gate_video.py` 默认读 `_work/optional_gate/video_raw_v2` 与 `video_annot_v2/frames`（录屏中间产物，按约定不进提交；本机仍有这些文件）。仓库里已经带有它们产出的 `video/inference_records.jsonl`、`reports/video_gt_all_v2.jsonl` 和 `metrics_summary.json`，所以不重录时可以直接核对已有结果；若换一台只拿到提交目录的机器，要重跑这两条脚本得先重录或带有 raw 文件。若要把视频和数据集全部从头重建，先在项目根目录起 8765 静态服务，然后：

```powershell
# 训练/验证/测试采集（会重建 data_v2；需要网页、Edge 和无头浏览器环境）
# 先在 final_digit_yolo\optional_gate 执行一次 npm install 安装 playwright-core
$env:GATE_OUT = "C:\Users\fgz\Desktop\rbwokd\final_digit_yolo\optional_gate\data_v2"
node scripts\capture_gate_v2.js
..\..\.venv\Scripts\python.exe scripts\audit_gate_neighbors.py
..\..\.venv\Scripts\python.exe scripts\prepare_gate_dataset.py
node scripts\capture_gate_negatives.js
..\..\.venv\Scripts\python.exe scripts\add_gate_negatives.py
node scripts\audit_capture_boxes.js
node scripts\rebuild_capture_labels.js
..\..\.venv\Scripts\python.exe scripts\apply_label_corrections.py
..\..\.venv\Scripts\python.exe scripts\summarize_gate_v4.py
# 最终视频录制（需要真实窗口/屏幕，不能无头）
node scripts\record_gate_video.js
```

这些采集脚本会覆盖 `data_v2`、`negative_data`、`dataset`、`dataset_neg`、`dataset_v4`、`splits`、`reports` 里的对应文件；其中 `dataset` 和 `dataset_neg` 是重算过程中的中间目录，最终只保留 `dataset_v4`。正常复现请先备份，或只跑上面的训练/评估/推理命令。`record_gate_video.js` 用 `downloads/aquavision_site` 的 gates 场景；录屏中间帧在 `_work/optional_gate/`。重采前在 `final_digit_yolo\optional_gate` 执行一次 `npm install`（装 `playwright-core` 到本目录的 `node_modules`，已被 `.gitignore` 忽略）；本机若已安装 Node.js 依赖，也可临时设 `NODE_PATH` 指向已有的 `node_modules`。

重要文件：

| 路径 | 内容 |
|---|---|
| `dataset_v4/` | images/labels 的 train、val、test 与 `data.yaml`（path 指向本机绝对路径，换机需改） |
| `data_v2/captures/`、`capture_summary.json` | 六次采集的原始位姿、逐帧标签、接收/拒绝统计 |
| `splits/{train,val,test}.txt`、`exclusions.json` | 最终划分清单和去重排除记录 |
| `reports/annotation_review/{train,val,test}_{sheet,fullres}.jpg` | 标注总览与原尺寸拼图 |
| `reports/dataset_v4_stats.json`、`dataset_v4_validation.json` | 类别/数量/深度统计与标签一致性检查 |
| `reports/split_similarity_audit.json`、`reports/legacy_runs/` | 跨集合近邻审计；v2/v3 训练和评估原始日志 |
| `scripts/train_gate.py`、`evaluate_gate.py`、`infer_gate_video.py`、`make_video_figures.py` | 训练、评估、推理、出图 |
| `scripts/review_gate_annotations.py`、`audit_split_similarity.py` | 标注重检拼图、跨 split 相似度审计 |
| `runs/gate_yolo11n_v4_clean/` | `weights/best.pt`、`last.pt`、`results.csv/png`、混淆矩阵、验证图、`args.yaml` |
| `reports/metrics_summary.json`、`test_predictions.csv` | 全部指标（含 val 扫描逐行、test 标准与操作点、视频两种口径） |
| `reports/video_poster_sheet.jpg`、`video_errors_sheet.jpg` | 12 格抽帧总览；从 87 个出错帧中抽 12 格的错误图（全部 88 个事件在 JSON） |
| `video/gate_full_inference_24fps.mp4` | 最终完整推理视频（1728 帧、72 s、带框/类别/置信度/Z/theta） |
| `reports/video_all_gates_errors.json`、`video_gt_all_v2.jsonl` | 视频全可见口径的逐帧 GT 与错误清单 |

查看最终视频可直接播放 `video/gate_full_inference_24fps.mp4`。本机没有安装 `ffplay`，可用系统播放器打开，或用 `D:\ffmpeg\bin\ffmpeg.exe` 抽帧/转码检查：

```powershell
D:\ffmpeg\bin\ffmpeg.exe -v error -i video\gate_full_inference_24fps.mp4 -f null -
```

门框识别和综合任务必做的 0–9 数字识别是两套数据、两个模型；数字任务的结果在 `final_digit_yolo/README.md`。

## 7. v5：补近距触边门、overcast 硬负样本与输入尺寸对比

v4 的验证集选了 0.35，但视频上还有两类错误：70 个漏检全是近距离、被画面边界截断的门（左门 39、中门 31，全在 <2.5 m）；18 个误报里 11 个是重复框、6 个是 overcast 墙面带、1 个是画面左缘小框。v5 只补训练集，val 和 test 保持 v4 的同一批 118/129 张图，方便横向比较。

### 7.1 补采的数据

`scripts/capture_gate_v5.js` 另采三次独立会话，只进 train：

| 会话 | 尝试/接收 | 图像 | 框 | 用途 |
|---|---|---:|---:|---|
| train_v5_near_edge_a | 411/100 | 100 | 165（贴边 128、目标贴边 101） | 三门各位置，镜头贴近到画面只剩一条边或上下被切掉 |
| train_v5_near_edge_b | 449/100 | 100 | 163（贴边 130、目标贴边 104） | 换种子与位姿，继续补近距截断门 |
| train_v5_overcast_wall_neg | 119/64 | 64 | 0 | overcast 下中门/右门之间墙面、无门的纯负样本，要求画面里没有任何门框可见像素 |

`build_gate_v5_dataset.py` 把三次采集合并进 `dataset_v5`：train 从 651 图 / 955 框增加到 915 图 / 1283 框 / 288 张空标签。构成为旧 train 651 图（427 张有门图 + 152 张采集背景 + 72 张旧补充负样本）再加 200 张 v5 近距门图（328 框）和 64 张 v5 墙面负样本；空标签 288 = 152 + 72 + 64。val 仍 118 / 209 / 23，test 仍 129 / 236 / 27。全数据集 1162 张图、1728 个框、338 张空标签。逐次尝试、拒绝原因、门号和水况计数在 `data_v5_raw/capture_summary.json`，汇总在 `reports/v5/dataset_v5_stats.json`。v5 的 264 张新图都是新会话；没有新增 test/val 图，也没有把视频帧拿去训练。抽查了 5 张近距图与 3 张墙面负样本的标注（`reports/v5/annotation_sample.jpg`）：近距大框沿可见门框外缘，贴住画面边；负样本标签为空。

### 7.2 训练与输入尺寸控制变量

仍用官方 `yolo11n.pt`、`scripts/train_gate.py`，只把 `--data` 换成 `dataset_v5`：`epochs 40`、`imgsz 800`、`batch 8`、`workers 2`、`seed 0`、`patience 15`，其余增强与 v4 相同。实际训练循环 540.1 s、wall time 567.3 s，best 是第 40 轮；权重与曲线在 `runs/gate_yolo11n_v5_edge800_e40/`（`weights/best.pt`、`results.csv/png`、混淆矩阵、验证 batch 图、`args.yaml`、`train_args_cli.json`）。

固定这个 `best.pt`、val（118 图 209 框）、conf=0.001、NMS IoU=0.7、匹配 IoU 50:95，只改 `imgsz`：

| imgsz | Precision | Recall | mAP50 | mAP50-95 | val 用时（含加载） |
|---:|---:|---:|---:|---:|---:|
| 800 | 0.98998 | 0.94564 | 0.98838 | 0.97083 | 15.38 s |
| 960 | 0.96631 | 0.95694 | 0.98720 | 0.96591 | 10.69 s |
| 1024 | 0.96789 | 0.96651 | 0.98915 | 0.96385 | 11.56 s |

1024 的 val Recall 最高（0.9665），但 mAP50-95 反而最低；800 的 mAP50-95 最高、精度也最高，因此冻结 800（与 v4 一致）。单图推理耗时 800 为 3.605 ms、960 为 3.627 ms、1024 为 4.636 ms；800 的 val wall time 15.38 s 反而高于 960 的 10.69 s 和 1024 的 11.56 s，是因为第一次调用包含模型加载，不代表稳态速度。结果在 `reports/v5/input_control.json` 与 `reports/v5/input_control/`。v5 的 val mAP50-95 从 v4 的 0.96107 升到 0.97083，但 val Recall 0.9522→0.9456、Precision 0.9686→0.9900，是精度更高、召回略低的取舍；val 指标变好主要来自误报减少。

阈值仍在 val 上扫：规则同 v4（F1 与最高值相差不超过 0.001 的候选中取最接近 0.35 的阈值，test 不参与）。v5 的 val F1 最高是 0.35（TP 203、FP 11、FN 6，P 0.9486、R 0.9713、F1 0.9598），0.30 是 0.9575，所以选 conf=0.35。完整扫描在 `reports/v5/summary.json.val_conf_sweep`。

### 7.3 独立 test：与 v4 同口径比较

先固定输入 800；`eval_gate_v5.py --phase final` 先以 conf=0.001 记录 test 的标准 mAP，再只用 val 扫描并重算阈值（得到 0.35），最后在 test 上跑 conf=0.35 操作点；test 只用于最后报告，不参与选输入或阈值（129 图、236 框）。标准 mAP 用 `model.val`（conf=0.001、NMS IoU=0.7、匹配 IoU 50:95）；操作点用 conf=0.35、NMS IoU=0.5、匹配 IoU=0.5：

| 指标 | v4 test | v5 test |
|---|---:|---:|
| Precision（标准） | 0.9956 | 0.9780 |
| Recall（标准） | 0.9572 | 0.9435 |
| mAP50 | 0.9905 | 0.9854 |
| mAP50-95 | 0.9692 | 0.9666 |
| TP / FP / FN（conf 0.35） | 227 / 5 / 9 | 229 / 10 / 7 |
| P / R / F1（conf 0.35） | 0.9784 / 0.9619 / 0.9701 | 0.9582 / 0.9703 / 0.9642 |

v5 在 val 上更好，但在旧 test 上没有全面超过 v4：操作点召回高了 0.0084、TP 多 2 个，但 FP 从 5 增到 10，P 和 F1 下降，mAP50-95 也低 0.0026。按门框看，v5 在 0.35 下左门 68/71、中门 79/80、右门 82/85（v4 是 67/71、78/80、82/85）；按水况看，v5 的 FP 是 clear 4、training 3、overcast 3（v4 为 2、1、2），FN 是 clear 2、training 1、overcast 4（v4 为 4、1、4）。10 个 FP 分两类（`test_predictions.csv` 的 `false_positives` 可逐条看）：5 个是贴画面左右边的窄条，宽 32–47 px（00059、00079、00093、00096、00106），与 v4 的 5 个窄条 FP（28–45 px）同类；另外 5 个是宽 130–715 px 的大框：00014（x 1149.8–1280，右边）、00032（x 0.1–242.8，左边）、00053（x 1035.6–1260，右边），以及两个大框误检 00016（x 7.8–722.3，宽 714.5 px，几乎贴左缘，把图中 x 434–596 的真门整个包在框内，真门只占预测框面积约 13%）和 00040（x 284.0–820.0，宽 536 px，完全在画面内，横跨背景与中门，与真门 x 582–927 的 IoU 只有 0.215）。也就是说，v4→v5 窄条残件仍为 5 个，FP 的增量全部是这 5 个更大、更不精确的框，不能归因为“对贴边残条更敏感”。模型和阈值都按 val 冻结，v5 的 test 结果没有回改。

### 7.4 新一轮完整推理视频

v5 重新录了一段 72 秒连续视频（`scripts/record_gate_video_v5.js`，raw 在 `_work/optional_gate/video_raw_v5`，`v5` 与 v4 是不同时间、不同轨迹的两次录制），逐帧推理用 `scripts/infer_gate_video.py` 的 v5 参数（记录在 `video_v5/inference_meta.json`），输出：

- `video_v5/gate_full_inference_24fps.mp4`：H.264、yuv420p、1280×720、24 fps、1728 帧、72.0 s、5.38 Mbps、48.41 MB，`ffmpeg -v error -i ... -f null -` 解码退出码 0；没有剪帧，也没有删掉出错片段。抽看 8 个整帧（0–1500 之间）确认左上标记是 `v5 | conf 0.35 | iou 0.50 | imgsz 800`，框和标签压在目标上方、未遮住门框主体。
- 统计脚本 `scripts/analyze_gate_v5_video.py`：先用 `scripts/rebuild_video_gt_all_v5.js` 按录制位姿重算“所有可见门”的 GT（规则与 v4 相同：可见像素≥80、可见掩膜紧框宽≥12 且高≥20；不按可见面积占比抛弃贴边门），得到 4155 个 GT；旧录制协议（面积占比≥0.5）只有 4040 个，重算把 115 个贴边门纳入 GT。预测框与该 GT 做 IoU≥0.5 的一对一贪心匹配。GT 文件 `reports/v5/video_gt_all_v5.jsonl`，错误清单 `reports/v5/video_v5_errors_all.json`，拼图 `reports/v5/video_v5_error_sheet.jpg`（上排 6 个误报，下排 6 个漏检，已逐格查看），汇总 `reports/v5/video_v5_summary.json`。

| 章节 | GT | TP | FP | FN | P | R |
|---|---:|---:|---:|---:|---:|---:|
| 01 clear | 1412 | 1404 | 0 | 8 | 1.0000 | 0.9943 |
| 02 training | 1395 | 1385 | 0 | 10 | 1.0000 | 0.9928 |
| 03 overcast | 1348 | 1322 | 9 | 26 | 0.9932 | 0.9807 |
| 全片 | 4155 | 4111 | 9 | 44 | 0.9978 | 0.9894 |

F1 0.9936。只看完整可见门（`full_gt_only`）：GT 1328、TP 1328、FN 0、FP 9，P 0.9933、R 1.0000。按门框：左门 GT 965 / TP 938 / FN 27（R 0.9710），中门 1462 / 1445 / 17（R 0.9884），右门 1728 / 1728 / 0。

漏检 44 个全部是 `clipped=true` 且 `vis_ratio=1` 的贴边门：左门 27、中门 17，clear 8、training 10、overcast 26。帧集中在 167–169、256–258、753–755、843–847、1388–1408 等段。按 GT 框宽分：25 个 ≤40 px、17 个 41–100 px、2 个 >100 px（f847 宽 113 px，f1388 的 [152,0,517,720] 宽 365 px，是上下被切而不是窄条）；与 v4 全是近距截断门的漏检同源，v5 把全片漏检从 70 降到 44，但没完全解决最极端的贴边。误报 9 个全在 overcast，帧 1157、1158、1161、1178、1711、1718、1719、1724、1727，conf 0.3554–0.6782。`summary.json` 按“与真框 best IoU≥0.3 才算重复框”的脚本规则把它们全部记为 `fp_background`，所以 `fp_duplicate=0`；但逐框对位 `reports/v5/video_gt_all_v5.jsonl`发现 9/9 都与真门 GT 有面积重叠，重叠面积占 FP 框面积 13.3%–42.6%，best IoU 0.021–0.133。其中 1157、1158、1161、1178、1724 五个重叠 32.8%–42.6%，位置就在中门右缘（x≈715–775）到右门左缘（x≈796–828）一带；另有 1711、1718、1719、1727 四个重叠 13.3%–19.8%。按 v4 第 5 节（189–191 行）把“与真框重叠 32%–59%、best IoU 0.07–0.28”归为第二框/碎片的口径，这 5 个应算门边第二框，不能因为脚本把它们归入 background 就宣称重复框消失。

关于跟踪去重，这轮没有实现 ByteTrack 或其他跨帧跟踪，也没有做跟踪与不跟踪的对照，所以目前还不能判断时域去重有没有用。v5 脚本按 best IoU≥0.3 得到重复框 0，但上面的逐框核对说明，9 个误报中 5 个与真门边缘重叠 32.8%–42.6%，按 v4 的重叠面积口径仍属第二框/碎片，并且集中在 overcast 连续帧（1157–1178、1711–1727）。下一步应先统一重复框和背景的判定口径，再做跟踪对照，同时看漏检、误检和延迟；极端贴边漏检和墙面误检还需要切片、更高分辨率或难负样本。

### 7.5 v5 复现命令与新增文件

在 `final_digit_yolo\optional_gate` 下：

```powershell
# 需先起 8765 静态服务（见第 1 节）
node scripts\capture_gate_v5.js
..\..\.venv\Scripts\python.exe scripts\build_gate_v5_dataset.py
..\..\.venv\Scripts\python.exe scripts\train_gate.py --name gate_yolo11n_v5_edge800_e40 --data dataset_v5\data.yaml --epochs 40 --imgsz 800 --batch 8 --workers 2 --seed 0 --patience 15
..\..\.venv\Scripts\python.exe scripts\eval_gate_v5.py --phase control
..\..\.venv\Scripts\python.exe scripts\eval_gate_v5.py --phase final
# 重录新视频（会重建 video_raw_v5；需要 Edge/可录制桌面）与推理、重算 GT、出统计图
node scripts\record_gate_video_v5.js
..\..\.venv\Scripts\python.exe scripts\infer_gate_video.py --weights runs\gate_yolo11n_v5_edge800_e40\weights\best.pt --raw ..\..\_work\optional_gate\video_raw_v5 --out video_v5 --imgsz 800 --conf 0.35 --iou 0.50
node scripts\rebuild_video_gt_all_v5.js
..\..\.venv\Scripts\python.exe scripts\analyze_gate_v5_video.py
```

`record_gate_video_v5.js`、`infer_gate_video.py` 的 v5 输出目录/权重参数与录屏路径见各自脚本；raw 视频帧在 `_work/optional_gate/video_raw_v5`，按约定不进提交。v5 主要产物：`dataset_v5/`、`data_v5_raw/`、`runs/gate_yolo11n_v5_edge800_e40/`、`reports/v5/{summary.json,input_control.json,input_control/,dataset_v5_stats.json,annotation_sample.jpg,test_predictions.csv,video_v5_summary.json,video_v5_errors_all.json,video_v5_error_sheet.jpg,video_gt_all_v5.jsonl,video_gt_all_v5_summary.json}`、`video_v5/{gate_full_inference_24fps.mp4,inference_records.jsonl,inference_meta.json,recording_summary.json}`。v4 的旧权重和旧视频仍在原位，便于对照；第 1–6 节仍对应 v4 的产物。

## 8. 尚未解决的问题

没有试更大模型或切片推理，也没有实现跨帧跟踪或做跟踪对照，因此 9 个误报里贴近真门边缘的那 5 个能否靠跟踪去掉，还没有验证。极端贴边门仍漏 44 个，overcast 带仍误报 9 个（其中 5 个按 v4 口径属第二框/碎片），旧 test 的 mAP50-95 比 v4 低 0.0026，操作点 F1 低 0.0059。再往下可以优先对近距贴边小条试固定尺寸切片或 1024 输入并给贴边目标加权，同时继续补 overcast 墙面带的负样本；等第二框和背景的判定口径统一后，再录新视频比较跟踪与不跟踪的效果。

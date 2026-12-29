# -*- coding: utf-8 -*-
"""Generate the course report from human-verified annotation experiment records."""
import csv
import glob
import json
import os
import shutil


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
LEDGER = os.path.join(DATA, "ledger")
RESULTS = os.path.join(ROOT, "results")
HUMAN_RESULTS = os.path.join(RESULTS, "human_rerun")
MAIN_PATH = os.path.join(LEDGER, "evolution_human_ledger.json")
CONTROL_PATH = os.path.join(LEDGER, "evolution_human_control_ledger.json")
ATTRIBUTION_PATH = os.path.join(HUMAN_RESULTS, "attribution.json")
OUTPUT = os.path.join(ROOT, "人工智能课程实训-大作业论文-2024156052谢庆楷.doc")
TITLE = "数据闭环驱动的模型进化系统——面向票据文本行检测与识别的人工参与实验"


def load_json(path):
    with open(path, encoding="utf-8-sig") as file:
        return json.load(file)


main = load_json(MAIN_PATH)
control = load_json(CONTROL_PATH)
attribution = load_json(ATTRIBUTION_PATH)
splits = load_json(os.path.join(DATA, "splits.json"))
with open(
    os.path.join(DATA, "human_rerun", "timing", "main", "R1.csv"),
    encoding="utf-8-sig",
    newline="",
) as file:
    r1_timing = list(csv.DictReader(file))
manual_seconds = [
    float(row["elapsed_seconds"])
    for row in r1_timing
    if row["annotation_mode"] == "manual"
]
prelabel_seconds = [
    float(row["elapsed_seconds"])
    for row in r1_timing
    if row["annotation_mode"] == "prelabel"
]
manual_mean = sum(manual_seconds) / len(manual_seconds)
prelabel_mean = sum(prelabel_seconds) / len(prelabel_seconds)
time_reduction = 1 - prelabel_mean / manual_mean
prelabel_verified = sum(
    int(row["verified_boxes"]) for row in r1_timing
    if row["annotation_mode"] == "prelabel"
)
prelabel_missed = sum(
    int(row["added_missed_boxes"]) for row in r1_timing
    if row["annotation_mode"] == "prelabel"
)

CONTENT = [
    ("marker", "【正文】"),
    ("chapter", "第一章 简介"),
    ("section", "1.1 简介"),
    ("body", "自然场景文档图像中的文字检测与识别会受到字体、打印质量、密集排版、透视变化、模糊和光照等因素影响。只依靠一次性训练，难以覆盖不断变化的图像分布；如果没有可追踪的数据版本、统一评估集和人工反馈入口，也很难判断模型变化来自样本数量、样本选择还是训练波动。"),
    ("body", "本项目面向票据文本行检测与识别，组合 Label Studio、YOLO11n、PaddleOCR 与 Flask 演示服务，建立“样本选择—预标注—人工校正—版本化—训练评估—部署反馈”的迭代流程。研究重点不是提出新的检测网络，而是记录真实人工标注工作量、把每轮结果固化为数据与模型版本，并用相同标注预算的随机对照检验选样策略是否带来额外收益。"),
    ("section", "1.2 相关工作"),
    ("body", "Label Studio 提供任务导入、标注和结果导出接口，可作为独立的标注服务接入业务系统；本项目据此将标注界面与数据版本构建解耦，而不是直接读写其内部数据库[1]。YOLO 系列检测器适合提供文本行候选框，PaddleOCR 则覆盖文本检测与识别流程；本项目将检测框建议与人工确认的转录文字分开核验，避免把模型输出误当作标注真值[4-5]。"),
    ("body", "主动学习研究常以不确定性或代表性作为优先标注样本的线索，目标是在有限标注预算下提高模型效果[2]。SROIE 是收据图像文字识别与信息抽取的公开基准之一[3]。本项目借鉴不确定性选样思想，在同一公开候选池和每轮相同新增预算下设置随机补样组；由于样本量和轮次有限，实验结果只用于说明本项目观察到的差异，不外推为普遍规律。"),
    ("chapter", "第二章 系统设计"),
    ("section", "2.1 数据闭环架构设计"),
    ("body", "图1概括从数据进入到线上回流的闭环。输入是带来源与图像哈希的票据图像；预标注环节输出候选文本框和文字；Label Studio 中经人工核验提交的 JSON 才能成为训练标注；版本构建输出 YOLO 与 PaddleOCR 可用的数据文件、样本清单和统计；训练评估输出模型权重、指标与运行记录；部署端向识别界面提供当前模型版本，识别快照及用户反馈则可形成下一轮待处理任务。"),
    ("figure", "fig1_architecture.png"),
    ("caption", "图1 数据闭环架构与标注平台接口边界"),
    ("body", "Label Studio 是外部服务，系统仅通过公开 REST API 或预测后端协议导入任务、提供建议并导出标注，不把它的内部存储当作本项目的数据接口。数据契约以 dataset_version、model_version、deploy_version 逐级引用；版本清单记录样本 ID、图像 SHA-256、数据来源、困难标签、框数及锁定测试集哈希，模型记录绑定数据集版本、训练配置 SHA-256、代码版本指纹、权重 SHA-256 和评估指标，使历史模型可以按“数据集版本＋训练配置＋代码版本”定位复现条件。"),
    ("body", "异常反馈链路从 /api/recognize 开始：服务保存原图位置及当时的预测框、模型版本和部署版本快照；客户端可提交错误类型反馈，也可直接触发 /api/reflow。待处理队列用样本 ID 与模型版本组成去重键，重复上报合并计数并提高优先级，前端统计待处理量，人工修订后可导出 Label Studio JSON 进入下一版数据集。上线前应在锁定测试集核对指标和版本账本，再调用部署接口切换；历史部署记录支持回滚。本项目实现了接口、快照、去重、优先级和切换/回滚演示，但尚无真实生产流量，也未实现带明确数值阈值的自动准入闸门。"),
    ("section", "2.2 冷启动与智能预标注"),
    ("body", f"数据从公开 ModelScope OmniData/SROIE（ICDAR 2019）收据集整理而来，不是自采图像。预处理为每张图像保留样本 ID、来源、图像哈希、文本框和亮度、对比度、清晰度、文字密度等特征，并按困难标签分层。当前划分包含冷启动池 {len(splits['cold_start'])} 张、候选池 {len(splits['candidate_pool'])} 张和独立锁定测试集 {len(splits['locked_test'])} 张；冷启动特征标签存在交叠，覆盖模糊/低对比 {splits['cold_start_coverage'].get('模糊/低对比', 0)} 张、密集小字 {splits['cold_start_coverage'].get('密集小字', 0)} 张、长文本行 {splits['cold_start_coverage'].get('长文本行', 0)} 张、光照不均 {splits['cold_start_coverage'].get('光照不均', 0)} 张、常规 {splits['cold_start_coverage'].get('常规', 0)} 张。项目未采集自有图像，因此不能声称已控制自采场景的光照、角度或背景分布。"),
    ("body", "首轮从冷启动池选 10 张：其中 4 张由人工从空白开始框选，6 张先由模型生成建议再逐框校正。无可用 YOLO 时调用 PaddleOCR 产生初始建议；后续轮次可使用当前部署模型的检测框。任务经 Label Studio API 批量导入，标注员负责删误框、补漏框、调整边界和核验文字，提交结果再导出。人工提交和完整计时缺一不可，程序不以预测标签回退替代人工结果。"),
    ("body", f"R1 逐图计时显示，纯手工组平均 {manual_mean:.1f} 秒/张（n={len(manual_seconds)}），预标注校正组平均 {prelabel_mean:.1f} 秒/张（n={len(prelabel_seconds)}），本批次均值差为 {time_reduction * 100:.1f}%。校正记录中，6 张预标注图像共核对 {prelabel_verified} 个匹配框、删除 10 个误框，登记补漏 {prelabel_missed} 个；因此按该轮人工记录计算的补漏比例为 {prelabel_missed / max(1, prelabel_verified + prelabel_missed) * 100:.1f}%。纯手工组没有预标注候选框，漏标率与预标注组的定义不可直接比较；小样本及图像难度差异也使时间差只能作为描述性证据，不能宣称普遍节省比例。"),
    ("section", "2.3 数据资产化与迭代积累"),
    ("body", "人工提交结果经过任务唯一性、样本覆盖、文本非空和计时完整性检查后，归档为 annotations.json，再分别导出 YOLO 切片训练格式与 PaddleOCR 检测/识别格式。数据版本以父版本和抽样策略连接迭代：DS-human-v1、v2、v3 累计 10、20、30 张，分别有 478、908、1237 个文本框；清单还记录样本来源、困难标签、图像哈希和版本哈希。"),
    ("body", "版本内按固定随机种子将约 20% 样本留作验证集；锁定测试集从原始 SROIE 测试划分中固定 60 张，并保存组合哈希。数据构建器明确拒绝与锁定测试集重叠的训练版本，模型评估使用同一测试集，且该集合不用于选样或调参。当前各轮新增数据全部来自公开 SROIE；没有线上回流样本或自采样本，也没有对这些公开样本实施额外脱敏。若后续接入真实票据或用户上传图像，应在入队前制定个人信息遮挡、访问控制和保留期限策略，本次演示不能替代这些治理措施。"),
    ("section", "2.4 模型进化与归因分析"),
    ("body", "每轮训练以 YOLO11n 预训练权重初始化，固定 30 个 epoch、640 输入尺寸、batch=8 和随机种子，高分辨率图像按切片方案训练；各轮复用同一锁定测试集和训练配置。PaddleOCR 流程用于文本行识别与预标注，但本次三轮核心增量实验主要检验检测器在人工标注数据和选样策略变化下的表现，不能把检测器增益等同于识别器也完成了有效微调。"),
    ("body", "为区分“多加数据”与“选对数据”，主线和随机对照共享 R1 起始集，R2、R3 每轮均新增 10 张，训练配置一致。主线 DS-human-v1/v2/v3 分别训练为 M-human-v1/v2/v3；随机对照 DS-human-random-v2/v3 对应 M-human-random-v2/v3。人工核对按预测框与最终标注 IoU≥0.5 匹配：主线 R2 记录删除 52 个误框、补入 229 个漏框、修正 12 处文本；R3 分别为 77、12 和 16。R2 漏框较多，说明该轮困难样本暴露了预标注覆盖不足；R3 补漏数减少但仍有误框，说明错误类型随样本而变，不能只靠模型置信度替代人工审核。"),
    ("section", "2.5 在线服务与反馈回流"),
    ("body", "Flask 前端提供图像识别、检测框展示、模型版本状态、错误类型反馈和异常图像回流；API 支持版本查询、部署切换、回滚、待处理队列查看、人工修订及标注 JSON 导出。识别时保留原图路径与预测快照，使反馈可以追溯到当时使用的模型和输出；回流队列去重并累计重复上报优先级。该链路可现场演示“识别—报错—生成队列任务—人工修订—导出”，但实验样本并非生产用户反馈。当前反馈表单记录错误类型，没有把可选改正文本纳入反馈台账；改正内容需通过修订标注流程保存。"),
    ("chapter", "第三章 性能分析"),
    ("section", "3.1 锁定测试集结果"),
    ("table", "metrics"),
    ("caption", "表1 人工主线与随机对照在锁定测试集上的指标"),
    ("figure", "map50_three_rounds.png"),
    ("caption", "图2 主线与随机组 mAP@0.5 随累计标注量变化"),
    ("body", f"主线 mAP@0.5 从 R1 的 {main[0]['metrics']['map50']:.4f} 增至 R2 的 {main[1]['metrics']['map50']:.4f}，R3 为 {main[2]['metrics']['map50']:.4f}；对应文本行准确率为 {main[0]['metrics']['text_acc_line']:.4f}、{main[1]['metrics']['text_acc_line']:.4f}、{main[2]['metrics']['text_acc_line']:.4f}。检测指标上升而文本行准确率下降，因此本实验只得出检测性能改善，不声称 OCR 文本识别同步改善。"),
    ("body", f"在相同累计样本量下，R2 主线/随机组 mAP@0.5 分别为 {main[1]['metrics']['map50']:.4f}/{control[0]['metrics']['map50']:.4f}；R3 分别为 {attribution['main_final_map50']:.4f}/{attribution['control_final_map50']:.4f}。最终差值为 +{attribution['strategy_gain']:.4f}。该结果支持本次小样本实验中低置信度选样优于随机补样；样本量和轮次有限，不能据此推断普遍因果规律。"),
    ("section", "3.2 轻量化与服务性能"),
    ("body", "三轮模型权重均约 5.242 MB，账本中的主线端到端记录时延为 98.14、104.27、80.62 ms。单独的格式对照评估中，PyTorch FP32 为 5.242 MB、121.53 ms；ONNX FP32 为 10.113 MB、221.12 ms；ONNX FP16 为 5.108 MB、341.19 ms，体积仅减少约 2.6%，本机 CPU 时延反而变长。该对照的 mAP@0.5 分别为 0.8806、0.8806 和 0.8823，FP16 文本行准确率为 0.8239，和账本中三轮端到端识别指标口径不同，故不混为同一项实验结果。INT8 产物体积约 2.874 MB，但本机 ONNX Runtime 缺少 ConvInteger 算子实现，未能完成有效推理；因此只报告文件体积，不声称其精度或时延达标。"),
    ("chapter", "第四章 讨论"),
    ("body", "本项目完成了三轮人工标注、数据版本沉淀、锁定测试评估、同预算随机对照以及可演示的在线反馈与回流服务。相同 30 张预算下，主线最终 mAP@0.5 比随机对照高 0.0164；主线边际增益由 R1→R2 的 0.0975 降至 R2→R3 的 0.0113，说明追加样本仍有收益但边际幅度变小。由于单轮仅新增 10 张且种子与样本难度有限，该结果只能支持本次实验内的不确定性选样优势，不能单独证明普遍因果关系。"),
    ("body", "检测 mAP 提升并未转化为文本行准确率提升：主线从 0.8136 降至 0.7156，字符准确率也从 0.9660 降至 0.9571。后续应将检测与识别作为独立目标，增加识别器专项训练和按文本长度、模糊度、低对比度分层的错误分析。预标注计时比较只有 4 张手工图和 6 张校正图，且两组图像难度未严格配对；记录中的补漏数为零也不等于真实场景漏标率为零，因此不能据此夸大效率或质量。"),
    ("body", "主要局限还包括：训练数据来自单一公开英文收据基准，迁移到中文票据和其他文档类型尚未验证；在线反馈是本地演示链路，未采集真实用户分布；自动化上线阈值和用户反馈中的文本修正持久化仍需完善；ONNX FP16 在本机没有获得时延收益，INT8 运行失败。下一步应扩大且配对标注样本，补齐个人信息治理和自动准入规则，在真实回流数据上复现实验，并针对目标硬件重新评估量化或其他推理后端。"),
    ("section", "参考文献"),
    ("reference", "[1] HumanSignal. Label Studio Documentation: Import and Export Tasks; ML Backend and API."),
    ("reference", "[2] Settles B. Active Learning Literature Survey[R]. University of Wisconsin-Madison, 2009."),
    ("reference", "[3] Huang Z, et al. ICDAR2019 Competition on Scanned Receipt OCR and Information Extraction[C]. ICDAR, 2019."),
    ("reference", "[4] Ultralytics. Ultralytics YOLO Documentation[EB/OL]."),
    ("reference", "[5] PaddlePaddle. PaddleOCR Documentation[EB/OL]."),
]


def build():
    import win32com.client as win32
    import pythoncom

    launched_word = False
    try:
        word = win32.GetActiveObject("Word.Application")
    except pythoncom.com_error:
        word = win32.Dispatch("Word.Application")
        launched_word = True
        word.Visible = False
        word.DisplayAlerts = 0
    output_path = os.path.normcase(os.path.abspath(OUTPUT))
    document = None
    for index in range(1, word.Documents.Count + 1):
        item = word.Documents.Item(index)
        if os.path.normcase(os.path.abspath(item.FullName)) == output_path:
            document = item
            break
    if document is None:
        templates = glob.glob(os.path.join(os.path.dirname(ROOT), "*.doc"))
        if not templates:
            raise FileNotFoundError("找不到课程答题纸 .doc 模板。")
        shutil.copyfile(templates[0], OUTPUT)
        document = word.Documents.Open(OUTPUT)
    try:
        def find_text(text):
            selection = document.Content
            finder = selection.Find
            finder.ClearFormatting()
            finder.Text = text
            finder.Forward = True
            finder.Wrap = 0
            return selection if finder.Execute() else None

        cover_title = find_text("Xxxx")
        if cover_title:
            cover_title.Text = TITLE
        placeholder = find_text("题目xxxx")
        if placeholder:
            placeholder.Text = ""
        marker = find_text("【摘要】")
        start = marker.Start if marker else document.Content.End - 1
        document.Range(start, document.Content.End - 1).Delete()

        def reset_paragraph(range_obj):
            fmt = range_obj.ParagraphFormat
            fmt.LeftIndent = 0
            fmt.RightIndent = 0
            fmt.FirstLineIndent = 0
            fmt.SpaceBefore = 0
            fmt.SpaceAfter = 6
            fmt.LineSpacingRule = 1

        def add_paragraph(text, size=12, bold=False, font="宋体",
                          alignment=3, style="body"):
            start = document.Content.End - 1
            point = document.Range(document.Content.End - 1, document.Content.End - 1)
            point.InsertAfter(text + "\r")
            paragraph_range = document.Range(start, start + len(text) + 1)
            paragraph_range.Font.Name = "Times New Roman"
            paragraph_range.Font.NameAscii = "Times New Roman"
            paragraph_range.Font.NameOther = "Times New Roman"
            paragraph_range.Font.NameFarEast = font
            paragraph_range.Font.Size = size
            paragraph_range.Font.Bold = bold
            reset_paragraph(paragraph_range)
            fmt = paragraph_range.ParagraphFormat
            fmt.Alignment = alignment
            fmt.KeepWithNext = style in ("chapter", "section", "caption")
            if style == "body":
                fmt.FirstLineIndent = 24
            elif style == "reference":
                fmt.LeftIndent = 18
                fmt.FirstLineIndent = -18
                fmt.Alignment = 0
                fmt.LineSpacingRule = 0
            elif style == "caption":
                fmt.FirstLineIndent = 0
                fmt.SpaceBefore = 3
                fmt.SpaceAfter = 8
                fmt.LineSpacingRule = 0
            elif style == "chapter":
                fmt.FirstLineIndent = 0
                fmt.SpaceBefore = 8
                fmt.SpaceAfter = 10
                fmt.KeepWithNext = True
            elif style == "section":
                fmt.FirstLineIndent = 0
                fmt.SpaceBefore = 6
                fmt.SpaceAfter = 6
                fmt.KeepWithNext = True
            return paragraph_range

        def add_figure(filename, caption):
            path = os.path.join(
                HUMAN_RESULTS, "figures", filename
            ) if filename == "map50_three_rounds.png" else os.path.join(
                RESULTS, "figures", filename
            )
            if not os.path.isfile(path):
                raise FileNotFoundError(f"报告图表缺失：{path}")
            point = document.Range(document.Content.End - 1, document.Content.End - 1)
            point.InsertAfter("\r")
            point = document.Range(document.Content.End - 1, document.Content.End - 1)
            image = document.InlineShapes.AddPicture(os.path.abspath(path), False, True, point)
            image.Width = 400
            reset_paragraph(image.Range)
            image.Range.ParagraphFormat.Alignment = 1
            image.Range.ParagraphFormat.KeepWithNext = True
            add_paragraph(caption, 10.5, font="宋体",
                          alignment=1, style="caption")

        def add_metrics_table():
            headers = [
                "组别/轮次", "累计图像", "mAP@0.5", "Precision",
                "Recall", "行准确率", "时延(ms)",
            ]
            rows = []
            for record in main:
                metrics = record["metrics"]
                rows.append([
                    f"主线 R{record['round']}", str(record["n_images"]),
                    f"{metrics['map50']:.4f}", f"{metrics['precision']:.4f}",
                    f"{metrics['recall']:.4f}", f"{metrics['text_acc_line']:.4f}",
                    f"{metrics['latency_ms']:.2f}",
                ])
            for record in control:
                metrics = record["metrics"]
                rows.append([
                    f"随机 R{record['round']}", str(record["n_images"]),
                    f"{metrics['map50']:.4f}", f"{metrics['precision']:.4f}",
                    f"{metrics['recall']:.4f}", f"{metrics['text_acc_line']:.4f}",
                    f"{metrics['latency_ms']:.2f}",
                ])
            point = document.Range(document.Content.End - 1, document.Content.End - 1)
            point.InsertAfter("\r")
            point = document.Range(document.Content.End - 1, document.Content.End - 1)
            table = document.Tables.Add(point, len(rows) + 1, len(headers))
            table.Borders.Enable = 1
            table.AutoFitBehavior(1)
            table.Rows.Alignment = 1
            for col, value in enumerate(headers, 1):
                cell = table.Cell(1, col)
                cell.Range.Text = value
                cell.Range.Font.Bold = True
                cell.Range.Font.Name = "Times New Roman"
                cell.Range.Font.NameAscii = "Times New Roman"
                cell.Range.Font.NameFarEast = "宋体"
                cell.Range.Font.Size = 9
                cell.VerticalAlignment = 1
            for row_no, values in enumerate(rows, 2):
                for col, value in enumerate(values, 1):
                    cell = table.Cell(row_no, col)
                    cell.Range.Text = value
                    cell.Range.Font.Name = "Times New Roman"
                    cell.Range.Font.NameAscii = "Times New Roman"
                    cell.Range.Font.NameFarEast = "宋体"
                    cell.Range.Font.Size = 9
                    cell.VerticalAlignment = 1

        for section in document.Sections:
            page = section.PageSetup
            page.TopMargin = 2.5 * 72 / 2.54
            page.BottomMargin = 2.5 * 72 / 2.54
            page.LeftMargin = 3 * 72 / 2.54
            page.RightMargin = 2.5 * 72 / 2.54

        add_paragraph("题目：" + TITLE, 14, True, "黑体", 1, "chapter")
        abstract = (
            "本文围绕票据文本行检测与识别，构建 Label Studio、YOLO11n、PaddleOCR 与 Flask "
            "组成的数据闭环，并使用三轮真实人工标注及同预算随机选样对照进行实测。主线和随机组"
            "共享 R1 起始数据，每轮新增 10 张；锁定测试集固定为 60 张。主线 mAP@0.5 从 0.7718"
            "升至 0.8806，随机组终轮为 0.8642，差值为 0.0164；但主线文本行准确率从 0.8136"
            "降至 0.7156，说明检测提升不等于 OCR 文本质量同步提高。报告进一步分析冷启动预标注"
            "的人工校正耗时、数据版本与复现契约、错误归因、线上反馈回流和 ONNX 轻量化结果，"
            "并明确小样本、无真实线上流量及 INT8 运行失败等局限。"
        )
        abstract_range = add_paragraph("【摘要】" + abstract, 12, False, "宋体", 3, "body")
        document.Range(abstract_range.Start, abstract_range.Start + 4).Font.Bold = True
        keywords_range = add_paragraph(
            "【关键词】数据闭环；人工标注；预标注校正；数据版本；主动选样；YOLO；OCR",
            12, False, "宋体", 3, "body",
        )
        document.Range(keywords_range.Start, keywords_range.Start + 5).Font.Bold = True
        for index, (kind, text) in enumerate(CONTENT):
            if kind == "marker":
                add_paragraph(text, 12, True, "宋体", 0, "section")
            elif kind == "chapter":
                add_paragraph(text, 16, True, "黑体", 1, "chapter")
            elif kind == "section":
                add_paragraph(text, 14, True, "黑体", 0, "section")
            elif kind == "body":
                add_paragraph(text, 12, False, "宋体", 3, "body")
            elif kind == "reference":
                add_paragraph(text, 10.5, False, "宋体", 0, "reference")
            elif kind == "figure":
                caption = CONTENT[index + 1][1]
                add_figure(text, caption)
            elif kind == "caption":
                if index == 0 or CONTENT[index - 1][0] != "figure":
                    add_paragraph(text, 10.5, False, "宋体", 1, "caption")
            elif kind == "table":
                add_metrics_table()
        document.Save()
        print(
            f"Generated {OUTPUT}; pages={document.ComputeStatistics(2)}, "
            f"tables={document.Tables.Count}, figures={document.InlineShapes.Count}"
        )
    finally:
        if launched_word:
            document.Close(True)
            word.Quit()


if __name__ == "__main__":
    build()

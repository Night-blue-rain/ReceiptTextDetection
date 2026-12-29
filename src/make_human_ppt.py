# -*- coding: utf-8 -*-
"""Generate the defense deck using only measured human-rerun results."""
import json
import os
import shutil
import glob


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
LEDGER = os.path.join(ROOT, "data", "ledger")
HUMAN_RESULTS = os.path.join(RESULTS, "human_rerun")
OUTPUT = os.path.join(ROOT, "答辩PPT-深圳大学模板.pptx")


def load_json(path, default):
    if not os.path.isfile(path):
        return default
    with open(path, encoding="utf-8-sig") as file:
        return json.load(file)


main = load_json(os.path.join(LEDGER, "evolution_human_ledger.json"), [])
control = load_json(
    os.path.join(LEDGER, "evolution_human_control_ledger.json"), []
)
attribution = load_json(os.path.join(HUMAN_RESULTS, "attribution.json"), {})
splits = load_json(os.path.join(ROOT, "data", "splits.json"), {})
main_r1 = main[0]
main_r2 = main[1]
main_r3 = main[2]
control_r2 = control[0]
control_r3 = control[1]
chart = os.path.join(HUMAN_RESULTS, "figures", "map50_three_rounds.png")
architecture = os.path.join(RESULTS, "figures", "fig1_architecture.png")
dataflow = os.path.join(RESULTS, "figures", "fig2_dataflow.png")


def metric(record, name):
    return record["metrics"][name]


def f(value, digits=4):
    return f"{value:.{digits}f}"


def build():
    templates = glob.glob(os.path.join(os.path.dirname(ROOT), "*.pptx"))
    template = next(
        (path for path in templates if "模板" in os.path.basename(path)), None
    )
    if template is None:
        raise FileNotFoundError("找不到深圳大学 PowerPoint 模板。")

    slides = [
        ("数据闭环架构设计", [
            "研究对象：纸质收据/票据的文本行检测与识别。",
            "目标：用人工确认的标注推动模型迭代，并以同预算随机选样作对照。",
            "边界：Label Studio 经公开 API 交互；只有提交后的人工结果进入训练数据。",
            "评估：锁定测试集 60 张只用于评估，不参与训练和选样。",
        ], architecture),
        ("数据闭环架构设计", [
            "单轮行为：候选图推理 → 选样 → Label Studio 预标注 → 人工修正并提交。",
            "导出 JSON 和逐图计时经校验后构建 DS 数据快照，再训练模型并评估。",
            "模型绑定数据版本、训练配置 SHA-256、代码版本指纹。",
            "准入后更新部署版本；在线反馈可进入后续待标注队列。",
            "本实验选样使用模型低置信度近似；未把候选池推理称作线上用户反馈。",
        ], dataflow),
        ("冷启动与智能预标注", [
            "数据源：公开 SROIE/ICDAR 2019 收据图像；人工重跑 R1 选冷启动清单前 10 张。",
            "R1：4 张纯手工标注，6 张检查并修正模型预标注。",
            "R1 实测均值：纯手工 554.8 秒/张；预标注校正 147.8 秒/张。",
            "仅 4/6 张的小样本描述性对比，不外推为固定节省比例。",
            "R2/R3 每批 10 张均由人工核对；错误预标注会删除、补框或修正。",
        ], None),
        ("数据资产化与迭代积累", [
            "主线 DS-human-v1/v2/v3 累计 10/20/30 张，框数 478/908/1237。",
            "随机组共用相同 R1，之后每轮随机新增 10 张，最终也累计 30 张。",
            "清单记录样本 ID、图像哈希、来源、困难类型、标注框数和测试集哈希。",
            "导出标注、人工计时、预标注快照和模型复现信息分别留档。",
        ], None),
        ("数据资产化与迭代积累", [
            "复现契约：数据集版本 + 训练配置 SHA-256 + 代码版本指纹。",
            "M-human-v3 绑定 DS-human-v3；权重哈希与训练参数记录于 reproduce.json。",
            "共享的预标注、训练、评估和选样组件仍保留，是人工流程的实际依赖。",
            "旧全自动轮次的历史版本与结果不纳入本次实验结论。",
        ], None),
        ("模型进化与归因分析", [
            f"R1：10 张，mAP@0.5 {f(metric(main_r1, 'map50'))}，文本行准确率 {f(metric(main_r1, 'text_acc_line'))}，{metric(main_r1, 'latency_ms'):.2f} ms。",
            f"R2：20 张，mAP@0.5 {f(metric(main_r2, 'map50'))}（+{f(main_r2['increment']['d_map50'])}），文本行准确率 {f(metric(main_r2, 'text_acc_line'))}。",
            f"R3：30 张，mAP@0.5 {f(metric(main_r3, 'map50'))}（+{f(main_r3['increment']['d_map50'])}），文本行准确率 {f(metric(main_r3, 'text_acc_line'))}。",
            "检测 mAP 提升，但文本行准确率下降；不能将检测提升说成 OCR 同步改善。",
        ], chart),
        ("模型进化与归因分析", [
            f"同预算比较（累计 30 张）：主线 mAP@0.5 {f(attribution['main_final_map50'])}；随机组 {f(attribution['control_final_map50'])}。",
            f"主线终轮差值 +{f(attribution['strategy_gain'])}；R2 时主线 {f(metric(main_r2, 'map50'))}，随机组 {f(metric(control_r2, 'map50'))}。",
            "两组共享 10 张 R1 起始数据，R2/R3 各新增 10 张，训练配置相同。",
            "结果支持本次小样本实验中低置信度选样优于随机补样；不外推为普遍因果规律。",
        ], chart),
        ("模型进化与归因分析", [
            "主线 mAP@0.5 增量：R1→R2 +0.0975，R2→R3 +0.0113。",
            f"随机组：R2 mAP@0.5 {f(metric(control_r2, 'map50'))}，R3 {f(metric(control_r3, 'map50'))}。",
            "边际变化并非每轮单调；样本量较小，结论应结合数据划分理解。",
            "所有指标来自同一锁定测试集评估账本。",
        ], None),
        ("在线服务与反馈回流", [
            "Flask 演示服务提供识别、模型版本查询、部署切换和回滚接口。",
            "预测快照与用户错误反馈可形成待处理队列；重复错例按样本/模型版本合并。",
            "本轮候选数据来自公开训练候选池；没有宣称采集了真实线上用户反馈。",
            "系统能力演示与本次人工实验测量分开汇报。",
        ], None),
        ("在线服务与反馈回流", [
            f"M-human-v3：{metric(main_r3, 'model_size_mb'):.3f} MB，账本时延 {metric(main_r3, 'latency_ms'):.2f} ms。",
            "ONNX FP16 文件约 5.108 MB；本机 CPU 实测较慢，主要体现跨框架/体积选择。",
            "INT8 产物约 2.874 MB，但本机运行时缺少 ConvInteger 实现，未报告精度与时延。",
            "结论：人工校正、版本资产化、三轮训练和同预算随机对照均已完成。",
        ], None),
    ]

    import win32com.client as win32

    shutil.copyfile(template, OUTPUT)
    app = win32.Dispatch("PowerPoint.Application")
    presentation = app.Presentations.Open(OUTPUT, WithWindow=False)
    try:
        for shape in presentation.Slides(1).Shapes:
            if shape.HasTextFrame and shape.TextFrame.HasText:
                text = shape.TextFrame.TextRange.Text.strip()
                if text == "标题":
                    shape.TextFrame.TextRange.Text = "数据闭环驱动的模型进化系统"
                if "2026年12月20日" in text:
                    shape.TextFrame.TextRange.Text = text.replace(
                        "2026年12月20日", "2026年12月28日"
                    )
        layout = presentation.Slides(2).CustomLayout
        presentation.Slides(2).Delete()
        index = 2
        for title, bullets, image_path in slides:
            slide = presentation.Slides.AddSlide(index, layout)
            index += 1
            title_box = slide.Shapes.AddTextbox(1, 40, 24, 640, 42)
            title_range = title_box.TextFrame.TextRange
            title_range.Text = title
            title_range.Font.Name = "微软雅黑"
            title_range.Font.Size = 24
            title_range.Font.Bold = True
            title_range.Font.Color.RGB = 46 + 91 * 256 + 154 * 65536

            body = slide.Shapes.AddTextbox(
                1, 42, 78, 316 if image_path else 640, 300
            )
            body.TextFrame.WordWrap = True
            body.TextFrame.AutoSize = 1
            body.TextFrame.TextRange.Text = "\r".join(
                "▸ " + item for item in bullets
            )
            body.TextFrame.TextRange.Font.Name = "微软雅黑"
            body.TextFrame.TextRange.Font.Size = 13 if image_path else 15
            body.TextFrame.TextRange.Font.Color.RGB = 31 + 41 * 256 + 55 * 65536
            if image_path and os.path.isfile(image_path):
                height = 320 * 615 / 1520 if image_path == architecture else 240
                slide.Shapes.AddPicture(
                    os.path.abspath(image_path), False, True, 370, 100, 320, height
                )
        presentation.Save()
        print(f"Generated {OUTPUT}; slides={presentation.Slides.Count}")
    finally:
        presentation.Close()
        app.Quit()


if __name__ == "__main__":
    build()

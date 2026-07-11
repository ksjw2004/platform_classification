from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Flowable,
    KeepTogether,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output" / "pdf"
PDF_PATH = OUT_DIR / "platform_classification_learning_guide.pdf"


def register_fonts() -> tuple[str, str]:
    candidates = [
        Path(r"C:\Windows\Fonts\NotoSansTC-VF.ttf"),
        Path(r"C:\Windows\Fonts\NotoSansHK-VF.ttf"),
        Path(r"C:\Windows\Fonts\msjh.ttc"),
        Path(r"C:\Windows\Fonts\mingliu.ttc"),
    ]
    for font_path in candidates:
        if font_path.exists():
            pdfmetrics.registerFont(TTFont("CJKFont", str(font_path)))
            return "CJKFont", "CJKFont"
    return "Helvetica", "Helvetica-Bold"


FONT, BOLD_FONT = register_fonts()


class Rule(Flowable):
    def __init__(self, color=colors.HexColor("#D7DEE8"), width=0.8):
        super().__init__()
        self.color = color
        self.width = width

    def draw(self):
        self.canv.setStrokeColor(self.color)
        self.canv.setLineWidth(self.width)
        self.canv.line(0, 0, self.width_available, 0)

    def wrap(self, avail_width, avail_height):
        self.width_available = avail_width
        return avail_width, 0.25 * cm


def make_styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "Title",
            parent=base["Title"],
            fontName=BOLD_FONT,
            fontSize=26,
            leading=34,
            textColor=colors.HexColor("#18324A"),
            alignment=TA_CENTER,
            spaceAfter=14,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle",
            parent=base["Normal"],
            fontName=FONT,
            fontSize=11,
            leading=18,
            textColor=colors.HexColor("#4A5D6D"),
            alignment=TA_CENTER,
            spaceAfter=24,
        ),
        "h1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontName=BOLD_FONT,
            fontSize=18,
            leading=24,
            textColor=colors.HexColor("#18324A"),
            spaceBefore=8,
            spaceAfter=10,
        ),
        "h2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontName=BOLD_FONT,
            fontSize=13,
            leading=18,
            textColor=colors.HexColor("#275271"),
            spaceBefore=8,
            spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["BodyText"],
            fontName=FONT,
            fontSize=10.3,
            leading=16,
            textColor=colors.HexColor("#23313D"),
            spaceAfter=7,
        ),
        "small": ParagraphStyle(
            "Small",
            parent=base["BodyText"],
            fontName=FONT,
            fontSize=8.8,
            leading=13,
            textColor=colors.HexColor("#596A78"),
            spaceAfter=5,
        ),
        "code": ParagraphStyle(
            "Code",
            parent=base["Code"],
            fontName=FONT,
            fontSize=8.4,
            leading=11.5,
            textColor=colors.HexColor("#132333"),
            backColor=colors.HexColor("#F2F5F8"),
            borderPadding=6,
            leftIndent=3,
            rightIndent=3,
            spaceBefore=4,
            spaceAfter=8,
        ),
        "bullet": ParagraphStyle(
            "Bullet",
            parent=base["BodyText"],
            fontName=FONT,
            fontSize=9.8,
            leading=15,
            textColor=colors.HexColor("#23313D"),
            leftIndent=10,
        ),
    }


S = make_styles()


def p(text: str, style: str = "body"):
    return Paragraph(text, S[style])


def code(text: str):
    escaped = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return Paragraph(escaped.replace("\n", "<br/>"), S["code"])


def bullets(items: list[str]):
    return ListFlowable(
        [ListItem(p(item, "bullet"), leftIndent=12) for item in items],
        bulletType="bullet",
        start="circle",
        leftIndent=15,
        bulletFontName=FONT,
        bulletFontSize=8,
    )


def stage(title, goal, project_refs, concept, example, practice):
    story = [p(title, "h1"), Rule()]
    story.append(p(f"<b>學習目標：</b>{goal}"))
    story.append(p("<b>在專案中看哪裡：</b>"))
    story.append(bullets(project_refs))
    story.append(p("<b>核心觀念：</b>"))
    story.extend([p(x) for x in concept])
    if example:
        story.append(p("<b>簡單例子：</b>"))
        story.append(code(example))
    story.append(p("<b>新手練習：</b>"))
    story.append(bullets(practice))
    story.append(Spacer(1, 0.25 * cm))
    return KeepTogether(story)


def header_footer(canvas, doc):
    canvas.saveState()
    width, height = A4
    canvas.setFont(FONT, 8)
    canvas.setFillColor(colors.HexColor("#6C7A86"))
    canvas.drawString(1.8 * cm, 1.15 * cm, "Military Platform Classification - Learning Guide")
    canvas.drawRightString(width - 1.8 * cm, 1.15 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        rightMargin=1.8 * cm,
        leftMargin=1.8 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.7 * cm,
        title="Platform Classification Learning Guide",
        author="Codex",
    )

    story = []
    story.append(Spacer(1, 1.6 * cm))
    story.append(p("載台分類專案新手學習 PDF", "title"))
    story.append(
        p(
            "從資料標籤、切分資料、Tokenization、XLM-RoBERTa、分類頭、Softmax、Top-K、評估指標到離線推論，一步一步理解這個專案如何判斷載台類別。",
            "subtitle",
        )
    )

    overview = [
        ["階段", "主題", "你會學到"],
        ["1", "監督式學習與標籤", "模型如何從「題目 + 正確答案」學習"],
        ["2", "訓練集 / 驗證集", "為什麼要保留資料檢查模型"],
        ["3", "Tokenization", "文字如何轉成模型能吃的數字"],
        ["4", "XLM-RoBERTa", "Transformer 如何抽取文字特徵"],
        ["5", "Sequence Classification", "如何把一段文字分到 27 類"],
        ["6", "Softmax 與信心分數", "模型分數如何變成百分比"],
        ["7", "Top-K 候選", "為什麼要看前幾名答案"],
        ["8", "評估與 Early Stopping", "如何判斷模型有沒有學好"],
        ["9", "離線推論流程", "訓練後如何在本機直接預測"],
    ]
    table = Table(overview, colWidths=[1.2 * cm, 4.4 * cm, 10.2 * cm])
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), FONT),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E7EEF5")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#18324A")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C9D4DF")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.6),
                ("LEADING", (0, 0), (-1, -1), 12),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(table)
    story.append(PageBreak())

    stages = [
        (
            "階段 1 - 監督式學習與標籤",
            "理解模型不是自己憑空知道載台類別，而是從已標好的範例學會對應關係。",
            [
                "src/data/training_data.py: CATEGORIES 定義 27 種類別。",
                "src/data/training_data.py: TRAINING_DATA_BY_CATEGORY 放每一類的名稱、代號、別名。",
                "src/data/training_data.py: get_training_data() 把文字資料轉成 (text, label_id)。",
            ],
            [
                "監督式學習就像考古題訓練。每筆資料都包含輸入文字與正確答案，模型反覆看很多例子後，學會把相似的輸入分到正確類別。",
                "這個專案的輸入不是圖片或雷達訊號，而是載台名稱或型號，例如 MQ-9B、F-35、M1A2。",
            ],
            '("MQ-9B", 4)      # 4 代表 UAV\n("F-35", 0)       # 0 代表 Fighter Aircraft\n("M1A2", 17)      # 17 代表 Main Battle Tank',
            [
                "打開 CATEGORIES，先記住 3 到 5 個你熟悉的類別。",
                "找出 MQ-9B、F-35、M1A2 分別被放在哪個類別。",
                "試著新增一筆你熟悉的載台名稱，並思考它應該放在哪一類。",
            ],
        ),
        (
            "階段 2 - 訓練集與驗證集",
            "理解為什麼資料不能全部拿去訓練，必須留下部分資料檢查模型。",
            [
                "src/model/train.py: prepare_dataset() 負責準備資料。",
                "src/model/train.py: train_test_split(..., test_size=0.15, stratify=labels)。",
            ],
            [
                "訓練集用來讓模型學習，驗證集用來檢查模型面對沒有直接訓練過的資料時是否仍能答對。",
                "test_size=0.15 代表 15% 的資料留作驗證。stratify=labels 代表每個類別都按比例切分，避免某些類別在驗證集消失。",
            ],
            "總資料 4000 筆\n訓練集約 3400 筆\n驗證集約 600 筆",
            [
                "想像如果只用訓練資料評分，模型可能只是背答案，這叫 overfitting。",
                "找出程式中的 random_state=42，理解它讓每次切分結果固定。",
            ],
        ),
        (
            "階段 3 - Tokenization",
            "理解文字必須先變成數字，模型才能處理。",
            [
                "src/model/train.py: AutoTokenizer.from_pretrained(MODEL_NAME)。",
                "src/model/train.py: tokenize_dataset()。",
                "src/model/predict.py: classify() 中的 self.tokenizer(...)。",
            ],
            [
                "神經網路只能計算數字，不能直接吃字串。Tokenizer 會把文字切成 token，再轉成 token id。",
                "這個專案使用 XLM-RoBERTa tokenizer，適合英文代號、中文名稱與混合文字。max_length=64 表示每筆輸入最多保留 64 個 token。",
            ],
            '"MQ-9B" -> tokenizer -> input_ids, attention_mask\npadding="max_length"\ntruncation=True\nmax_length=64',
            [
                "試著想想為什麼軍事載台名稱通常 max_length=64 就夠用。",
                "比較 F-35、F-35 Lightning II、洛馬 F-35，思考 tokenizer 看到的是不同文字但可能有相近語意。",
            ],
        ),
        (
            "階段 4 - XLM-RoBERTa 與 Transformer",
            "先用直覺理解 Transformer：它是讀文字、抓重點、產生特徵的模型。",
            [
                "src/model/train.py: MODEL_NAME = \"xlm-roberta-base\"。",
                "pyproject.toml: transformers、torch、sentencepiece 是相關依賴。",
            ],
            [
                "XLM-RoBERTa 是預訓練語言模型。它已經先在大量多語言文字上學過基本語言模式，這個專案再用載台資料微調它。",
                "Self-Attention 的直覺是：模型會判斷輸入裡哪些 token 對分類最重要。例如 F-35 Lightning II 中，F-35 可能比 II 更關鍵。",
            ],
            "輸入文字 -> Tokenizer -> XLM-RoBERTa -> 文字特徵向量",
            [
                "暫時把 XLM-RoBERTa 當成「會讀文字的特徵抽取器」。",
                "觀察不同類別的名稱規律，例如 F、J、Su 常出現在戰鬥機，MQ/RQ 常出現在無人機。",
            ],
        ),
        (
            "階段 5 - Sequence Classification",
            "理解這個專案做的是整段文字分類，而不是文字生成。",
            [
                "src/model/train.py: AutoModelForSequenceClassification.from_pretrained(...)。",
                "src/model/train.py: num_labels=NUM_LABELS。",
                "src/data/training_data.py: NUM_LABELS = len(CATEGORIES)。",
            ],
            [
                "Sequence Classification 的意思是：輸入一整段文字，輸出一個類別。這裡的「一段文字」通常只是很短的載台名稱。",
                "模型最後會有分類頭，輸出 27 個分數，每個分數對應一個類別。",
            ],
            '"MQ-9B" -> [27 個類別分數]\nFighter Aircraft: -1.2\nUAV: 5.7\nMain Battle Tank: -2.0',
            [
                "找出 CATEGORIES 的 27 個類別，理解模型輸出維度為什麼是 27。",
                "思考如果新增第 28 類，需要修改哪些資料與重新訓練什麼。",
            ],
        ),
        (
            "階段 6 - Softmax 與信心分數",
            "理解模型原始分數如何轉成百分比信心。",
            [
                "src/model/predict.py: outputs.logits 是模型原始輸出。",
                "src/model/predict.py: torch.softmax(outputs.logits, dim=-1)。",
            ],
            [
                "Logits 是模型的原始分數，還不能直接當百分比。Softmax 會把一串分數轉成 0 到 1 之間的機率，而且所有類別加總為 1。",
                "confidence 是最高機率乘以 100 後得到的百分比，但它代表模型信心，不等於絕對真實機率。",
            ],
            "logits:  [-1.0, 0.2, 4.8]\nsoftmax: [0.003, 0.010, 0.987]\nconfidence: 98.7%",
            [
                "記住：高 confidence 不保證一定對，尤其輸入資料不在訓練分布內時。",
                "試著輸入模糊名稱，觀察 top_k 的信心是否比較分散。",
            ],
        ),
        (
            "階段 7 - Top-K 候選答案",
            "理解為什麼除了第一名，也要看模型認為可能的其他類別。",
            [
                "src/model/predict.py: torch.topk(probs, min(top_k, len(probs)))。",
                "src/model/predict.py: classify(text, top_k=3)。",
            ],
            [
                "Top-K 會列出前 K 個最可能的類別。這對除錯很有幫助，因為你可以看到模型是否在相近類別之間猶豫。",
                "例如某些雷達、C4ISR、電戰系統名稱可能容易混淆，Top-K 能讓你看見混淆方向。",
            ],
            '輸入: "MQ-9B"\n1. UAV 99.2%\n2. C4ISR System 0.4%\n3. Fighter Aircraft 0.2%',
            [
                "把 top_k 從 3 改成 5，觀察輸出變化。",
                "若第一名與第二名分數接近，記錄這筆輸入，之後可補訓練資料改善。",
            ],
        ),
        (
            "階段 8 - 評估指標與 Early Stopping",
            "理解如何知道模型有沒有學好，以及何時該停止訓練。",
            [
                "src/model/train.py: compute_metrics() 計算 accuracy 與 macro F1。",
                "src/model/train.py: classification_report(...)。",
                "src/model/train.py: EarlyStoppingCallback(...)。",
                "main.py: cmd_evaluate() 載入模型並重新評估。",
            ],
            [
                "Accuracy 是整體答對率。Macro F1 會平均看每一類的表現，對多類別問題更公平，避免大類別掩蓋小類別問題。",
                "Early Stopping 會在驗證指標連續幾輪沒有進步時停止訓練，避免模型繼續背訓練資料。",
            ],
            "Accuracy = 答對筆數 / 總筆數\nMacro F1 = 每個類別的 F1 平均",
            [
                "訓練後執行 python main.py evaluate，閱讀 classification report。",
                "特別觀察哪些類別 precision 或 recall 比較低，那些就是優先補資料的地方。",
            ],
        ),
        (
            "階段 9 - 離線推論流程",
            "理解訓練完成後，如何不用重新訓練就能分類新輸入。",
            [
                "src/model/train.py: trainer.save_model(SAVED_MODEL_DIR)。",
                "src/model/train.py: tokenizer.save_pretrained(SAVED_MODEL_DIR)。",
                "src/model/train.py: 儲存 categories.json。",
                "src/model/predict.py: PlatformClassifier 載入 saved_model。",
                "main.py: cmd_predict() 呼叫 classifier.classify(name)。",
            ],
            [
                "訓練是一件昂貴的事，但推論很快。訓練完成後，模型、tokenizer、類別對照表都存在 saved_model，之後 predict 只要載入這些檔案。",
                "這也是 README 提到的離線部署基礎：沒有網路時，只要環境和 saved_model 都在，就能在本機推論。",
            ],
            'python main.py train\npython main.py predict "MQ-9B"\npython main.py interactive',
            [
                "確認 saved_model 內是否有模型檔、tokenizer 檔與 categories.json。",
                "用 predict 測 5 個你熟悉的載台，記錄 prediction、confidence、top candidates。",
            ],
        ),
    ]

    for item in stages:
        story.append(stage(*item))
        story.append(PageBreak())

    story.append(p("總複習 - 一條完整資料流", "h1"))
    story.append(Rule())
    story.append(
        code(
            "載台名稱\n"
            "  -> Tokenizer 轉成 input_ids / attention_mask\n"
            "  -> XLM-RoBERTa 抽取文字特徵\n"
            "  -> Classification Head 輸出 27 類 logits\n"
            "  -> Softmax 轉成機率\n"
            "  -> Top-K 取最可能的候選\n"
            "  -> 回傳 prediction / confidence / top_k"
        )
    )
    story.append(p("建議學習順序", "h2"))
    story.append(
        bullets(
            [
                "先看懂 training_data.py，因為資料品質決定模型上限。",
                "再看 train.py，理解資料如何被切分、tokenize、送進 Trainer。",
                "接著看 predict.py，理解實際推論時如何載入模型並轉成結果。",
                "最後再深入 Transformer，不必一開始就硬啃所有數學細節。",
            ]
        )
    )
    story.append(p("小專題建議", "h2"))
    story.append(
        bullets(
            [
                "做一份錯誤案例表：輸入、正確類別、模型預測、confidence、備註。",
                "針對容易混淆的類別補 20 到 50 筆訓練資料，再重新訓練比較 F1。",
                "把 interactive mode 當成測試工具，邊輸入邊觀察 top_k。",
            ]
        )
    )

    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
    return PDF_PATH


if __name__ == "__main__":
    print(build_pdf())

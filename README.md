# 軍事載台分類系統 (Military Platform Classification)

這是一個基於自然語言處理 (NLP) 與深度學習的 AI 分類系統，專門用於將各式軍事載台的名稱、型號、北約代號或俗稱（例如：「F-35」、「殲-20」、「MQ-9B」、「基隆級」等）自動分類至對應的 27 種軍事類別中（如戰鬥機、主力戰車、潛艦、防空飛彈等）。

本系統特別考量了**封閉網路/無網路環境的離線部署需求**，訓練完成後可輕鬆打包轉移至任何無網路的電腦上進行邊緣運算 (Edge Inference)。

---

## 🧠 模型與核心原理

### 採用模型：XLM-RoBERTa-base
本專案採用由 Facebook AI (Meta) 開發的 **XLM-RoBERTa-base** 作為基礎預訓練模型，並針對我們的分類任務進行微調 (Fine-tuning)。

### 為什麼選擇 XLM-RoBERTa？
軍事載台名稱具有高度的**多語言與符號混合性**。例如：
* 包含英文字母與數字的組合：`F/A-18E/F`、`S-400`
* 包含繁簡體中文俗稱：`經國號`、`歼-20威龙`、`阿帕契`
* 混合語言：`F-16V戰鬥機`

XLM-RoBERTa 是一個基於 100 種語言進行預訓練的多語言語言模型，它擁有極強的跨語言與特殊字元理解能力，能夠精準捕捉這類短文本的字義與結構特徵，表現遠優於傳統的規則比對 (Regex) 或僅支援單一語言的模型。

### 運作原理 (Sequence Classification)
1. **文本標記化 (Tokenization)：** 系統會將輸入的名稱（如 "MQ-9B"）透過 SentencePiece 演算法切分成模型能理解的 Token 序列。
2. **特徵提取 (Feature Extraction)：** 透過 Transformer 架構的自注意力機制 (Self-Attention)，模型會分析這些 Token 之間的上下文關聯。
3. **分類輸出 (Classification Head)：** 提取出的隱藏層特徵會被送入一個全連接層，計算出該名稱屬於 27 個預定義類別的機率分佈，並回傳信心分數最高 (Confidence Score) 的類別。

---

## 📊 資料集 (Dataset)

內建的資料集 (`src/data/training_data.py`) 涵蓋了超過 **2,700 筆** 精心標註的軍事載台資料，包含：
* **美國、中國、台灣、俄羅斯、北約各國**的主力裝備。
* 冷戰時期經典武裝至現代最新型號（如 T-55 到 M1A2T）。
* 同一裝備的多種稱呼（官方型號、北約代號、中文俗稱、製造商名稱）。
* 總共分為 **27 大類別**（包含 Fighter Aircraft, Helicopter, Main Battle Tank, Submarine, C4ISR 等）。

---

## 🚀 系統需求與安裝

### 系統環境
* Python >= 3.13
* 建議具備 NVIDIA GPU 以加速訓練（預測時純 CPU 亦可順利運行）

### 安裝依賴套件
本專案支援標準的 `pip` 或更快的 `uv` 工具進行安裝：
```bash
pip install -r requirements.txt
```
*(主要依賴：`torch`, `transformers`, `datasets`, `scikit-learn`)*

---

## 💻 使用指南 (CLI 指令)

系統的所有功能都透過 `main.py` 統一管理：

### 1. 模型訓練 (Training)
```bash
python main.py train
```
*將自動讀取資料集、進行分詞、切割訓練/驗證集，並開始微調 XLM-RoBERTa。訓練完畢後，模型與設定檔會儲存於 `./saved_model` 資料夾中。*

### 2. 單次預測 (Prediction)
```bash
python main.py predict "MQ-9B"
# 輸出: UAV (無人機) | 信心度: 99.8%

python main.py predict "殲-20"
# 輸出: Fighter Aircraft (戰鬥機) | 信心度: 99.5%
```

### 3. 互動模式 (Interactive Mode)
```bash
python main.py interactive
```
*啟動一個持續執行的終端機提示字元，可以快速連續輸入不同的載台名稱進行測試。*

### 4. 模型評估 (Evaluation)
```bash
python main.py evaluate
```
*使用驗證集對已訓練的模型進行評估，輸出混淆矩陣與詳細的 Classification Report (Precision, Recall, F1-Score)。*

### 5. 資料集統計 (Dataset Statistics)
```bash
python main.py stats
```
*視覺化列出目前各類別的資料筆數。*

## 📓 Jupyter Notebooks 示範

本專案於 `notebooks/` 資料夾中提供了兩個互動式 Notebook，供您進行視覺化操作與開發測試：

1. [predict_demo.ipynb](file:///d:/Projects/platform_classification/notebooks/predict_demo.ipynb):
   提供一個簡單的互動式預測介面，您可以直接修改型號名稱並點擊執行，快速測試模型的分類效果。
2. [train_and_evaluate.ipynb](file:///d:/Projects/platform_classification/notebooks/train_and_evaluate.ipynb):
   提供完整的模型訓練、超參數調整與效能評估 (Confusion Matrix & Classification Report) 的視覺化工作流。

---

## 🔒 離線部署指南 (Offline Deployment)

對於無法連上網際網路的機敏環境（如軍網或企業內網），請遵循以下步驟進行無痛轉移：

1. **在本機 (有網路的電腦) 準備檔案：**
   - 確保已執行過 `python main.py train` 並產生了 `saved_model/` 資料夾。
   - 下載離線安裝包：`pip download -r requirements.txt -d wheels/`
2. **打包檔案：**
   - 將整個專案資料夾打包成 ZIP。（**重要：**請刪除 `.venv/` 與 `__pycache__/`，但必須保留 `saved_model/` 與 `wheels/`）。
3. **在離線電腦上還原：**
   - 解壓縮專案。
   - 建立虛擬環境：`python -m venv .venv` 並啟動它。
   - 執行離線安裝：`pip install --no-index --find-links=wheels/ -r requirements.txt`
4. **大功告成：** 模型與依賴套件已安裝完畢，可直接使用 `python main.py predict` 進行預測！

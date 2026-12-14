# 🎨 互動式影像處理與頻域實驗室 (Image Processing Studio)

這是一個基於 **Streamlit** 建構的互動式影像處理網頁應用程式，將多階段空間域與頻域影像演算法整合至直覺的視覺化操作介面中，支援即時參數調整與各階段處理結果下載。

---

## ✨ 核心功能與處理管線

本系統採用三階段串聯式影像處理管線（Pipeline），所有參數調整皆會即時反映於上方的四欄對照畫布中：

1. **STEP 1：色彩、光影與 YUV 空間調整**
   * **基礎曝光與對比**：即時調整影像亮度（Brightness）與對比度（Contrast）。
   * **RGB 三原色通道**：獨立微調紅（R）、綠（G）、藍（B）通道偏移量。
   * **YUV 色彩空間**：轉換至 BT.601 YUV 空間，獨立控制明度（Y）與色度（U / V）。
2. **STEP 2：空間域卷積濾波 (Kernel Convolution)**
   * 內建多種常用濾波器模板：**均值模糊 (3×3)**、**高斯模糊 (5×5)**、**銳化 (Sharpen)**、**邊緣檢測 (Laplacian)** 與 **浮雕效果 (Emboss)**。
   * 支援切換 `3×3`、`5×5`、`7×7` 自訂卷積核維度，並可直接編輯每個矩陣格子的權重數值與啟用「自動正規化」。
3. **STEP 3：頻域 8×8 DCT 與二維 Arnold 座標置亂**
   * **8×8 分塊離散餘弦轉換 (DCT / IDCT)**：支援檢視對數頻譜圖（Log Spectrum）或逆轉換還原影像。
   * **Arnold 貓臉座標置亂 (Arnold Cat Map)**：可自訂正方形縮放尺寸 $N$（`128` / `256` / `512`）、變換參數 $k$ 與迭代次數 $r$，打散 DCT 頻域係數排列：
     $$\begin{bmatrix} x' \\ y' \end{bmatrix} = \begin{bmatrix} 1 & 1 \\ k & k+1 \end{bmatrix}^r \begin{bmatrix} x \\ y \end{bmatrix} \pmod N$$

---

## 📁 專案檔案結構

```text
image-processing-studio/
├── image_processing_web.py   # Streamlit 網頁版主程式
├── requirements.txt          # 雲端部署套件相依清單
└── README.md                 # 專案說明文件
```

---

## 🚀 本機執行教學（使用 `uv` 虛擬環境）

### 1. 環境準備
請確認電腦已安裝 Python 3.9+ 與 [`uv`](https://docs.astral.sh/uv/) 套件管理工具。

### 2. 建立虛擬環境並安裝套件
在專案根目錄開啟終端機，執行以下指令：

```bash
# 初始化專案並建立 .venv 虛擬環境
uv init
uv venv

# 安裝網頁應用與影像處理所需套件
uv add streamlit opencv-python-headless numpy pillow
```

### 3. 啟動網頁應用程式
```bash
uv run streamlit run app.py
```
啟動成功後，終端機將顯示本地網址（預設為 `http://localhost:8501`），瀏覽器會自動開啟操作介面。

---

## ☁️ 部署至 Streamlit Community Cloud

若希望將此網頁公開分享給其他人使用，可免費部署至 Streamlit 官方雲端平台：

1. 將 `app.py`、`requirements.txt` 與 `README.md` 上傳至您的 **GitHub Repository**。
2. 前往 [Streamlit Community Cloud](https://share.streamlit.io/) 並使用 GitHub 帳號登入。
3. 點擊 **「Create app」**，選擇對應的 Repository 與 Branch。
4. 在 **Main file path** 欄位填入 `app.py`，點擊 **「Deploy!」** 即可完成上線。
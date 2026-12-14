"""
================================================================================
互動式多階段影像處理與頻域置亂實驗室 (Streamlit Web App 版本)
================================================================================
本程式將原始 Colab 腳本重構為可在瀏覽器執行的 Streamlit 網頁應用程式，
並透過分區卡片、徽章標題與分頁控制台，讓使用者一眼找到所需功能。

本機啟動指令：
  streamlit run app.py
  (若使用 uv 虛擬環境：uv run streamlit run app.py)
================================================================================
"""

import io
import cv2
import numpy as np
import streamlit as st
from PIL import Image

# ==============================================================================
# 1. 頁面全域設定與視覺美化樣式 (Page Config & Custom CSS)
# ==============================================================================
st.set_page_config(
    page_title="互動式影像處理與頻域實驗室",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* 頂部漸層標題橫幅 */
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #334155 100%);
        color: #ffffff;
        padding: 1.25rem 1.6rem;
        border-radius: 12px;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.12);
    }
    .hero-banner h1 {
        font-size: 1.55rem;
        font-weight: 700;
        margin: 0 0 0.4rem 0;
        color: #ffffff;
    }
    .hero-banner p {
        font-size: 0.92rem;
        color: #cbd5e1;
        margin: 0;
    }
    /* 功能區色彩徽章標籤 */
    .step-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 6px;
        font-size: 0.8rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 8px;
        letter-spacing: 0.3px;
    }
    /* 預覽圖片圓角與邊框 */
    div[data-testid="stImage"] img {
        border-radius: 8px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.05);
    }
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# 2. 常數與預設濾波器模板 (Constants & Preset Kernels)
# ==============================================================================
MAX_IMAGE_DIM = 600  # 限制最大邊長以保持即時互動流暢度

PRESET_KERNELS = {
    "無 (原樣輸出)": np.array([
        [0, 0, 0],
        [0, 1, 0],
        [0, 0, 0]
    ], dtype=np.float32),

    "均值模糊 (3x3 Box Blur)": np.ones((3, 3), dtype=np.float32) / 9.0,

    "高斯模糊 (5x5 Gaussian)": np.array([
        [1,  4,  6,  4, 1],
        [4, 16, 24, 16, 4],
        [6, 24, 36, 24, 6],
        [4, 16, 24, 16, 4],
        [1,  4,  6,  4, 1]
    ], dtype=np.float32) / 256.0,

    "銳化 (Sharpen)": np.array([
        [ 0, -1,  0],
        [-1,  5, -1],
        [ 0, -1,  0]
    ], dtype=np.float32),

    "邊緣檢測 (Laplacian)": np.array([
        [-1, -1, -1],
        [-1,  8, -1],
        [-1, -1, -1]
    ], dtype=np.float32),

    "浮雕效果 (Emboss)": np.array([
        [-2, -1, 0],
        [-1,  1, 1],
        [ 0,  1, 2]
    ], dtype=np.float32),

    "自訂矩陣 (Custom)": None
}


# ==============================================================================
# 3. 核心影像處理演算法 (Cached Core Algorithms)
# ==============================================================================
@st.cache_data
def create_sample_image(width=400, height=300):
    """建立內建漸層與幾何圖形測試圖"""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :, 0] = np.linspace(0, 255, width)             # R
    img[:, :, 1] = np.linspace(0, 255, height)[:, None]   # G
    img[:, :, 2] = 128                                    # B
    cv2.rectangle(img, (80, 60), (200, 180), (255, 255, 255), -1)
    cv2.circle(img, (280, 180), 60, (20, 40, 220), -1)
    return img


@st.cache_data
def load_and_resize_image(file_bytes, max_dim=MAX_IMAGE_DIM):
    """讀取上傳圖片並等比例縮放至適合網頁互動的尺寸"""
    if file_bytes is None:
        return create_sample_image()
    pil_img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    img_rgb = np.array(pil_img)
    h, w, _ = img_rgb.shape
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img_rgb = cv2.resize(img_rgb, (int(w * scale), int(h * scale)))
    return img_rgb


def block_dct2(gray_img):
    """對灰階圖進行 8x8 分塊 DCT (自動裁切至 8 的倍數)"""
    h, w = gray_img.shape
    h8, w8 = (h // 8) * 8, (w // 8) * 8
    img_f = gray_img[:h8, :w8].astype(np.float32)
    dct_blocks = np.zeros_like(img_f)
    for i in range(0, h8, 8):
        for j in range(0, w8, 8):
            dct_blocks[i:i+8, j:j+8] = cv2.dct(img_f[i:i+8, j:j+8])
    return dct_blocks


def block_idct2(dct_blocks):
    """對 8x8 DCT 係數矩陣進行逆轉換 (IDCT) 還原為灰階圖"""
    h8, w8 = dct_blocks.shape
    rec_img = np.zeros_like(dct_blocks, dtype=np.float32)
    for i in range(0, h8, 8):
        for j in range(0, w8, 8):
            rec_img[i:i+8, j:j+8] = cv2.idct(dct_blocks[i:i+8, j:j+8])
    return np.clip(rec_img, 0, 255).astype(np.uint8)


def arnold_scramble(matrix, k, r):
    """
    依據二維 Arnold 貓臉映射公式進行座標置亂：
    [x_p; y_p] = T_k^r [x; y] mod N, 其中 T_k = [[1, 1], [k, k+1]]
    """
    if r == 0:
        return matrix.copy()
    N = matrix.shape[0]
    assert matrix.shape[0] == matrix.shape[1], "Arnold 變換必須使用正方形矩陣"

    y, x = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')

    T = np.array([[1, 1], [k, k + 1]], dtype=np.int64)
    Tr = np.eye(2, dtype=np.int64)
    for _ in range(r):
        Tr = (Tr @ T) % N

    xp = (Tr[0, 0] * x + Tr[0, 1] * y) % N
    yp = (Tr[1, 0] * x + Tr[1, 1] * y) % N

    scrambled = np.zeros_like(matrix)
    scrambled[yp, xp] = matrix[y, x]
    return scrambled


def array_to_png_bytes(img_array):
    """將 NumPy 影像陣列轉換為可供下載的 PNG 位元組"""
    pil_img = Image.fromarray(img_array)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


# ==============================================================================
# 4. 狀態管理與一鍵重設機制 (Session State Management)
# ==============================================================================
DEFAULT_PARAMS = {
    "brightness": 0,
    "contrast": 1.0,
    "r_shift": 0,
    "g_shift": 0,
    "b_shift": 0,
    "y_shift": 0,
    "u_shift": 0,
    "v_shift": 0,
    "preset_name": "無 (原樣輸出)",
    "ksize": 3,
    "normalize": False,
    "dct_enable": True,
    "do_idct": True,
    "do_scramble": False,
    "arnold_n": 128,
    "arnold_k": 1,
    "arnold_r": 1,
}

for key, val in DEFAULT_PARAMS.items():
    if key not in st.session_state:
        st.session_state[key] = val


def reset_all_params():
    """一鍵將所有滑桿、選項與 Kernel 矩陣恢復初始值"""
    for key, val in DEFAULT_PARAMS.items():
        st.session_state[key] = val
    for k in list(st.session_state.keys()):
        if k.startswith("kcell_"):
            del st.session_state[k]


def on_preset_changed():
    """切換濾波器模板時，自動同步矩陣維度與格子數值"""
    preset = st.session_state["preset_name"]
    mat = PRESET_KERNELS[preset]
    if mat is not None:
        size = mat.shape[0]
        st.session_state["ksize"] = size
        st.session_state["normalize"] = False
        for r in range(size):
            for c in range(size):
                st.session_state[f"kcell_{size}_{r}_{c}"] = float(np.round(mat[r, c], 4))


def on_ksize_changed():
    """手動更改矩陣大小時，自動切換為自訂矩陣模式"""
    st.session_state["preset_name"] = "自訂矩陣 (Custom)"


# ==============================================================================
# 5. 網頁版面排版與互動控制元件 (Web UI Layout)
# ==============================================================================
st.markdown("""
<div class="hero-banner">
    <h1>🎨 互動式影像處理與頻域實驗室 (Image Processing Studio)</h1>
    <p>處理管線：<b>① 色彩 / YUV 調整</b> ➔ <b>② 空間域 Kernel 濾波</b> ➔ <b>③ 灰階 8×8 DCT 轉換與 Arnold 座標置亂</b></p>
</div>
""", unsafe_allow_html=True)

# --- 左側邊欄：圖片上傳與全域重設 ---
with st.sidebar:
    st.header("📁 1. 圖片上傳")
    uploaded_file = st.file_uploader(
        "選擇本機圖片 (PNG / JPG / BMP)",
        type=["png", "jpg", "jpeg", "bmp", "webp"],
        help="若未上傳圖片，系統將預設載入幾何漸層測試圖。"
    )

    file_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
    img_rgb = load_and_resize_image(file_bytes)
    st.caption(f"目前工作影像尺寸：`{img_rgb.shape[1]} × {img_rgb.shape[0]} px`")

    st.divider()
    st.header("⚙️ 2. 系統控制")
    st.button("🔄 一鍵重設所有參數", on_click=reset_all_params, use_container_width=True, type="primary")
    st.info("💡 調整下方各分頁的滑桿或矩陣數值時，上方四階段對照圖會即時同步更新。")


# --- 下方功能分頁控制台（清楚分類三大功能模組） ---
tab_color, tab_kernel, tab_dct = st.tabs([
    "🌈 STEP 1：色彩、光影與 YUV 調整",
    "🔲 STEP 2：空間域卷積濾波 (Kernel)",
    "🔐 STEP 3：頻域 8×8 DCT 與 Arnold 置亂"
])

with tab_color:
    col_exp, col_rgb, col_yuv = st.columns(3)
    with col_exp:
        st.markdown('<span class="step-badge" style="background:#2563eb;">1A. 基礎曝光與對比</span>', unsafe_allow_html=True)
        brightness = st.slider("亮度 (Brightness)", -150, 150, key="brightness")
        contrast = st.slider("對比度 (Contrast)", 0.1, 3.0, step=0.05, key="contrast")

    with col_rgb:
        st.markdown('<span class="step-badge" style="background:#dc2626;">1B. RGB 三原色通道</span>', unsafe_allow_html=True)
        r_shift = st.slider("R 紅色通道", -150, 150, key="r_shift")
        g_shift = st.slider("G 綠色通道", -150, 150, key="g_shift")
        b_shift = st.slider("B 藍色通道", -150, 150, key="b_shift")

    with col_yuv:
        st.markdown('<span class="step-badge" style="background:#0891b2;">1C. YUV 色彩空間</span>', unsafe_allow_html=True)
        y_shift = st.slider("Y 明度 (Luma)", -150, 150, key="y_shift")
        u_shift = st.slider("U 色度 (藍-黃)", -100, 100, key="u_shift")
        v_shift = st.slider("V 色度 (紅-青)", -100, 100, key="v_shift")

with tab_kernel:
    k_left, k_right = st.columns([1, 1.45])
    with k_left:
        st.markdown('<span class="step-badge" style="background:#7c3aed;">2A. 濾波器模板與維度</span>', unsafe_allow_html=True)
        preset_name = st.selectbox(
            "選擇通用濾波模板",
            options=list(PRESET_KERNELS.keys()),
            key="preset_name",
            on_change=on_preset_changed
        )
        ksize = st.radio(
            "矩陣大小 (Kernel Size)",
            options=[3, 5, 7],
            format_func=lambda x: f"{x} × {x}",
            horizontal=True,
            key="ksize",
            on_change=on_ksize_changed
        )
        normalize_kernel = st.checkbox(
            "自動正規化 (當矩陣總和 > 0 時自動除以總和)",
            key="normalize"
        )

    with k_right:
        st.markdown('<span class="step-badge" style="background:#6d28d9;">2B. 卷積核權重矩陣 (修改數值後按 Enter 即時套用)</span>', unsafe_allow_html=True)
        preset_mat = PRESET_KERNELS[preset_name]
        center = ksize // 2
        kernel = np.zeros((ksize, ksize), dtype=np.float32)

        for r in range(ksize):
            cols = st.columns(ksize)
            for c in range(ksize):
                cell_key = f"kcell_{ksize}_{r}_{c}"
                if cell_key not in st.session_state:
                    if preset_mat is not None and r < preset_mat.shape[0] and c < preset_mat.shape[1]:
                        st.session_state[cell_key] = float(np.round(preset_mat[r, c], 4))
                    else:
                        st.session_state[cell_key] = 1.0 if (r == center and c == center) else 0.0

                val = cols[c].number_input(
                    f"({r},{c})",
                    step=0.1,
                    format="%.3f",
                    key=cell_key,
                    label_visibility="collapsed"
                )
                kernel[r, c] = val

        if normalize_kernel and np.sum(kernel) > 0:
            kernel = kernel / np.sum(kernel)

with tab_dct:
    d_left, d_right = st.columns(2)
    with d_left:
        st.markdown('<span class="step-badge" style="background:#059669;">3A. 8×8 DCT / IDCT 頻域設定</span>', unsafe_allow_html=True)
        dct_enable = st.checkbox("啟用第 4 張圖：黑白 8×8 DCT 頻域面板", key="dct_enable")
        do_idct = st.checkbox(
            "執行 IDCT 還原影像 (取消勾選則顯示 DCT 對數頻譜圖)",
            key="do_idct",
            disabled=not dct_enable
        )

    with d_right:
        st.markdown('<span class="step-badge" style="background:#047857;">3B. 二維 Arnold 座標置亂</span>', unsafe_allow_html=True)
        do_scramble = st.checkbox("打散 DCT 係數 (Arnold 貓臉置亂)", key="do_scramble", disabled=not dct_enable)
        arnold_n = st.selectbox(
            "打散正方形尺寸 N",
            options=[128, 256, 512],
            format_func=lambda n: f"{n} × {n}" + (" (公式預設)" if n == 128 else ""),
            key="arnold_n",
            disabled=not (dct_enable and do_scramble)
        )
        arnold_k = st.slider("參數 k", 1, 20, key="arnold_k", disabled=not (dct_enable and do_scramble))
        arnold_r = st.slider("次數 r", 0, 50, key="arnold_r", disabled=not (dct_enable and do_scramble))


# ==============================================================================
# 6. 執行即時影像處理管線 (Processing Pipeline)
# ==============================================================================
# [階段 1] 色彩與亮度調整
img_color = img_rgb.astype(np.float32)
img_color = img_color * contrast + brightness
img_color[:, :, 0] += r_shift
img_color[:, :, 1] += g_shift
img_color[:, :, 2] += b_shift
img_color = np.clip(img_color, 0, 255).astype(np.uint8)

if y_shift != 0 or u_shift != 0 or v_shift != 0:
    img_yuv = cv2.cvtColor(img_color, cv2.COLOR_RGB2YUV).astype(np.float32)
    img_yuv[:, :, 0] += y_shift
    img_yuv[:, :, 1] += u_shift
    img_yuv[:, :, 2] += v_shift
    img_yuv = np.clip(img_yuv, 0, 255).astype(np.uint8)
    img_color = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2RGB)

# [階段 2] 空間域卷積濾波
img_filtered = cv2.filter2D(src=img_color, ddepth=-1, kernel=kernel)

# [階段 3] 黑白 8x8 DCT / Arnold 置亂 / IDCT
dct_display = None
dct_title = ""
dct_caption = ""

if dct_enable:
    gray = cv2.cvtColor(img_filtered, cv2.COLOR_RGB2GRAY)
    gray_proc = cv2.resize(gray, (arnold_n, arnold_n)) if do_scramble else gray
    dct_coeff = block_dct2(gray_proc)

    if do_scramble:
        dct_coeff = arnold_scramble(dct_coeff, k=arnold_k, r=arnold_r)

    if do_idct:
        dct_display = block_idct2(dct_coeff)
        dct_title = "4. 灰階 8×8 IDCT 還原圖"
    else:
        log_spec = np.log1p(np.abs(dct_coeff))
        max_val = np.max(log_spec)
        dct_display = ((log_spec / max_val) * 255).astype(np.uint8) if max_val > 0 else log_spec.astype(np.uint8)
        dct_title = "4. 8×8 DCT 對數頻譜圖"

    dct_caption = f"Arnold 置亂: N={arnold_n}, k={arnold_k}, r={arnold_r}" if do_scramble else "未打散 (原始頻域順序)"


# ==============================================================================
# 7. 頂部四階段處理結果並排展示區 (Visual Comparison Grid)
# ==============================================================================
st.subheader("🖼️ 即時處理結果對照")
num_cols = 4 if dct_enable else 3
display_cols = st.columns(num_cols)

with display_cols[0]:
    st.markdown("**1. 原始輸入影像**")
    st.image(img_rgb, use_container_width=True)
    st.caption(f"尺寸: {img_rgb.shape[1]} × {img_rgb.shape[0]} px")

with display_cols[1]:
    st.markdown("**2. 色彩與光影調整**")
    st.image(img_color, use_container_width=True)
    st.caption(f"亮度: {brightness:+d} | 對比: {contrast:.2f}x")
    st.download_button(
        "⬇️ 下載階段 2 結果",
        data=array_to_png_bytes(img_color),
        file_name="step2_color_adjusted.png",
        mime="image/png",
        use_container_width=True
    )

with display_cols[2]:
    st.markdown(f"**3. 空間域濾波 ({ksize}×{ksize})**")
    st.image(img_filtered, use_container_width=True)
    st.caption(f"模板: {preset_name.split(' ')[0]}")
    st.download_button(
        "⬇️ 下載階段 3 結果",
        data=array_to_png_bytes(img_filtered),
        file_name="step3_kernel_filtered.png",
        mime="image/png",
        use_container_width=True
    )

if dct_enable and dct_display is not None:
    with display_cols[3]:
        st.markdown(f"**{dct_title}**")
        st.image(dct_display, use_container_width=True)
        st.caption(dct_caption)
        st.download_button(
            "⬇️ 下載階段 4 結果",
            data=array_to_png_bytes(dct_display),
            file_name="step4_dct_output.png",
            mime="image/png",
            use_container_width=True
        )
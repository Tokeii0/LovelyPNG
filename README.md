<p align="center">
  <img src="crates/lovely-png-app/assets/logo.png" alt="LovelyPNG Logo" width="144" />
</p>

<h1 align="center">LovelyPNG</h1>

<p align="center">
  <strong>纯 Rust + GPUI 打造的现代 PNG 可视化积木工坊、智能修复器与隐写深度分析桌面工具</strong><br />
  <em>A native Rust + GPUI desktop studio for visual PNG chunk manipulation, 9-engine repair, and interactive steganography analysis.</em>
</p>

<p align="center">
  <a href="https://github.com/Tokeii0/LovelyPNG/releases">
    <img src="https://img.shields.io/github/v/release/Tokeii0/LovelyPNG?include_prereleases&style=flat-square&color=f472b6" alt="Releases" />
  </a>
  <img src="https://img.shields.io/badge/Rust-2021-orange?style=flat-square&logo=rust" alt="Rust" />
  <img src="https://img.shields.io/badge/UI-GPUI%200.2-6366f1?style=flat-square" alt="GPUI" />
  <img src="https://img.shields.io/badge/Platform-Windows%20x64-0078d4?style=flat-square&logo=windows" alt="Windows" />
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-22c55e?style=flat-square" alt="MIT License" />
  </a>
</p>

---

## 核心特性 / Highlights

- **可视化数据块积木与实时拖拽预览**
  - 将 PNG 内部 Chunk 拆解为直观的可拖拽积木，支持**安全顺序吸附**与**自由实验模式**切换
  - 支持**眼图标一键静音**单个数据块并实时对比画布效果、内置**预设效果积木**与**跨标签页拖放**
- **9 引擎 PNG 智能修复与画布边缘实时拖拽对齐**
  - 集成 **IHDR CRC 宽高爆破**、**IDAT 流精确反推**、**截断文件挽救**、**Apple CgBI 还原**、**CRC 侧信道保护** 等 9 大修复引擎
  - 首创主画布 **60fps 实时边缘拖拽对齐**，直接拖动图像边界即可直观校正错位宽高
- **统一「深度搜索」与图片内隐写可视化教学**
  - 一站式隐写与结构探查：像素位平面区域高亮、扫描方向箭头指示、**真实像素 8 位二进制还原演示**
  - 提供 **PNG 结构定位条**、**内嵌隐藏图一键直出**，以及 **APNG 帧偏移散点图与闪现帧检出**
- **AI 生成图片识别与多格式支持**
  - 支持 **C2PA / 国标 AIGC / Alpha 隐写（Stealth）** 及主流 AI 绘图工具（SD、ComfyUI、NovelAI、Midjourney 等）元数据与水印深度识别
  - 内置**本地按需下载 ONNX 模型**推理引擎，零捆绑膨胀，支持离线 AI 生成图像视觉判别与多模型预设切换
  - 除 PNG/APNG 外，支持 **JPG / WebP / BMP / GIF / TIFF** 等主流图像格式导入与智能分析
- **图像相似度对比工作台**
  - 集成 **SSIM / pHash / dHash / PSNR / 颜色直方图** 等多维图像相似度指标与综合评估
  - 提供 **A/B 同步缩放平移画布**与差异对比视图，直观检视微弱像素改动与压缩失真
- **零外部依赖工具箱**
  - 纯 Rust 实现的**无损体积压缩**、**隐私元数据与 AI 生成信息一键清理**、**调色板实验室**、**APNG 动图帧级编辑**
- **内置设置与自动更新检查**
  - 支持亮/暗色主题切换、中英文界面与 **GitHub Releases 自动检查更新**，新版本直达下载

---

## 快速下载 / Download

前往 [GitHub Releases](https://github.com/Tokeii0/LovelyPNG/releases) 下载最新单文件可执行程序（`LovelyPNG-v*-windows-x64.exe`），双击即用，无需安装任何运行时依赖。

---

## 本地构建 / Build from Source

确保已安装 [Rust 工具链](https://rustup.rs/)（stable）以及 Windows MSVC 构建工具，然后执行：

```powershell
# 运行 Release 版本
cargo run -p lovely-png-app --release

# 运行全部单元测试
cargo test --workspace
```

### 工程结构

| Crate | 说明 |
| --- | --- |
| `crates/lovely-png-core` | 零外部二进制依赖的 PNG / APNG 解析、9 引擎修复、无损压缩、隐私清理、AI 生成识别、图像相似度计算与隐写深度分析核心库 |
| `crates/lovely-png-app` | 基于 GPUI 0.2 的原生 GPU 加速桌面端界面、自定义嵌入 SVG 图标套件与交互式画布 |

---

## 开源协议 / License

本项目基于 [MIT License](LICENSE) 开源。

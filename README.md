<p align="center">
  <img src="crates/lovely-png-app/assets/logo.png" alt="LovelyPNG Logo" width="144" />
</p>

<h1 align="center">LovelyPNG</h1>

<p align="center">
  <strong>纯 Rust + GPUI 打造的现代图像真伪取证溯源、PNG 可视化积木工坊、智能修复与隐写深度分析桌面工具</strong><br />
  <em>A native Rust + GPUI desktop studio for 8-pillar image authenticity forensics &amp; provenance, visual PNG chunk manipulation, 9-engine repair, and interactive steganography analysis.</em>
</p>

<p align="center">
  <a href="https://github.com/Tokeii0/LovelyPNG/releases">
    <img src="https://img.shields.io/github/v/release/Tokeii0/LovelyPNG?include_prereleases&style=flat-square&color=f472b6" alt="Releases" />
  </a>
  <img src="https://img.shields.io/badge/Latest-v0.0.5-ec4899?style=flat-square" alt="v0.0.5" />
  <img src="https://img.shields.io/badge/Rust-2021-orange?style=flat-square&logo=rust" alt="Rust" />
  <img src="https://img.shields.io/badge/UI-GPUI%200.2-6366f1?style=flat-square" alt="GPUI" />
  <img src="https://img.shields.io/badge/Platform-Windows%20x64-0078d4?style=flat-square&logo=windows" alt="Windows" />
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-22c55e?style=flat-square" alt="MIT License" />
  </a>
</p>

---

## 核心特性 / Highlights

- **v0.0.5 人脸感知 + 局部瓦片 + 多模型集成深度伪造取证引擎（Balanced Face-Aware Multi-Model Ensemble Forensics）**
  - **YuNet 227 KB 自动人脸定位与局部对比**：内置超轻量 OpenCV **YuNet (227 KB, MIT)** 人脸检测，自动截取 **1.55× 融合边界人脸裁剪框**并与背景局部瓦片进行 **局部-背景差值对比（Local-vs-Background Contrast）**，精准定位局部换脸与局部重绘区域
  - **7 大本地 ONNX 预设矩阵与一键推荐包**：零主程序膨胀按需加载 `onnxruntime.dll`，新增 **Frontier 2026 FLUX.2 (FP16 · 41.8 MB, MIT)**（专克 FLUX.2 / Seedream / MJ7 与抗压缩）与 **AI / Deepfake / Real 三分类 (INT8 · 83.3 MB, Apache-2.0)**，配合原有 **Deepfake Detector v2 (INT8)**、**CommunityForensics CVPR25**、**AI Image Detect Distilled (INT8)**、**SMOGY (INT8)** 与自定义模型组成 7 预设矩阵，支持**一键下载推荐组合包**与**多模型集成共识判定**
  - **第 7 路画布热图 + 7 芯片浮动 HUD + 宽幅对比表**：新增主画布第 7 路取证叠层 **神经人脸/局部热图 (`NeuralLocal`)** 与 **7 芯片浮动 HUD**；宽幅真伪取证弹窗新增 **7 列逐模型对比表**，并将多模型共识与局部热图完整集成至离线 **HTML5 / JSON** 取证报告导出
  - **Copy-Move / ELA / 块网格误报消除**：引入 **2D 结构张量门控**、**原图分辨率 ZNCC 与高通微纹理校验**、**抗周期性规则晶格护栏**及**校准后的矛盾严重度分级**，大幅消除真实建筑/织物/屏幕照片上的像素取证误报
- **八大支柱「真伪取证与溯源工作台」（8-Pillar Image Authenticity Forensics & Provenance Studio）**
  - **22 格式魔数伪装与多态尾附检测**：精准校验文件扩展名与真实魔数（22 种主流格式），捕获隐藏尾附数据、Polyglot 拼接与容器结构异常
  - **深度元数据与编码器指纹**：全量解析 **EXIF / GPS / IFD1 内嵌缩略图**、**XMP 编辑历史（`stEvt`）**、**IPTC 8BIM**，以及 **JPEG DQT 量化表**与 **PNG 编码指纹**
  - **纯 Rust 离线 C2PA 内容凭证核验**：无外部依赖解析 **C2PA JUMBF + CBOR** 声明链，离线校验 `c2pa.hash.data` 字节完整性并还原签名者与操作断言
  - **多维像素篡改取证**：内置 **ELA（误差级别分析）**、**JPEG 8×8 块网格偏移**、**Copy-Move 克隆复制区检测**、**EXIF IFD1 缩略图差异比对**与 **神经人脸/局部热图**
  - **跨源时间线与传播链推断**：交叉汇聚文件时间、EXIF/XMP/PNG 时间戳与量化压缩痕迹，推断编辑工具链与社媒二次转发压缩历史
  - **9 规则交叉验证矛盾引擎**：自动发现时间倒流、缩略图与主图不符、软件声明与编码器指纹冲突、C2PA 哈希破坏等 9 类高危取证矛盾
  - **可视化溯源链路图（Provenance Chain Graph）**：在宽幅工作台中以节点图直观呈现“拍摄/生成 → 编辑软件 → 传播重压 → 异常篡改”完整证据链
  - **独立单文件 HTML5 / JSON 取证报告导出**：一键生成可离线归档与分享的交互式 HTML5 完整报告及机器可读 JSON 数据
- **AI 生成元数据识别与多格式支持**
  - 支持 **C2PA / 国标 AIGC / Alpha 隐写（Stealth）** 及主流 AI 绘图工具（SD、ComfyUI、NovelAI、Midjourney 等）元数据与水印深度识别
  - 除 PNG/APNG 外，支持 **JPG / WebP / BMP / GIF / TIFF** 等主流图像格式导入与智能分析
- **可视化数据块积木与实时拖拽预览**
  - 将 PNG 内部 Chunk 拆解为直观的可拖拽积木，支持**安全顺序吸附**与**自由实验模式**切换
  - 支持**眼图标一键静音**单个数据块并实时对比画布效果、内置**预设效果积木**与**跨标签页拖放**
- **9 引擎 PNG 智能修复与画布边缘实时拖拽对齐**
  - 集成 **IHDR CRC 宽高爆破**、**IDAT 流精确反推**、**截断文件挽救**、**Apple CgBI 还原**、**CRC 侧信道保护** 等 9 大修复引擎
  - 首创主画布 **60fps 实时边缘拖拽对齐**，直接拖动图像边界即可直观校正错位宽高
- **统一「深度搜索」与图片内隐写可视化教学**
  - 一站式隐写与结构探查：像素位平面区域高亮、扫描方向箭头指示、**真实像素 8 位二进制还原演示**
  - 提供 **PNG 结构定位条**、**内嵌隐藏图一键直出**，以及 **APNG 帧偏移散点图与闪现帧检出**
- **图像相似度对比工作台**
  - 集成 **SSIM / pHash / dHash / PSNR / 颜色直方图** 等多维图像相似度指标与综合评估
  - 提供 **A/B 同步缩放平移画布**与差异对比视图，直观检视微弱像素改动与压缩失真
- **零外部依赖工具箱**
  - 纯 Rust 实现的**无损体积压缩**、**隐私元数据与 AI 生成信息一键清理**、**调色板实验室**、**APNG 动图帧级编辑**
- **内置设置与自动更新检查**
  - 支持亮/暗色主题切换、中英文界面与 **GitHub Releases 自动检查更新**，新版本直达下载

---

## 快速下载 / Download

前往 [GitHub Releases](https://github.com/Tokeii0/LovelyPNG/releases) 下载最新单文件可执行程序（`LovelyPNG-v0.0.5-windows-x64.exe`），双击即用，无需安装任何运行时依赖。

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
| `crates/lovely-png-core` | 零外部二进制依赖的 PNG / APNG 解析、9 引擎修复、8 支柱图像真伪取证与离线 C2PA 校验、无损压缩、隐私清理、AI 生成识别、图像相似度计算与隐写深度分析核心库 |
| `crates/lovely-png-app` | 基于 GPUI 0.2 的原生 GPU 加速桌面端界面、真伪取证溯源宽幅工作台、按需本地 ONNX 推理、自定义嵌入 SVG 图标套件与交互式画布 |

---

## 开源协议 / License

本项目基于 [MIT License](LICENSE) 开源。

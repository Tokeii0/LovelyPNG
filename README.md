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
  <img src="https://img.shields.io/badge/Build-v0.0.6-ec4899?style=flat-square" alt="v0.0.6" />
  <img src="https://img.shields.io/badge/Rust-2021-orange?style=flat-square&logo=rust" alt="Rust" />
  <img src="https://img.shields.io/badge/UI-GPUI%200.2-6366f1?style=flat-square" alt="GPUI" />
  <img src="https://img.shields.io/badge/Platform-Windows%20x64-0078d4?style=flat-square&logo=windows" alt="Windows" />
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-22c55e?style=flat-square" alt="MIT License" />
  </a>
</p>

---

## 核心特性 / Highlights

- **v0.0.6 AI 复核工具**支持框选检测、截图内容识别、多模型共识热图、局部重绘复核、分数稳定性测试、批量鉴定与图片关系、本机反馈和样本校准。[查看使用说明](#ai-复核工具)
- **人脸感知 + 局部瓦片 + 多模型集成深度伪造取证引擎（Balanced Face-Aware Multi-Model Ensemble Forensics）**
  - **YuNet 人脸定位与局部对比**使用 OpenCV **YuNet (227 KB, MIT)** 定位人脸，按 **1.55×** 裁切后与背景图块对比，标出值得进一步检查的区域。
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

## 如何看 AI 检测结果

先看总报告的来源记录，再看各模型的原始分数。模型训练目标不同，单个模型给出 99% 的分数并不意味着图片有 99% 的概率由 AI 生成。

- **全图判断**需要至少两个适用模型给出高分，且高分模型过半、加权分数达标。推荐组合用 Frontier 和 CommunityForensics 交叉检查全图，YuNet 定位人脸，Deepfake v2 复核人脸区域。已有旧组合时，点击「下载推荐组合」即可补齐缺少的模型。
- **局部提示**需要至少两个模型在同一张脸或同一图块上给出高分，且各自的背景分数较低。热图也会显示未经其他模型支持的峰值，方便人工核对。
- **无法判断**表示缺少足够证据。单模型高分、模型意见相左、截屏线索、相机信息或低色数图像都可能出现这一结果。截图可能含有生成内容，相机信息也可能随转存保留。文件中明确的生成标记仍会单独报告。

### AI 复核工具

打开图片，在「专家模式 → 真伪取证与溯源」进入完整工作台，点击「AI 复核工具」。第一次使用模型时，在「AI 模型」下载运行库和推荐组合。下载完成后可以离线分析。所有测试只处理副本。

| 入口 | 用法 |
| --- | --- |
| 判定依据 | 阅读简明结论、支持与反向线索。点击「多模型复核」后对照各模型的整图原始分。 |
| 框选与截图 | 截图布局分析最多推荐三个嵌入图片的候选区域，点击可复测。也可拖出矩形或调整四角，对比整图和裁切后的分数。选区改变构图和采样，分差只能作为线索。 |
| 共识与重绘 → 多模型共识热图 | 选择至少两个通用模型，点击「开始扫描」。逐格模糊后，红色表示多个模型降分，橙色表示仅一个降分，蓝色表示方向分歧。点击格子查看各模型的变化。 |
| 共识与重绘 → 局部重绘复核 | 同一次扫描可切换两种视图。对比同一格及其 1.5 倍范围、所有格的中位数和整图，寻找多个模型共同提示的局部异常。 |
| 稳定性 | 对照原图、75% 缩放、JPEG 质量 80、水平翻转、轻微模糊和保留中心 90% 宽高的分数。视图数发生变化时，采样方式也会影响结果。 |
| 批量与关系 | 也可从首页打开「批量鉴定与图片关系」。选择多张图或文件夹，查看生成标记、截图线索和单模型筛查分。没有可用模型时仍能比对文件。 |
| 批量与关系 → 图片关系图 | 对比文件和解码帧的 SHA-256，以及 pHash、dHash 和颜色分布，查找重复、疑似缩放或重新编码的图片。可导出 JSON。 |
| 反馈与校准 | 标为「相机实拍」「非 AI 截图」「AI 生成」或「编辑 / 混合」，可更正或删除。启用本地阈值后，在「判定依据」查看辅助筛查结果。 |

**局部复核的边界**　共识扫描要求图片宽高都至少 128 像素。每个模型独立测 4 × 4 格。重绘提示要求本格至少 80 分、扩大范围至少 65 分、所有格的中位数不超过 35 分、全图低于 65 分。局部使用单视图，部分模型只查看区域中心。压缩、文字、裁切边缘也可能导致高分，热图无法直接证明重绘或确定编辑边界。

**批量检查的范围**　每次最多 1,024 张，单文件不超过 128 MiB，只读所选文件夹首层，动图只比较一个解码帧。每张图最多关联前面最相似的一张，连线无法确认原图、作者或传播顺序。导出的 JSON 包含文件名、指纹、筛查结果和关系，分享前请检查内容。

**本机校准**　样本按解码像素指纹去重，按内置模型、推理后端选项及多裁切设置分别统计。每组至少需要 5 张 AI 和 5 张非 AI 样本，编辑或混合图不参与计算。按类别留出约两成验证，误报和漏检都没有增加才可手动启用。少量样本的结果只能反映这组图片。更改相关样本后需要重新验证。本地阈值只影响辅助提示，不会改写取证报告或训练模型。Windows 默认记录在 `%LOCALAPPDATA%\LovelyPNG\calibration-v1.json`，包含像素指纹、标签、模型分数和启用的阈值，不写入原图或文件路径。

### 哪些区域影响了 AI 分数？

进入「真伪取证 → AI 模型」，点击「哪些区域影响了 AI 分数？」。也可以打开完整取证工作台的「AI 分数影响图」。首次使用需要先下载 ONNX 运行库和至少一个模型。

程序会先给原图打分，再把图片副本分成最多 4 × 4 格。每次只模糊一格，使用同一模型、推理后端和裁切设置重新计算全图分数。整个过程最多需要 17 次全图推理，按需运行，可以中途停止。

- **橙色**表示模糊后分数下降。右侧列出降分最多的三个区域，点击缩略图可以定位。**蓝色**表示模糊后分数上升。显示变化不足 1 分的区域保持透明。
- 点击任意格子，对照局部细节和模糊后的样子。两边的分数都针对整张图片。点击「查看原图」隐藏标注，或切换模型比较同一区域。
- 当模型分数接近上限、多个区域共同影响分数，或模型没有使用某个边缘区域时，单格模糊可能几乎没有效果。模糊本身也会改变图片特征，不能凭高亮认定该处由 AI 生成。影响图只解释当前模型的反应，不参与多模型投票，不修改原图或报告。

### Windows x64 推理加速

进入「专家模式 → 真伪取证与溯源 → AI 模型 → 推理后端」。首次使用时先下载基础 ONNX 运行库和模型，再选择需要的 GPU 后端并点击下载。程序会记住选择。推理在本机完成，图片不会上传。

- **自动**为默认选项。Frontier、CommunityForensics 和自定义模型依次尝试已安装的 CUDA、DirectML 和 CPU。内置四个 INT8 模型默认走 CPU，避免频繁切换模型时的加载开销。YuNet 人脸定位始终走 CPU。
- **CUDA** 适合配备 CUDA 12 和 cuDNN 9 的 NVIDIA 设备。下载的 [ONNX Runtime CUDA 包](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime.Gpu.Windows/1.24.4) 约 164 MB，不含驱动、CUDA 或 cuDNN。
- **DirectML** 可用于支持 DirectX 12 的 NVIDIA、AMD 和 Intel 设备。[ONNX Runtime DirectML 包](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime.DirectML/1.24.4) 约 12 MB。连续用同一个 INT8 模型检测多张图时，可以试试该选项。
- **CPU** 使用原有的基础运行库，方便复核分数。不同后端可能产生轻微数值差异。

GPU 运行库下载后会校验 SHA-256，并存放在 `%APPDATA%\LovelyPNG\models\providers\1.24.4`。模型名前的标签显示本次使用的后端。看到 `[GPU → CPU]` 表示 GPU 不可用或执行失败，本次已用 CPU 重试。

## 快速下载 / Download

已发布的单文件可执行程序可以从 [GitHub Releases](https://github.com/Tokeii0/LovelyPNG/releases) 下载。当前源码版本为 v0.0.6，可按下方步骤在本机构建。

---

## 本地构建 / Build from Source

确保已安装 [Rust 工具链](https://rustup.rs/)（stable）以及 Windows MSVC 构建工具，然后执行：

```powershell
# 运行 Release 版本
cargo run -p lovely-png-app --release

# 运行全部单元测试
cargo test --workspace
```

### 用本地样图复核模型分数

在程序中缓存 ONNX 推理引擎和模型后，可以用下面的可选测试对比同一模型在单独检测和联合复核中的全图分数。测试只读取本地文件，同时打印联合复核的结果。

```powershell
$env:LOVELY_TEST_IMAGES = 'D:\samples\photo.jpg;D:\samples\screenshot.png'
cargo test --locked --release -p lovely-png-app offline_fixture_comparison -- --ignored --nocapture
```

已安装 GPU 运行库时，沿用上面的 `LOVELY_TEST_IMAGES`，运行以下命令比较各后端。每个模型记录首轮用时、后续三次的中位数以及相对 CPU 的分数差，另测整组联合复核用时。测试结束前会中止测试专用的 GPU 子进程，验证 CPU 回退。

```powershell
cargo build --locked --release -p lovely-png-app
$env:LOVELY_TEST_APP = (Resolve-Path -LiteralPath 'target/release/lovely-png-app.exe').Path
cargo test --locked --release -p lovely-png-app offline_gpu_comparison -- --ignored --nocapture
```

可以用同一组图片验证影响图的基准分数与正常检测是否一致。设置 `LOVELY_TEST_APP` 后会使用自动后端，未设置时使用 CPU。

```powershell
cargo test --locked --release -p lovely-png-app offline_region_impact -- --ignored --nocapture
```

安装推荐组合后，使用相同环境变量和宽高均不小于 128 像素的图片，验证稳定性、共识热图与局部复核。批量样图测试另行运行。

```powershell
cargo test --locked --release -p lovely-png-app offline_review_suite -- --ignored --nocapture
cargo test --locked --release -p lovely-png-app offline_batch_scan -- --ignored --nocapture
```

### 工程结构

| Crate | 说明 |
| --- | --- |
| `crates/lovely-png-core` | 零外部二进制依赖的 PNG / APNG 解析、9 引擎修复、8 支柱图像真伪取证与离线 C2PA 校验、无损压缩、隐私清理、AI 生成识别、图像相似度计算与隐写深度分析核心库 |
| `crates/lovely-png-app` | 基于 GPUI 0.2 的原生 GPU 加速桌面端界面、真伪取证溯源宽幅工作台、按需本地 ONNX 推理、自定义嵌入 SVG 图标套件与交互式画布 |

---

## 开源协议 / License

本项目基于 [MIT License](LICENSE) 开源。

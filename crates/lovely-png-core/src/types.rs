use serde::{Deserialize, Serialize};
use std::fmt;
use thiserror::Error;

/// Standard 8-byte PNG file signature (`89 50 4E 47 0D 0A 1A 0A`).
pub const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Unique, stable identifier per chunk instance for UI keys, selection, and drag-and-drop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ChunkId(pub u64);

impl fmt::Display for ChunkId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "#{}", self.0)
    }
}

/// High-level functional grouping for PNG chunks, used for visual color-coding and filtering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ChunkCategory {
    Critical,
    Color,
    Transparency,
    Metadata,
    Animation,
    Physical,
    Private,
    Unknown,
}

impl ChunkCategory {
    pub fn label_zh(self) -> &'static str {
        match self {
            ChunkCategory::Critical => "核心必要块",
            ChunkCategory::Color => "色彩与伽马",
            ChunkCategory::Transparency => "透明与背景",
            ChunkCategory::Metadata => "文本与元数据",
            ChunkCategory::Animation => "APNG 动画",
            ChunkCategory::Physical => "物理与时间",
            ChunkCategory::Private => "私有扩展块",
            ChunkCategory::Unknown => "未知数据块",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            ChunkCategory::Critical => "Critical",
            ChunkCategory::Color => "Color",
            ChunkCategory::Transparency => "Transparency",
            ChunkCategory::Metadata => "Metadata",
            ChunkCategory::Animation => "Animation",
            ChunkCategory::Physical => "Physical",
            ChunkCategory::Private => "Private",
            ChunkCategory::Unknown => "Unknown",
        }
    }
}

/// 4-byte PNG chunk type code (e.g. `IHDR`, `IDAT`, `tEXt`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ChunkType(pub [u8; 4]);

impl ChunkType {
    pub const IHDR: Self = Self(*b"IHDR");
    pub const PLTE: Self = Self(*b"PLTE");
    pub const IDAT: Self = Self(*b"IDAT");
    pub const IEND: Self = Self(*b"IEND");

    pub const TRNS: Self = Self(*b"tRNS");
    pub const GAMA: Self = Self(*b"gAMA");
    pub const CHRM: Self = Self(*b"cHRM");
    pub const SRGB: Self = Self(*b"sRGB");
    pub const ICCP: Self = Self(*b"iCCP");
    pub const CICP: Self = Self(*b"cICP");
    pub const MDCV: Self = Self(*b"mDCV");
    pub const CLLI: Self = Self(*b"cLLI");
    pub const SBIT: Self = Self(*b"sBIT");
    pub const BKGD: Self = Self(*b"bKGD");
    pub const HIST: Self = Self(*b"hIST");
    pub const PHYS: Self = Self(*b"pHYs");
    pub const SPLT: Self = Self(*b"sPLT");
    pub const TIME: Self = Self(*b"tIME");

    pub const TEXT: Self = Self(*b"tEXt");
    pub const ZTXT: Self = Self(*b"zTXt");
    pub const ITXT: Self = Self(*b"iTXt");
    pub const EXIF: Self = Self(*b"eXIf");

    pub const ACTL: Self = Self(*b"acTL");
    pub const FCTL: Self = Self(*b"fcTL");
    pub const FDAT: Self = Self(*b"fdAT");

    // Common private / third-party chunks
    pub const CGBI: Self = Self(*b"CgBI");
    pub const IDOT: Self = Self(*b"iDOT");
    pub const VPAG: Self = Self(*b"vpAg");
    pub const OFFS: Self = Self(*b"oFFs");
    pub const PCAL: Self = Self(*b"pCAL");
    pub const SCAL: Self = Self(*b"sCAL");
    pub const PRVW: Self = Self(*b"prVW");

    pub const fn new(bytes: [u8; 4]) -> Self {
        Self(bytes)
    }

    /// Parses a 4-byte ASCII string into a `ChunkType`.
    pub fn from_str_exact(s: &str) -> Option<Self> {
        let b = s.as_bytes();
        if b.len() == 4 {
            Some(Self([b[0], b[1], b[2], b[3]]))
        } else {
            None
        }
    }

    /// Raw 4-byte chunk code.
    pub const fn as_bytes(&self) -> &[u8; 4] {
        &self.0
    }

    /// Returns the chunk code as a `&str` if it is valid UTF-8 printable ASCII,
    /// otherwise `"????"` so callers can safely match without panicking.
    pub fn as_str(&self) -> &str {
        if self.0.iter().all(|b| b.is_ascii_graphic()) {
            std::str::from_utf8(&self.0).unwrap_or("????")
        } else {
            "????"
        }
    }

    /// Lossy human-readable representation for display (escapes non-printable bytes).
    pub fn display_string(&self) -> String {
        if self.0.iter().all(|b| b.is_ascii_graphic()) {
            String::from_utf8_lossy(&self.0).into_owned()
        } else {
            format!(
                "{:02X} {:02X} {:02X} {:02X}",
                self.0[0], self.0[1], self.0[2], self.0[3]
            )
        }
    }

    /// True if every byte is an ASCII letter (`A-Z` or `a-z`), as required by the PNG spec.
    pub fn is_valid_ascii_name(&self) -> bool {
        self.0.iter().all(|b| b.is_ascii_alphabetic())
    }

    /// Bit 5 of byte 0 == 0 (uppercase): critical chunk required for decoding.
    pub const fn is_critical(&self) -> bool {
        (self.0[0] & 0x20) == 0
    }

    /// Bit 5 of byte 1 == 0 (uppercase): public standard PNG chunk.
    pub const fn is_public(&self) -> bool {
        (self.0[1] & 0x20) == 0
    }

    /// Bit 5 of byte 2 == 0 (uppercase): reserved bit must be uppercase in PNG 1.2 / 3rd ed.
    pub const fn is_reserved_valid(&self) -> bool {
        (self.0[2] & 0x20) == 0
    }

    /// Bit 5 of byte 3 != 0 (lowercase): safe for editors to copy even when unrecognized.
    pub const fn is_safe_to_copy(&self) -> bool {
        (self.0[3] & 0x20) != 0
    }

    pub fn category(&self) -> ChunkCategory {
        match *self {
            Self::IHDR | Self::PLTE | Self::IDAT | Self::IEND => ChunkCategory::Critical,
            Self::GAMA
            | Self::CHRM
            | Self::SRGB
            | Self::ICCP
            | Self::CICP
            | Self::MDCV
            | Self::CLLI
            | Self::SBIT
            | Self::HIST
            | Self::SPLT => ChunkCategory::Color,
            Self::TRNS | Self::BKGD => ChunkCategory::Transparency,
            Self::TEXT | Self::ZTXT | Self::ITXT | Self::EXIF => ChunkCategory::Metadata,
            Self::ACTL | Self::FCTL | Self::FDAT => ChunkCategory::Animation,
            Self::PHYS | Self::TIME | Self::OFFS | Self::PCAL | Self::SCAL => {
                ChunkCategory::Physical
            }
            _ if !self.is_public() => ChunkCategory::Private,
            _ => ChunkCategory::Unknown,
        }
    }

    pub fn plain_name_zh(&self) -> &'static str {
        match *self {
            Self::IHDR => "图像基础信息",
            Self::PLTE => "调色板",
            Self::IDAT => "压缩像素数据",
            Self::IEND => "文件结束标记",
            Self::TRNS => "透明通道映射",
            Self::GAMA => "伽马亮度曲线",
            Self::CHRM => "原色色度坐标",
            Self::SRGB => "sRGB 标准色彩",
            Self::ICCP => "ICC 色彩配置文件",
            Self::CICP => "HDR/CICP 色彩编码",
            Self::MDCV => "主控显示色彩范围",
            Self::CLLI => "HDR 内容亮度级别",
            Self::SBIT => "有效色深位数",
            Self::BKGD => "默认背景色",
            Self::HIST => "调色板使用直方图",
            Self::PHYS => "物理打印尺寸 (DPI)",
            Self::SPLT => "建议替代调色板",
            Self::TIME => "最后修改时间",
            Self::TEXT => "纯文本备注",
            Self::ZTXT => "压缩文本备注",
            Self::ITXT => "国际化文本 (UTF-8)",
            Self::EXIF => "EXIF 拍摄/软件元数据",
            Self::ACTL => "动画控制头 (APNG)",
            Self::FCTL => "动画帧参数 (APNG)",
            Self::FDAT => "动画帧像素 (APNG)",
            Self::CGBI => "Apple 私有优化头",
            Self::IDOT => "Apple 并行解码索引",
            Self::VPAG => "虚拟画布偏移",
            Self::OFFS => "图像打印偏移",
            Self::PCAL => "像素物理校准",
            Self::SCAL => "物理比例尺",
            Self::PRVW => "Fireworks 缩略图",
            _ if !self.is_public() => "软件私有数据块",
            _ => "未知扩展块",
        }
    }

    pub fn plain_name_en(&self) -> &'static str {
        match *self {
            Self::IHDR => "Image Header",
            Self::PLTE => "Color Palette",
            Self::IDAT => "Compressed Pixels",
            Self::IEND => "End of Image",
            Self::TRNS => "Transparency Table",
            Self::GAMA => "Gamma Curve",
            Self::CHRM => "Primary Chromaticities",
            Self::SRGB => "sRGB Color Space",
            Self::ICCP => "ICC Color Profile",
            Self::CICP => "HDR/CICP Color Coding",
            Self::MDCV => "Mastering Display Volume",
            Self::CLLI => "Content Light Level",
            Self::SBIT => "Significant Bits",
            Self::BKGD => "Default Background",
            Self::HIST => "Palette Histogram",
            Self::PHYS => "Physical Pixel Size (DPI)",
            Self::SPLT => "Suggested Palette",
            Self::TIME => "Last Modified Time",
            Self::TEXT => "Plain Text Note",
            Self::ZTXT => "Compressed Text Note",
            Self::ITXT => "International Text (UTF-8)",
            Self::EXIF => "EXIF Metadata",
            Self::ACTL => "Animation Control (APNG)",
            Self::FCTL => "Frame Control (APNG)",
            Self::FDAT => "Frame Pixel Data (APNG)",
            Self::CGBI => "Apple CgBI Header",
            Self::IDOT => "Apple Decode Hints",
            Self::VPAG => "Virtual Canvas Page",
            Self::OFFS => "Image Offset",
            Self::PCAL => "Pixel Calibration",
            Self::SCAL => "Physical Scale",
            Self::PRVW => "Fireworks Preview",
            _ if !self.is_public() => "Private App Chunk",
            _ => "Unknown Chunk",
        }
    }

    pub fn plain_desc_zh(&self) -> &'static str {
        match *self {
            Self::IHDR => "记录图片宽高、色深、色彩模式和交错方式，必须是 PNG 的第一个块。",
            Self::PLTE => "为索引色图片提供最多 256 种 RGB 颜色表，每个像素只需保存编号。",
            Self::IDAT => "经过行滤波与 zlib 压缩后的真实图像像素流，可拆分到多个连续 IDAT 块中。",
            Self::IEND => "标记 PNG 数据流正式结束，固定为 0 字节数据；它后面的任何内容都属于隐藏尾部数据。",
            Self::TRNS => "为索引色、灰度或 RGB 图片指定透明色或每个调色板项的透明度。",
            Self::GAMA => "告诉显示器如何校正画面明暗曲线（常见值 1/2.2 ≈ 0.45455）。",
            Self::CHRM => "定义红绿蓝三原色与白点的 CIE xy 坐标，配合 gAMA 还原精准色彩。",
            Self::SRGB => "声明图像采用标准 sRGB 色彩空间及渲染意图，优先级高于 gAMA/cHRM。",
            Self::ICCP => "嵌入压缩后的完整 ICC 色彩配置文件，保证跨屏幕色彩一致。",
            Self::CICP => "PNG 第三版规范引入的 HDR 与广色域色彩编码标识。",
            Self::MDCV => "记录 HDR 调色监视器的亮度与色域范围。",
            Self::CLLI => "记录 HDR 内容的最大亮度与平均帧亮度。",
            Self::SBIT => "记录原始图像每个通道的有效比特数。",
            Self::BKGD => "为不支持透明显示的查看器指定默认垫底背景色。",
            Self::HIST => "统计调色板中每种颜色的使用频次，便于颜色量化降色。",
            Self::PHYS => "记录每米像素数或宽高比，决定打印或高分屏上的物理尺寸（DPI）。",
            Self::SPLT => "为低色深显示设备提供推荐的减色调色板。",
            Self::TIME => "记录图片最后一次修改的 UTC 年月日时分秒，可能暴露编辑时间隐私。",
            Self::TEXT => "未压缩的 Latin-1 键值对文本，常保存作者、版权或 AI 绘图 Prompt。",
            Self::ZTXT => "使用 zlib 压缩的文本键值对，适合较长的说明或参数记录。",
            Self::ITXT => "支持 UTF-8 与可选压缩的国际化文本，ComfyUI 工作流 JSON 常存于此。",
            Self::EXIF => "嵌入标准 EXIF/TIFF 元数据，可能包含设备型号、GPS 定位或创作软件信息。",
            Self::ACTL => "声明这是一张 APNG 动图，包含总帧数与循环播放次数。",
            Self::FCTL => "定义单帧 APNG 的尺寸、位置偏移、停留时长以及合成/清除方式。",
            Self::FDAT => "存储 APNG 后续动画帧的压缩像素数据，带有严格递增的序列号。",
            Self::CGBI => "Apple Xcode/iOS 私有预处理块（非标准 PNG，会改变通道顺序与压缩方式）。",
            Self::IDOT => "Apple 写入的多线程分块解码提示数据，可安全清理以减小体积。",
            Self::VPAG => "记录图像在虚拟画布中的位置与大小（ImageMagick 等工具生成）。",
            Self::OFFS => "记录图像在打印页面上的 X/Y 偏移位置。",
            Self::PCAL => "记录科学图像像素值到物理量的映射公式。",
            Self::SCAL => "记录单个像素对应的物理宽高尺寸。",
            Self::PRVW => "Adobe Fireworks 保存的内部预览缩略图。",
            _ if !self.is_public() => "由特定软件写入的私有块，通常可安全检查或清理。",
            _ => "标准之外的自定义数据块，可通过十六进制检视器查看内容。",
        }
    }

    pub fn plain_desc_en(&self) -> &'static str {
        match *self {
            Self::IHDR => "Stores width, height, bit depth, color type, and interlacing. Must be the very first chunk.",
            Self::PLTE => "Defines up to 256 RGB palette colors for indexed images, letting each pixel store a small index.",
            Self::IDAT => "Contains scanline-filtered, zlib-compressed pixel data; may span multiple consecutive IDAT chunks.",
            Self::IEND => "Marks the official end of the PNG stream (0 bytes). Anything after IEND is hidden trailing data.",
            Self::TRNS => "Provides simple transparency for indexed, grayscale, or RGB images without a full alpha channel.",
            Self::GAMA => "Specifies image gamma brightness encoding (typically 1/2.2 ≈ 0.45455).",
            Self::CHRM => "Specifies CIE xy coordinates for RGB primaries and white point.",
            Self::SRGB => "Declares standard sRGB color space and rendering intent (overrides gAMA/cHRM).",
            Self::ICCP => "Embeds a zlib-compressed ICC color profile for accurate color management.",
            Self::CICP => "PNG 3rd Edition HDR and wide-gamut coding-independent code points.",
            Self::MDCV => "Mastering display color volume metadata for HDR PNG images.",
            Self::CLLI => "Content light level metadata for HDR PNG images.",
            Self::SBIT => "Records original significant bit depth per color channel.",
            Self::BKGD => "Suggests a default background matte color for viewers that do not render alpha.",
            Self::HIST => "Stores approximate usage frequency of each palette color.",
            Self::PHYS => "Defines intended physical pixel dimensions / DPI or pixel aspect ratio.",
            Self::SPLT => "Provides a suggested reduced palette for low-color displays.",
            Self::TIME => "Records the last modification UTC timestamp of the image.",
            Self::TEXT => "Uncompressed Latin-1 key-value text (often stores author, copyright, or AI prompts).",
            Self::ZTXT => "Zlib-compressed Latin-1 key-value text for longer annotations.",
            Self::ITXT => "UTF-8 international text with optional compression (commonly holds ComfyUI workflows).",
            Self::EXIF => "Embeds raw EXIF/TIFF metadata (camera model, software, or GPS tags).",
            Self::ACTL => "Declares an Animated PNG (APNG) with total frame count and loop count.",
            Self::FCTL => "Controls a single APNG frame's bounds, delay, dispose op, and blend op.",
            Self::FDAT => "Stores compressed pixel data for subsequent APNG animation frames.",
            Self::CGBI => "Apple private pre-processed iOS PNG header (non-standard byte order & deflate).",
            Self::IDOT => "Apple parallel-decode hint block; safe to strip for smaller files.",
            Self::VPAG => "Stores virtual canvas page geometry (used by ImageMagick/PNG tools).",
            Self::OFFS => "Specifies image offset on a printed page.",
            Self::PCAL => "Maps stored pixel values to physical measurement units.",
            Self::SCAL => "Specifies physical width and height of each pixel.",
            Self::PRVW => "Internal preview thumbnail stored by Adobe Fireworks.",
            _ if !self.is_public() => "Private application-specific chunk; usually safe to inspect or strip.",
            _ => "Unrecognized extension chunk; inspect its raw bytes in the hex inspector.",
        }
    }
}

impl fmt::Display for ChunkType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.display_string())
    }
}

impl From<[u8; 4]> for ChunkType {
    fn from(value: [u8; 4]) -> Self {
        Self(value)
    }
}

/// A single PNG chunk preserved byte-for-byte from disk or constructed in memory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PngChunk {
    pub id: ChunkId,
    pub chunk_type: ChunkType,
    pub data: Vec<u8>,
    pub crc: u32,
    pub crc_valid: bool,
    pub original_offset: usize,
}

impl PngChunk {
    /// Total serialized size in the PNG file (`4 length + 4 type + data.len() + 4 crc`).
    pub fn total_disk_len(&self) -> usize {
        12 + self.data.len()
    }

    pub fn data_len(&self) -> usize {
        self.data.len()
    }
}

/// Complete byte-exact representation of a PNG file, including invalid signatures,
/// corrupted CRCs, and hidden trailing data after `IEND`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PngDocument {
    pub signature: [u8; 8],
    pub signature_valid: bool,
    pub chunks: Vec<PngChunk>,
    pub trailing_data: Vec<u8>,
    pub next_chunk_id: u64,
}

impl PngDocument {
    /// Creates an empty PNG document with a valid signature.
    pub fn new_empty() -> Self {
        Self {
            signature: PNG_SIGNATURE,
            signature_valid: true,
            chunks: Vec::new(),
            trailing_data: Vec::new(),
            next_chunk_id: 1,
        }
    }

    /// Allocates the next unique `ChunkId` in this document.
    pub fn alloc_chunk_id(&mut self) -> ChunkId {
        let id = ChunkId(self.next_chunk_id);
        self.next_chunk_id = self.next_chunk_id.saturating_add(1);
        id
    }

    pub fn chunk_by_id(&self, id: ChunkId) -> Option<&PngChunk> {
        self.chunks.iter().find(|c| c.id == id)
    }

    pub fn chunk_by_id_mut(&mut self, id: ChunkId) -> Option<&mut PngChunk> {
        self.chunks.iter_mut().find(|c| c.id == id)
    }

    pub fn chunk_index_by_id(&self, id: ChunkId) -> Option<usize> {
        self.chunks.iter().position(|c| c.id == id)
    }

    pub fn first_chunk(&self, chunk_type: ChunkType) -> Option<&PngChunk> {
        self.chunks.iter().find(|c| c.chunk_type == chunk_type)
    }

    pub fn chunks_of_type(&self, chunk_type: ChunkType) -> impl Iterator<Item = &PngChunk> {
        self.chunks
            .iter()
            .filter(move |c| c.chunk_type == chunk_type)
    }
}

/// PNG IHDR color type values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum ColorType {
    Grayscale = 0,
    Rgb = 2,
    Indexed = 3,
    GrayscaleAlpha = 4,
    Rgba = 6,
}

impl ColorType {
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Grayscale),
            2 => Some(Self::Rgb),
            3 => Some(Self::Indexed),
            4 => Some(Self::GrayscaleAlpha),
            6 => Some(Self::Rgba),
            _ => None,
        }
    }

    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Number of samples per pixel stored in the PNG scanline.
    pub const fn channels(self) -> usize {
        match self {
            Self::Grayscale | Self::Indexed => 1,
            Self::GrayscaleAlpha => 2,
            Self::Rgb => 3,
            Self::Rgba => 4,
        }
    }

    pub const fn has_alpha(self) -> bool {
        matches!(self, Self::GrayscaleAlpha | Self::Rgba)
    }

    pub const fn uses_palette(self) -> bool {
        matches!(self, Self::Indexed)
    }

    pub const fn valid_bit_depths(self) -> &'static [u8] {
        match self {
            Self::Grayscale => &[1, 2, 4, 8, 16],
            Self::Rgb | Self::GrayscaleAlpha | Self::Rgba => &[8, 16],
            Self::Indexed => &[1, 2, 4, 8],
        }
    }

    pub fn is_valid_bit_depth(self, bit_depth: u8) -> bool {
        self.valid_bit_depths().contains(&bit_depth)
    }

    pub fn label_zh(self) -> &'static str {
        match self {
            Self::Grayscale => "灰度 (Grayscale)",
            Self::Rgb => "真彩色 (RGB)",
            Self::Indexed => "索引调色板 (Indexed)",
            Self::GrayscaleAlpha => "灰度+透明 (Gray+Alpha)",
            Self::Rgba => "真彩色+透明 (RGBA)",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::Grayscale => "Grayscale",
            Self::Rgb => "RGB",
            Self::Indexed => "Indexed Palette",
            Self::GrayscaleAlpha => "Grayscale + Alpha",
            Self::Rgba => "RGBA",
        }
    }
}

/// Parsed fields of the 13-byte `IHDR` chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct IhdrInfo {
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub color_type: ColorType,
    pub compression: u8,
    pub filter: u8,
    pub interlace: u8,
}

impl IhdrInfo {
    pub fn from_bytes(data: &[u8]) -> Result<Self, CoreError> {
        if data.len() != 13 {
            return Err(CoreError::InvalidIhdr(format!(
                "IHDR must be 13 bytes, got {}",
                data.len()
            )));
        }
        let width = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
        let height = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
        let bit_depth = data[8];
        let color_type = ColorType::from_u8(data[9]).ok_or_else(|| {
            CoreError::InvalidIhdr(format!("Invalid PNG color type: {}", data[9]))
        })?;
        let compression = data[10];
        let filter = data[11];
        let interlace = data[12];
        Ok(Self {
            width,
            height,
            bit_depth,
            color_type,
            compression,
            filter,
            interlace,
        })
    }

    pub fn to_bytes(&self) -> [u8; 13] {
        let mut out = [0u8; 13];
        out[0..4].copy_from_slice(&self.width.to_be_bytes());
        out[4..8].copy_from_slice(&self.height.to_be_bytes());
        out[8] = self.bit_depth;
        out[9] = self.color_type.as_u8();
        out[10] = self.compression;
        out[11] = self.filter;
        out[12] = self.interlace;
        out
    }

    pub const fn is_interlaced(&self) -> bool {
        self.interlace == 1
    }

    pub const fn bits_per_pixel(&self) -> usize {
        self.color_type.channels() * (self.bit_depth as usize)
    }

    /// Filter byte stride (`bpp` in PNG spec: `ceil(bits_per_pixel / 8)`, minimum 1).
    pub const fn filter_bpp(&self) -> usize {
        let bpp = self.bits_per_pixel().div_ceil(8);
        if bpp == 0 {
            1
        } else {
            bpp
        }
    }

    /// Number of raw payload bytes in one scanline of `width` pixels (excluding the 1-byte filter type).
    pub fn scanline_byte_len(&self, width: u32) -> usize {
        let total_bits = (width as usize).saturating_mul(self.bits_per_pixel());
        total_bits.div_ceil(8)
    }
}

/// Severity of a PNG specification validation finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ValidationSeverity {
    Info,
    Warning,
    Error,
}

/// Bilingual specification diagnostic attached optionally to a specific chunk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidationIssue {
    pub severity: ValidationSeverity,
    pub chunk_id: Option<ChunkId>,
    pub chunk_index: Option<usize>,
    pub code: String,
    pub message_zh: String,
    pub message_en: String,
}

impl ValidationIssue {
    pub fn new(
        severity: ValidationSeverity,
        chunk_id: Option<ChunkId>,
        chunk_index: Option<usize>,
        code: impl Into<String>,
        message_zh: impl Into<String>,
        message_en: impl Into<String>,
    ) -> Self {
        Self {
            severity,
            chunk_id,
            chunk_index,
            code: code.into(),
            message_zh: message_zh.into(),
            message_en: message_en.into(),
        }
    }
}

/// Safety guardrail level for drag-and-drop chunk reordering and raw edits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EditSafetyMode {
    /// Beginner-friendly mode: snaps dragged chunks to the nearest spec-valid slot.
    Guided,
    /// Expert mode: rejects invalid drops with a clear spec explanation.
    ExpertWarn,
    /// Glitch / forensics sandbox: permits arbitrary orderings and byte mutations.
    FreeExperiment,
}

/// Outcome of evaluating a chunk drag-and-drop move under an `EditSafetyMode`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DropRuleResult {
    pub allowed: bool,
    pub target_index: usize,
    pub snapped: bool,
    pub violation: Option<ValidationIssue>,
}

/// Decoded RGBA8 pixel buffer (`pixels.len() == width * height * 4`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RgbaImageBuffer {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl RgbaImageBuffer {
    pub fn new_transparent(width: u32, height: u32) -> Self {
        let len = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        Self {
            width,
            height,
            pixels: vec![0u8; len],
        }
    }

    pub fn from_raw(width: u32, height: u32, pixels: Vec<u8>) -> Result<Self, CoreError> {
        let expected = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        if pixels.len() != expected {
            return Err(CoreError::InvalidChunkData(format!(
                "RGBA buffer length mismatch: expected {expected}, got {}",
                pixels.len()
            )));
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    pub fn get_pixel(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        if idx + 4 <= self.pixels.len() {
            Some([
                self.pixels[idx],
                self.pixels[idx + 1],
                self.pixels[idx + 2],
                self.pixels[idx + 3],
            ])
        } else {
            None
        }
    }

    pub fn set_pixel(&mut self, x: u32, y: u32, rgba: [u8; 4]) {
        if x >= self.width || y >= self.height {
            return;
        }
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        if idx + 4 <= self.pixels.len() {
            self.pixels[idx..idx + 4].copy_from_slice(&rgba);
        }
    }

    /// Converts RGBA8 pixels to BGRA8 byte order (useful for DirectX/Metal GPU uploads).
    pub fn to_bgra_bytes(&self) -> Vec<u8> {
        let mut out = self.pixels.clone();
        for px in out.chunks_exact_mut(4) {
            px.swap(0, 2);
        }
        out
    }
}

/// Interactive channel isolation / matte preview mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ChannelView {
    Rgba,
    Red,
    Green,
    Blue,
    Alpha,
    Matte([u8; 3]),
}

/// Live preview rendering switches used by the PNG decoder and inspector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreviewOptions {
    pub apply_gamma: bool,
    pub override_gamma: Option<f32>,
    pub apply_trns: bool,
    pub apply_bkgd: bool,
    pub override_bkgd: Option<[u8; 3]>,
    pub channel: ChannelView,
    pub highlight_palette_index: Option<u8>,
    pub highlight_transparent: bool,
    /// Non-destructive mute list: chunks with IDs in this list are skipped during decode.
    #[serde(default)]
    pub disabled_chunk_ids: Vec<ChunkId>,
}

impl Default for PreviewOptions {
    fn default() -> Self {
        Self {
            apply_gamma: true,
            override_gamma: None,
            apply_trns: true,
            apply_bkgd: false,
            override_bkgd: None,
            channel: ChannelView::Rgba,
            highlight_palette_index: None,
            highlight_transparent: false,
            disabled_chunk_ids: Vec::new(),
        }
    }
}

/// Bilingual explanation of a live visual/decoding effect caused by chunk ordering or muting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrderEffectNote {
    pub title_zh: String,
    pub title_en: String,
    pub detail_zh: String,
    pub detail_en: String,
    pub is_error: bool,
    pub chunk_type: Option<ChunkType>,
}

/// Full output of decoding a `PngDocument`, including rich chunk-derived sideband metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecodeOutput {
    pub image: RgbaImageBuffer,
    pub ihdr: IhdrInfo,
    pub raw_scanline_filters: Vec<u8>,
    pub palette_indices: Option<Vec<u8>>,
    pub palette_rgb: Option<Vec<[u8; 3]>>,
    pub trns_raw: Option<Vec<u8>>,
    pub gamma: Option<f32>,
    pub bkgd_rgb: Option<[u8; 3]>,
    pub phys: Option<(u32, u32, u8)>,
    pub has_srgb: Option<u8>,
    pub has_iccp: Option<String>,
    pub warnings: Vec<String>,
    pub order_notes: Vec<OrderEffectNote>,
    pub partial_rows: Option<(u32, u32)>,
}

/// Detailed inspection info for a single pixel hovered/clicked on the canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PixelInspectorSample {
    pub x: u32,
    pub y: u32,
    pub rgba: [u8; 4],
    pub palette_index: Option<u8>,
    pub scanline_filter: Option<u8>,
}

/// Descriptor for one of LovelyPNG's built-in interactive sample PNG files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SamplePreset {
    pub id: &'static str,
    pub title_zh: &'static str,
    pub title_en: &'static str,
    pub subtitle_zh: &'static str,
    pub subtitle_en: &'static str,
    pub badge_zh: &'static str,
    pub badge_en: &'static str,
}

/// Built-in draggable preset PNG chunk templates for live experimentation and quick edits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PresetBlockKind {
    /// `gAMA = 0.65` (brighter midtone curve).
    BrighterGamma,
    /// `gAMA = 0.35` (deeper, richer midtone curve).
    DeeperGamma,
    /// `bKGD = [251, 247, 240]` (warm paper matte background).
    CreamBkgd,
    /// `bKGD = [24, 28, 36]` (dark charcoal matte background).
    CharcoalBkgd,
    /// `sRGB` (perceptual rendering intent = 0).
    StandardSrgb,
    /// `pHYs` (11811 pixels/meter ≈ 300 DPI print density).
    Print300Dpi,
    /// `tEXt` (`Comment: Created with LovelyPNG Studio`).
    WatermarkText,
}

/// Visual and bilingual metadata describing a built-in preset chunk block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PresetBlockSpec {
    pub kind: PresetBlockKind,
    pub chunk_type: ChunkType,
    pub title_zh: &'static str,
    pub title_en: &'static str,
    pub subtitle_zh: &'static str,
    pub subtitle_en: &'static str,
    pub accent_hex: u32,
}

/// Unified error type for `lovely-png-core`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CoreError {
    #[error("Input PNG byte buffer is empty")]
    EmptyInput,

    #[error("Input PNG is too short: expected at least {expected} bytes, got {actual}")]
    TooShort { expected: usize, actual: usize },

    #[error("Invalid PNG signature: {0:02X?}")]
    InvalidSignature([u8; 8]),

    #[error("PNG document does not contain an IHDR chunk")]
    MissingIhdr,

    #[error("Invalid IHDR chunk: {0}")]
    InvalidIhdr(String),

    #[error("Indexed PNG requires a PLTE palette chunk")]
    MissingPlte,

    #[error("Invalid PLTE chunk: {0}")]
    InvalidPlte(String),

    #[error("PNG document does not contain any IDAT pixel data")]
    MissingIdat,

    #[error("Failed to decompress zlib stream: {0}")]
    DecompressionFailed(String),

    #[error("Failed to compress zlib stream: {0}")]
    CompressionFailed(String),

    #[error("Invalid PNG filter type {filter} on scanline {row}")]
    InvalidFilterType { row: usize, filter: u8 },

    #[error("Unexpected decompressed scanline length: expected {expected} bytes, got {actual}")]
    InvalidScanlineLength { expected: usize, actual: usize },

    #[error("Image dimensions {width}x{height} exceed safety limit")]
    ImageTooLarge { width: u32, height: u32 },

    #[error("Chunk with ID {0} not found")]
    ChunkNotFound(ChunkId),

    #[error("Chunk index {index} out of bounds for length {len}")]
    IndexOutOfBounds { index: usize, len: usize },

    #[error("Invalid chunk data: {0}")]
    InvalidChunkData(String),

    #[error("Unknown sample preset id: {0}")]
    UnknownSamplePreset(String),

    #[error("I/O error: {0}")]
    Io(String),
}

impl From<std::io::Error> for CoreError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err.to_string())
    }
}

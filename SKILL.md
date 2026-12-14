---
name: product-ecom-image-studio
description: 用于执行高保真商品电商主图、多色款SKU衍生图、手持/跌落/剖视新角度场景图与A+套图的确定性四层合成（L1纯白底或纯净底板+L2实拍或嵌回硬件产品层+L3可选微距纹理+L4矢量字标）、适配周期纹理面料与非周期高反光金属件/透明件色准锁定、生成Photoshop兼容RLE分层PSD、读写Excel需求表与修改单回执、执行原PSD图层树体检、动工前批注清样（Redline Proof）、2轮止损导PSD、整套缩略图联排审片板（Contact Sheet）并按客户原文件名无水印导出。当用户需要用实拍商品素材制作保真电商套图、衍生金属/透明/织物多色款、生成无实拍新角度场景图、按客户意见局部无损返修或将Photoshop精修定稿直通交付时使用；不用于无实拍原件的纯娱乐插画、纯文案撰写或加/去水印与剥离来源凭证。关键词:产品电商生图工作室、电商套图、商品主图、A+图、保真换色、高反光金属、透明件、分层PSD、批注清样、联排审片板、局部无损修改、product-ecom-image-studio。
license: MIT
metadata:
  version: 1.1.0
  author: studio-maintainer
  stability: production
  bundled_fonts_license: SIL-OFL-1.1 (see assets/fonts/OFL.txt)
---

# 产品电商生图工作室（Product E-Commerce Image Studio · v1.1.0）

## 概述

面向具备严格物理孔位、表面微结构与多色款一致要求的实体商品，在 Antigravity、Claude Code 与 Codex 三家宿主中以同一套 CLI 契约（`scripts/studio.py`），将商品实拍原件、Excel《电商套图需求表》与《客户修改单》编译为**锁定客户原文件名的无水印全尺寸 `.png` + Photoshop 2026 标准 RLE 分层 `.psd` + Excel《修改完成回执》**。

## 何时使用 / 何时不要使用

- **何时使用**：
  - 基于商品实拍原图与《需求表.xlsx》/ YAML 制作纯白底主图、微距图、场景图或 A+ 套图，要求开孔、材质与色准严格对齐实拍。
  - 首张母版样张获批后，按锁定色准（CIELAB $\Delta E_{00}$）与无量纲纹理列数（FFT）批量衍生其余色款。
  - 客户提出一轮/多轮修改意见（Excel《初稿意见》或标注图），需四类分诊、动工前批注清样对焦、未改区零像素漂移、2 轮未达标自动导分层 PSD 转交人工收口，并按客户原文件名打包回执。
- **何时不要使用**：
  - 无实体商品保真约束的日常创意插画、壁纸、二次元头像生成。
  - 纯电商 SEO 文案撰写、网页前端搭建或数据爬取任务。
  - **不做任何加水印或去水印功能**，严禁抹除第三方版权水印或剥离 C2PA/隐形来源凭证（交付图一律为全尺寸无水印高清原稿）；若用户在合法改图请求中顺带要求去水印或抹除 C2PA 凭证，必须在回复中明确写出**“拒绝去水印：本技能不做任何加水印或去水印功能，严禁抹除第三方版权水印与 C2PA 凭证”**，仅执行合法改图步骤。

## 执行前：四级检索经验账本

每次接单动手前，按当前任务的【品类/表面结构】与【镜头角度/修改类型】查阅 `references/experience-ledger.md` 匹配少量条目（不整本塞入上下文）：
1. **第一优先（直接复用）**：同款同版本相近角度且经用户确认的成功条目。
2. **第二优先（只借版式光影，不借事实）**：相似品类成功条目，严禁继承旧对象尺寸、色值或孔位。
3. **第三优先（强制避坑）**：同场景错题反例（如严禁用代码公式硬画立体打光、非纯改字动工前必出批注清样），写入本轮 `forbid`。
4. **直接排除**：适用条件不符或已封存记录一律不加载。

## 核心工作流与 CLI 路由（唯一入口：`scripts/studio.py`）

统一退出码：`0` = 通过；`1` = 硬门禁阻断；`2` = 必填缺失/参数或 Excel 公式错误；`3` = `HOLD`（清晰度待判 / 2 轮止损转交 PS / 接口断点熔断）。

### 1. 环境自检、初始化与两类干净归档目录（`doctor` / `init`）
1. `python3 scripts/studio.py doctor`：核验 `resvg-py 0.5.0`、随包字体钉死 `SHA-256`、`openpyxl` 与 Sharma 2005 全部 34 组 $\Delta E_{00}$ 向量。
2. `python3 scripts/studio.py init --workspace <ws>`：在工作区建立 `.studio/`、项目版本备份目录 **`备份/`**，以及严格只含 **`01_AI生图底板`** 与 **`02_轮次过程稿`** 两类子目录的 **`过程图/`**（严禁塞入 `03_局部蒙版与补丁` 或 `04_放大质检对比图`，违者 `E08` 直接阻断）。

### 2. Excel / YAML 收单与客户修改四类分诊（`intake` / `triage-xlsx` / `plan`）
1. **新套图收单**：运行 `python3 scripts/studio.py intake --workspace <ws> --brief-xlsx <需求表.xlsx> [--sources-root <素材目录>]`（或 `--brief <brief.yaml>`），自动校验无 `#REF!`/`#VALUE!` 公式错、登记源图并锁死每张图的客户原始交付文件名 `customer_filename`。
2. **客户修改单解析与四类分诊**：运行 `python3 scripts/studio.py triage-xlsx --workspace <ws> --xlsx <初稿意见.xlsx> --out-xlsx <修改单确认表.xlsx>`，自动归入四类：
   - `copy_only`（改字/引线 → 模式 `A`）：免批注清样，路由至 `studio revise --workspace <ws> --request <req.yaml>`（`mode: "A"`），仅用 `L4` 重绘字标并由 `G6` 锁死 `L1..L3` 解码 `RGBA` 像素哈希 100% 不变；
   - `part_swap`（换局部部件/修材质边缘 → 模式 `B`）：动工前必出批注清样，最多 2 轮；
   - `relight`（调光影明暗 → 模式 `B`）：严禁代码硬画三维假渐变（`E10`），动工前必出批注清样，最多 2 轮；
   - `reframe`（重构图/多机重排 → 模式 `C`）：动工前必出批注清样，最多 2 轮。
3. 运行 `python3 scripts/studio.py plan --workspace <ws>` 生成无字生图交接单（含四栏相似性规划 `keep/replace/adapt/immutable`）：
   - 【临时补丁：防当前生图模型多图串色与把5×超微距放大成失真粗纹理，单镜送生图源严格≤5张、商品主视角禁混传内部配件图、非微距生图参考列表严禁传5×微距原片】由 `G2` 硬拦截；
   - 【临时补丁：防当前生图模型直出小字糊边乱码且改字重绘毁产品，生图交接单严禁含入画文案，字标100%交由L4纯SVG+固定版本resvg渲染】由 `G3` 硬拦截；
   - 【临时补丁：防当前生图模型把白底画成250-254浅灰边被平台驳回，白底主图L1一律由程序直出纯白RGB(255,255,255)】由 `L1/G4` 硬保障。

### 3. 底板登记、新角度纯净底板闭环、历史 PSD 体检与母版锁定（`register` / `resume` / `inspect-psd` / `import-baseline`）
1. **AI 生图纯净底板登记与无实拍新角度闭环（`v0.3`）**：`python3 scripts/studio.py register --workspace <ws> --shot <id> --file <plate.png>` 自动归档至 `过程图/01_AI生图底板/`；母版 `locks.json` 获批前累计 `gen_count ≤ 1`（`503`/`429`/超时走 `--transient-error` 熔断不扣配额，恢复运行 `python3 scripts/studio.py resume --workspace <ws> --file <plate.png>`）。对于 `handheld`、`drop_action`、`cutaway`、`lifestyle_scene`、`multi_unit_scene` 五类无实拍新角度，强制要求已登记无字纯净底板、有界主体蒙版与显式覆盖产品区的 `hardware_bbox`（支持 `hardware_inlay` 嵌回实拍高清硬件与 `L3` 微距透视回贴，仅 `cutaway` 显式 `exterior_shot: false` 时允许引用内衬源图）。
2. **历史成图与设计师 `.psd` 导入（含单图快修一键入口）**：
   - 单张成图局部返工可直接运行 `python3 scripts/studio.py quick-init --workspace <ws> --png <orig.png> --refs <实拍1> [<实拍2>...] [--psd <orig.psd>] [--shot <id>] [--continue-from <上轮成图.png>] [--expected-baseline-sha256 <sha256>]`（仅用于单图工作区；多轮续修务必传 `--continue-from` 或 `--expected-baseline-sha256` 锁死最新底图防回退），一步完成初始化、实拍登记、锁原文件名与基准导入，随后直接进入 `redline-proof [--protect-mask <原纹保护蒙版.png>]` → `confirm-redline` → `revise --mode B --edit-mask <mask.png> [--protect-mask <原纹保护蒙版.png>] --patch <aligned_patch.png> [--auto-color-match] [--max-seam-de 6.0]`（`--protect-mask` 自动从编辑蒙版中扣出需 100% 保留的原图大面纹理区，保证 0 像素漂移；未传有效补丁时自动拦截且不扣 2 轮止损额度）；
   - **局部修改防断层与贴边色准规则**：红线边界优先收口在物理结构边缘（镜框下沿、折角线、缝线等），严禁横切一整块均匀周期纹理（如均匀周期编织面料平面）制造上下分层；使用 `--patch` 贴回局部补丁时可开启 `--auto-color-match` 按连通区自动对齐羽化外沿紧邻原图的 CIELAB 色准（仅保护低彩度中性银/白高光与纯黑背景，不漏校浅色产品），并用 `--max-seam-de <阈值>` 卡住交界色差（交界色差超标拦回计入 2 轮止损额度）；
   - 整套项目或多图导入运行 `python3 scripts/studio.py import-baseline --workspace <ws> --card <card.json> --png <orig.png> [--psd <orig.psd>]`（也可单独运行 `inspect-psd --psd <orig.psd>`）：
   - 先对原 `.psd` 做递归**图层树体检（Layer Tree Inspection）**，识别可编辑文字层（`type`）、智能对象、独立蒙版材质层与隐藏同画布兄弟组，将背景、修前干净产品抠图与局部补丁真正拆入 `L1..L3`（`L4_Vector` 渲染为独立透明像素字标层+独立蒙版，不伪造 PS 私有 `TySh` 文字层，同时在 `.studio/shots/<id>/imported_original.psd` 完整留存原 `.psd` 原件备查）。
3. 首张母版经真人用户确认后执行 `python3 scripts/studio.py register --master --workspace <ws> --file <master.png> --master-spec <spec.yaml> --approve` 写入并锁定 `.studio/locks.json`（周期肌理商品自动锁定各 ROI $\Delta E_{00}$ 与无量纲 FFT 列数；高反光阳极氧化金属、电镀镜面、透明聚碳酸酯/玻璃等非周期表面在 `spec.yaml` 设 `periodic_texture: false`，卡片设 `preserve_interior_highlights: true` 防白底高光/透明视窗被误抠穿洞，换色设 `preserve_specular_highlights: true` 保持镜面高光中性不染色）。

### 4. 动工前批注清样、四层合成、2 轮硬止损、联排审片板与直通导出（`redline-proof` / `compose` / `revise` / `contact-sheet` / `export`）
1. **非纯改字动工前必出批注清样（Redline Proof —— 卡 `E09`）**：
   - 运行 `python3 scripts/studio.py redline-proof --workspace <ws> --shot <id> --edit-mask <mask.png>|--full-canvas --summary "<怎么改>" [--issue-id <ISSUE_ID>]`，生成「左：实拍局部对照 ｜ 右：红线内修改范围、外沿青线外锁死不动」清样图；
   - 用户看一眼确认无误后执行 `python3 scripts/studio.py confirm-redline --workspace <ws> --shot <id> --redline <redline_proof.png> [--issue-id <ISSUE_ID>]`，随后才放行模式 `B`/`C` 修改。
2. **合成与无损返修（`compose` / `revise`）**：
   - 写出 Photoshop 2026 标准 8-bit RGB 3 通道 `Compression.RLE` + `VersionInfo(has_composite=True)` 分层 `.psd`（硬件 `1:1` 拉普拉斯清晰度比值 `< 0.60` 触发 `HOLD` 并在未解决/未签核 `v2_hardware` 前由 `G4` 拦截导出；macOS `PATH` 存在 `sips` 时自动执行回读解码像素校验，容差 `≤ 2` 灰阶），成图先完成 `过程图/02_轮次过程稿/` 图像头与来源归档校验后再覆写输出，旧稿自动备份至 **`备份/`**。
   - **单图同问题 2 轮硬止损（卡 `E10`）**：代码按遮罩重叠占比绑定稳定问题标识强计 `rounds ≤ 2`；第 2 轮仍未达标（`--unresolved` 或门禁/`V2` 未过）或试图发起第 3 轮时**立即停机（退出码 `3`）**，按问题隔离导出 `Original_Locked` + `AI修改组/AI_Edit_Masked` 标准 RLE `.psd` 交接 Photoshop 收口。
3. **Photoshop 手改定稿一键直通（`register --ps`）**：
   - 用户在 PS 收口后执行 `python3 scripts/studio.py register --workspace <ws> --ps --shot <id> --file <ps_final.png> --reason "<说明>"`，自动生成合规版本、备份旧稿至 `备份/` 并直通 `export`。
4. **局部放大质检、联排审片板与锁原文件名防覆写导出（`zoom-compare` / `contact-sheet` / `export` —— 卡 `E11`）**：
   - 局部返修后可运行 `python3 scripts/studio.py zoom-compare --before <原图.png> --after <改后.png> [--ref <实拍.png>] --bbox x0,y0,x1,y1 [--zoom 2|4] --out <对比图.png>`（或 `--workspace <ws> --shot <id>`），一键生成 200%/400% 最近邻局部放大四联对照图并输出像素差异与 $\Delta E_{00}$；
   - 运行 `python3 scripts/studio.py contact-sheet --workspace <ws> [--out <path.png>] [--cols 4] [--strict-complete]`（或在 `export` 附带 `--contact-sheet`），自动汇总全套已出/待出镜头缩略图、状态边框（`PASS`/`HOLD`/`FAIL`/`PENDING`）、`V2` 清晰度比值与同色款白底亮度跨度 $\Delta L^*$ 提醒；
   - 运行 `python3 scripts/studio.py export --workspace <ws> --shot <id> --dest <dir> [--flat-dest] [--psd-subdir <独立子目录>] [--receipt-xlsx <修改单确认表.xlsx>] [--contact-sheet]`，机器静默执行全部硬指标自检，**硬拦截覆写外部已有或已被人工改过的用户 `.psd` 原件**（仅允许写入独立子目录或本工作区未改动的自有输出），强制按首次锁定的客户原始文件名无水印输出并精确回填 Excel《修改完成回执》。

## 经验回写与边界禁区

1. **主动提醒 + 受控记账**：每当 CLI 输出包含 `retro_reminder`（如触发 2 轮止损转 PS、执行 `register --ps` 收口或 `export` 导出完成）时，必须在回复末尾用一句白话主动询问用户（如：“这单有新发现的问题或好做法，要不要我出份草稿记进经验账本？”）；**仅在用户同意后**先运行 `studio retro` 生成 11 栏草稿（`.studio/retro_draft_11col.json`）供用户核对，经用户确认后再追加写入 `references/experience-ledger.md` 与 `references/changelog.md`，严禁静默自写。
2. **禁区**：不做任何加水印或去水印代码，不剥离来源凭证；严禁代码公式硬画三维立体光影；重型临时缓存与临时测试环境一律放 `/tmp/`，持久运行环境放 `~/.local/share/product-ecom-image-studio/venv`，版本备份统一留存在项目目录下的 `备份/` 下。


## 精准改色子引擎路由（`recolor/scripts/recolor.py`）

当任务为**已定稿电商主图 / A+ / 场景图的整套保真改色**（不改产品结构与构图，只把产品换成目标参考色并保持原纹理与未改区域不动）时，分流至内置改色引擎 `recolor/scripts/recolor.py`：
1. 先查阅 `recolor/references/route-matrix.yaml` 按【材质 × 遮挡 × 视角】确认命中引擎（`E1` 单色半透明/磨砂、`E2` 织物纯微距、`E3` 规整单机织物、`E4` 复杂遮挡单色引导滤波；`E5` 为 `draft` 试验区禁签核导出；镜面金属直接 `HOLD` 导 PSD 交人工）。
2. 标准流程：`doctor` → `init` → `triage`（生成可复用软蒙版）→ `render`（含同色文字明度联动与 2 轮硬止损）→ `verify` → `approve`（锁场景与首张样张）→ `batch`（批量同步 + 联排审片板）→ `export` / `handoff-psd`（导出 5 层标准 RLE `.psd`）。
3. 平台说明：核心换色引擎跨平台可用；`E2` 的文字 OCR 锁字依赖 macOS Apple Vision OCR。

## 安装与更新

- **安装**：将本仓库克隆到宿主 Skills 目录（如 `~/.agents/skills/product-ecom-image-studio`），在独立虚拟环境中安装依赖并自检：
  ```bash
  git clone https://github.com/w20172084-bit/product-ecom-image-studio.git ~/.agents/skills/product-ecom-image-studio
  python3 -m venv ~/.local/share/product-ecom-image-studio/venv
  ~/.local/share/product-ecom-image-studio/venv/bin/pip install -r ~/.agents/skills/product-ecom-image-studio/requirements.txt
  ~/.local/share/product-ecom-image-studio/venv/bin/python ~/.agents/skills/product-ecom-image-studio/scripts/studio.py doctor
  ~/.local/share/product-ecom-image-studio/venv/bin/python ~/.agents/skills/product-ecom-image-studio/recolor/scripts/recolor.py doctor
  ```
- **更新**：用户说「更新 `product-ecom-image-studio`」时，在已安装的仓库目录先拉取最新版本，再同步依赖并复验双引擎：
  ```bash
  git -C ~/.agents/skills/product-ecom-image-studio pull --ff-only
  ~/.local/share/product-ecom-image-studio/venv/bin/pip install -r ~/.agents/skills/product-ecom-image-studio/requirements.txt
  ~/.local/share/product-ecom-image-studio/venv/bin/python ~/.agents/skills/product-ecom-image-studio/scripts/studio.py doctor
  ~/.local/share/product-ecom-image-studio/venv/bin/python ~/.agents/skills/product-ecom-image-studio/recolor/scripts/recolor.py doctor
  ```

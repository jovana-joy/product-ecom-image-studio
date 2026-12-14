# product-ecom-image-studio｜产品电商生图工作室

![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![Hosts](https://img.shields.io/badge/Hosts-Antigravity%20%7C%20Claude%20Code%20%7C%20Codex-black.svg)

把商品实拍图做成整套电商图的 AI 生产线（Skill）。用 AI 做电商产品图，产品细节不走样——纹理和颜色保持真实，精准局部修改。

---

## 3 个使用场景

- **新单**：上传实拍 + 需求表 → 先出 1 张样张确认 → 批量出整套主图和 A+，按客户原文件名打包。
- **返修**：上传客户标注图 → 先出红线批注清样确认 → 只动红线内，其余像素锁死不动。
- **改色**：基于蒙版锁定首张目标色准（CIELAB）→ 同步衍生整套，保留原纹理与未改区域。*(注：内置 `recolor` 引擎支持多材质分诊；核心换色跨平台，文字 OCR 锁字需 macOS。)*

---

## 一句话安装与更新

- **安装**：把本仓库链接发给你的 Claude Code / Codex / Antigravity，直接说：
  > 帮我装上 `product-ecom-image-studio`
- **更新**：以后发布新版本，对你的 AI 说一句：
  > 更新 `product-ecom-image-studio`
  即可自动拉取最新版并同步依赖。

<details>
<summary>手动安装 / 更新命令（独立虚拟环境）</summary>

```bash
# 安装
git clone https://github.com/w20172084-bit/product-ecom-image-studio.git ~/.agents/skills/product-ecom-image-studio
python3 -m venv ~/.local/share/product-ecom-image-studio/venv
~/.local/share/product-ecom-image-studio/venv/bin/pip install -r ~/.agents/skills/product-ecom-image-studio/requirements.txt
~/.local/share/product-ecom-image-studio/venv/bin/python ~/.agents/skills/product-ecom-image-studio/scripts/studio.py doctor
~/.local/share/product-ecom-image-studio/venv/bin/python ~/.agents/skills/product-ecom-image-studio/recolor/scripts/recolor.py doctor

# 更新
git -C ~/.agents/skills/product-ecom-image-studio pull --ff-only
~/.local/share/product-ecom-image-studio/venv/bin/pip install -r ~/.agents/skills/product-ecom-image-studio/requirements.txt
~/.local/share/product-ecom-image-studio/venv/bin/python ~/.agents/skills/product-ecom-image-studio/scripts/studio.py doctor
~/.local/share/product-ecom-image-studio/venv/bin/python ~/.agents/skills/product-ecom-image-studio/recolor/scripts/recolor.py doctor
```

</details>

---

MIT License · 随包字体遵循 SIL-OFL-1.1（见 `assets/fonts/OFL.txt`）

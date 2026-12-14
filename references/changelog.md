# Changelog

## v1.1.0 (Open-Source Release)
- 合并精准改色双引擎（`recolor/scripts/recolor.py`），统一支持「新单 / 返修 / 改色」三大电商出图场景。
- 清理本地私有路径、商单记录与 Excel 元数据，补齐开源 `README.md`、`LICENSE`（MIT）与 `requirements.txt`。

## v1.0.3
- 新增单图快修入口 `quick-init`、原纹保护蒙版 `--protect-mask`、贴边 CIELAB 自动校色 `--auto-color-match` 与局部 200%/400% 放大对照 `zoom-compare`。
- 强化单图同问题 2 轮硬止损（`exit 3`）并自动导出标准 RLE 分层 `.psd` 转交 Photoshop 收口。

## v1.0.0
- 建立确定性四层合成（L1 底板 / L2 实拍产品 / L3 微距 / L4 矢量字标）、7 道硬门禁（G1–G7）与 Excel 需求表/回执读写闭环。

# fermi-dm-lst

*Fermi*-LAT 暗物质子晕（DM subhalo）候选体深度复核与 **LST-1 / 4-LST (CTAO-North)** 观测模拟工具包。

## 设计原则

- **分阶段推进**：先夯实数据准备层（`init`：输入暂存、按源切光子 `extract` 与半年全局 `ltcube` 构建合并），再逐步设计与实现下游分析与模拟模块。
- **双环境解耦**：核心配置、数据结构、manifest 读写与 CLI 仅依赖 Python 3.11+ 标准库，便于在 `fermi`（`fermipy` / `fermitools`）与 `lst_env`（`gammapy`）两个独立 conda 环境中以可编辑方式安装，模块之间通过标准 JSON / FITS 文件解耦。
- **文档同步**：使用 Sphinx（`furo` 主题）持续沉淀科学背景、配置约定与 API 文档。

## 项目结构

```text
fermi_dm_lst/
├── configs/
│   └── config.example.toml     # 合并的本地路径、Stage 1 参数与首批 5 个靶标模板
├── docs/                       # Sphinx 文档源码与构建脚本
├── src/fermi_dm_lst/
│   ├── config.py               # 强校验 TOML 配置加载、MET/UTC 转换与 CLI 覆盖
│   ├── cli.py                  # 统一命令行入口 (fermi-dm-lst)
│   ├── init/                   # Stage 1: weekly 扫描、按源 extract 与半年全局 ltcube
│   ├── lat/                    # Stage 2: fermipy 拟合、重定位、时变与展源（待细化）
│   ├── mwl/                    # Stage 3: 多波段星表交叉与天图叠加（待细化）
│   └── lst/                    # Stage 4: gammapy LST-1/4-LST 模拟（待细化）
└── tests/                      # 单元测试
```

## 快速开始

在目标 conda 环境（如 `fermi` 或 `lst_env`）中安装可编辑包（不改动已有 conda 依赖）：

```bash
pip install --no-build-isolation --no-deps -e .
```

复制并按本机路径修改配置文件（`configs/config.toml` 已被 `.gitignore` 忽略）：

```bash
cp configs/config.example.toml configs/config.toml
```

Stage 1 (`init`) 常用命令：

```bash
fermi-dm-lst init check -c configs/config.toml
fermi-dm-lst init stage-inputs -c configs/config.toml
fermi-dm-lst init extract -c configs/config.toml
fermi-dm-lst init ltcube -c configs/config.toml
fermi-dm-lst init all -c configs/config.toml -j 4
```

运行测试与文档构建：

```bash
pytest
make -C docs clean html
```

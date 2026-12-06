Architecture & Environment Decoupling
=====================================

Package Layout
--------------

``fermi_dm_lst`` 采用标准的 ``src/`` 布局，将流程划分为四个清晰的子包：

- ``fermi_dm_lst.init``: 数据准备层（配置解析、全局半年 ``ltcube`` 与按源光子抽取）。
- ``fermi_dm_lst.lat``: *Fermi*-LAT ``fermipy`` 全周期似然分析、高能诊断、时变与展源检验。
- ``fermi_dm_lst.mwl``: 多波段星表查询、交叉证认与天图叠加。
- ``fermi_dm_lst.lst``: ``gammapy`` LST-1 / 4-LST 观测模拟与灵敏度评估。

Dual-Environment Strategy
-------------------------

由于 ``fermipy`` / ``fermitools``（``fermi`` 环境）与 ``gammapy``（``lst_env`` 环境）依赖经常冲突，本包遵循以下解耦约定：

1. **零外部核心依赖**：包顶层、配置层与 CLI 仅依赖 Python 3.11+ 标准库（如 ``tomllib``、``argparse``、``dataclasses``）。
2. **按阶段延迟导入**：``fermipy``、``astropy``、``gammapy`` 等重依赖仅在对应子模块内部按需导入。
3. **文件接口解耦**：Stage 2（``lat``）导出标准 JSON / FITS 中间产物（SED、参数、协方差/置信区间等），Stage 4（``lst``）在独立环境中读取这些文件运行模拟。
4. **无侵入可编辑安装**：在两个 conda 环境中均使用 ``pip install --no-build-isolation --no-deps -e .`` 安装，避免覆盖 conda 已固定的科学栈版本。

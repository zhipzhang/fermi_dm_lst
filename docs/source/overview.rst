Scientific Overview & Roadmap
=============================

Research Goal
-------------

从 *Fermi*-LAT 未证认高银纬 :math:`\gamma` 射线源（4FGL-DR4 / 16 年目录 FL16Y）中筛选并深度复核银河系暗物质子晕（DM subhalo）候选体，最终评估其是否适合提交 **LST-1 / 4-LST (La Palma, CTAO-North)** 观测提案。

Key Preliminary Findings
------------------------

1. **能量窗口**：LST 能量阈值约 ``20-30 GeV``，只有硬谱且延伸至 ``>30-100 GeV`` 的高质心暗物质候选体（:math:`m_\chi \gtrsim 150\text{--}200\ \mathrm{GeV}`）适合 LST 跟进。
2. **质心漂移与 X 射线盲区**：多个北方源在 Swift-XRT 曝光为 0 s 且位于公开 eRASS1 之外；且从 4FGL（14 年）到 FL16Y（16 年）存在质心偏移，因此需要 18 年 Pass 8 独立 ``fermipy`` 重分析与高能单光子重定位。

Initial 5 Targets
-----------------

.. list-table:: 首批 5 个研究靶标（见 ``configs/config.example.toml``）
   :header-rows: 1
   :widths: 22 18 12 48

   * - FL16Y / 4FGL Name
     - RA / Dec (deg)
     - :math:`\theta_{z,\min}`
     - Role & Key Question
   * - ``FL16Y J2219.3+3227`` (``4FGL J2219.4+3229``)
     - 334.8363, +32.4651
     - 3.7°
     - 头号洁净靶标（15 星表 + SIMBAD 空白）；检验 18 年 ``>30 GeV`` 高能端是否增强
   * - ``FL16Y J1105.5-0626`` (``4FGL J1105.3-0626``)
     - 166.3809, -6.4386
     - 35.2°
     - 高能 DM 主靶标；检验 ``>10 GeV`` 光子归属中心 ``9Y-MST`` 还是东南角 ``VLASS+eRASS1``
   * - ``FL16Y J1655.6+0316`` (``4FGL J1655.6+0317``)
     - 253.9142, +3.2824
     - 25.5°
     - 稳态高显著性备选；检验高能定位是否避开南侧展源射电 AGN 并核查 2020-21 光变
   * - ``FL16Y J2124.1+1532`` (``4FGL J2124.2+1531``)
     - 321.0349, +15.5357
     - 13.2°
     - CZ25 3.1 TeV 参考源；检验 ``>10/>100 GeV`` 光子是否跳向 ``3.53'`` 外 HBL 嫌疑体
   * - ``FL16Y J1547.1-0441`` (``4FGL J1547.0-0442``)
     - 236.7862, -4.6979
     - 33.5°
     - 爆发耀变体对照组；拆分 2022 爆发态 vs 宁静态定位与 SED，检验是否锁死 ``2.08'`` 致密射电源

Phased Development Plan
-----------------------

- **Stage 0**: 初始化仓库、Python 包骨架、TOML 配置模板与 Sphinx 文档框架。
- **Stage 1 (`init`, Implemented)**: 扫描 weekly 光子并暂存输入（去重路径、拒绝重叠、对内部时间缺口发出告警）、按源并行抽取与全局 GTI 筛选（``gtselect`` / ``gtmktime``，``roicut=no``）、构建半年全局 ``ltcube`` 并合并（``gtltcube`` / ``gtltsum``），维护 ``extract_manifest.json`` 与 ``ltcube_manifest.json`` 增量断点续算。Stage 1 基于输入文件指纹（大小/纳秒修改时间及 weekly 列表摘要）与参数校验实现内容感知缓存失效：同时间窗下任意航天器/GTI/weekly 内容替换都会触发重算；当 ``tmax`` 仅向后延展且源配置一致时，``ltcube`` 可安全复用历史完整半年切片，仅重算原末尾非完整切片及新增切片并重新合并；同时通过非阻塞 ``flock`` 文件锁（``.extract.lock`` / ``.ltcube.lock``）防止并发写入冲突。
- **Stage 2 (`lat`, TBD)**: ``fermipy`` 全周期拟合、经验谱 vs DM 谱对比、高能单光子（``gtsrcprob``）与分能段重定位、半年光变与展源检验。
- **Stage 3 (`mwl`, TBD)**: 多波段星表自动交叉与高能定位/光子天图叠加。
- **Stage 4 (`lst`, TBD)**: 基于 ``gammapy`` 与真实 LST-1 / 4-LST IRF 的 20-50 h 观测模拟与拉帕尔马可见性评估。

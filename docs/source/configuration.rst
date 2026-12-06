Configuration
=============

项目使用单一合并的 TOML 配置文件 ``configs/config.toml``（从版本控制的模板 ``configs/config.example.toml`` 复制，且已在 ``.gitignore`` 中忽略）管理本地数据路径、全局分析参数、时间窗、切分粒度以及靶标列表：

- ``[paths]``：本地 ``weekly/`` 光子目录（``weekly_glob``）、合并航天器文件 ``spacecraft_file``、输出根目录 ``output_dir``，以及是否将航天器文件暂存拷贝到 ``<output_dir>/init/``（``copy_spacecraft``）。
- ``[time]``：起止时间（支持 ``"auto"``、Fermi MET 秒或 ISO-8601 UTC 字符串，以 MET 秒作为规范计算时间戳）以及半年切片宽度 ``chunk_days = 182.625``。
- ``[fermi]``：IRFs（``P8R3_SOURCE_V3``）、``evclass``、``evtype``、能段、天顶角截断 ``zmax_deg``、全局 GTI 过滤式及强制 ``roicut = false``。
- ``[extract]`` 与 ``[ltcube]``：靶标方形 ROI 宽度、切锥边距以及 ``gtltcube`` 分箱参数（``dcostheta``、``binsz_deg``、``phibins``）。
- ``[runtime]``：并行进程数 ``n_workers``、日志详细度 ``chatter`` 及强制重算开关 ``overwrite``（``--force``）。

Stage 1 增量缓存与文件锁约定：

- **抽取缓存（``extract_manifest.json``）**：记录靶标参数（不含仅用于 Stage 2 的 ``irfs``）、时间窗、航天器与 weekly 列表内容指纹；相同时间窗下输入文件或参数变更会自动失效重算。
- **全局 ``ltcube`` 缓存与向前延展（``ltcube_manifest.json``）**：首先校验证明选定的 GTI 源文件与当前时间窗、``gtmktime_filter``、``roicut=false`` 及航天器指纹一致；同一时间窗下替换航天器、GTI 文件或 ``--gti-target`` 会使全部切片失效重算；若仅向后新增 weekly 数据（``tstart`` 不变、``tend`` 增大且航天器源与 ``--gti-target`` 未变），仅复用已完成的完整半年切片（``is_full_window=true``），重算原末尾非完整切片与新增切片后重新合并 ``ltcube_full.fits``（并保留 ``init/ltcube/chunk_list.txt``）。
- **单进程排他锁**：每个靶标抽取目录（``.extract.lock``）与 ``init/ltcube/.ltcube.lock`` 均使用非阻塞 POSIX ``flock``，若检测到同目录已有另一 ``fermi-dm-lst init`` 进程运行则立即报错退出。
- ``[[targets]]``：研究靶标清单及可选靶标级覆盖参数（``roi_width_deg``、``rad_deg``、``emin_mev``、``emax_mev``）。

``config.example.toml``
-----------------------

.. literalinclude:: ../../configs/config.example.toml
   :language: toml

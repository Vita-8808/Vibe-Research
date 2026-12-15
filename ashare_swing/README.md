# A 股短线研究 · 阶段 1 日线数据

独立目录，只做抓取、清洗和核对。未接入现有双模型、交易、邮件、工作流或定时提醒。离线测试通过不代表真实数据已经验收。只有本次 `reports/acceptance.json` 中 `accepted` 为真，才可考虑下一阶段。

## 环境与运行

从 Vibe-Research 根目录进入本目录。建议独立 Python 3.12 虚拟环境，支持 Python 3.11 起。不要覆盖原工作台环境。下列命令都在本目录执行。Windows 使用虚拟环境内的 Python 代替激活命令。

```bash
cd ashare_swing
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q tests
python -m src.data_fetch --mode metadata
```

参数在 `config.yaml`。各入口支持 `--config 文件路径`，目录相对配置文件解析。首次获取用联网模式。同一截止日恢复时可在抓取命令后附加 `--cached-meta` 复用辅助表，换日须刷新。回放固定区间时请设置 `end_date`。每个数据目录只允许一个写入进程。已有大文件的环境建议留出 6 GB 以上可用空间。

### 正常路径

```bash
python -m src.data_fetch --mode full
python -m src.data_clean --mode direct
python -m src.verify --mode direct
```

先核对 AkShare 版本、函数签名和返回列。按配置依次尝试东财、BaoStock 和新浪。东财用本版本的 `stock_zh_a_hist_em`。BaoStock 复用仓库的 `sources.baostock_src`，原价标志 3，后复权标志 1。新浪用 `stock_zh_a_hist_sina`。同一股票的原价、后复权必须来自同一来源，以日期一对一合并。新浪和腾讯缺独立日涨幅列，不能用推算涨幅自证。Tushare Pro 可作另一个备选，需要另行授权并核对返回列，本阶段没有接入。

抓取使用单进程限速、指数退避、连续失败暂停。按证券、来源、复权口径分文件原子替换。重跑跳过已覆盖区间，更新最近重叠窗口与新增区间，价格修订时拦截并保留旧文件。原始接口可能在服务端返回完整历史。日线文件为断点单位，大型种子包下载中断后需重新下载。遇到缺失、限流或中断，查看 `reports/run.log`、`fetch.csv`，修复后重跑原命令。要核查单一来源的历史修订，先移走对应股票的两个缓存文件，再重取并核对。抽样调试用 `--mode sample`，仅处理固定样本，无法当作全量验收。

### 本次使用的历史备源路径

```bash
python -m src.data_fetch --mode archive
python -m src.data_clean --mode archive
python -m src.verify --mode archive
python -m src.overlap
python -m src.actions
python -m src.recheck
```

即使清洗返回 2，也可继续执行同阶段对账和诊断。清洗、验收的退出码 2 代表存在未通过的条件，程序异常需看日志。不得将它们视作交易信号或空名单。重新抓取或更改配置后务必按顺序重跑，不要使用上次报告。离线复核时，先还原原来的四份数据包，再把本轮修复增量覆盖解压到本目录，代码以当前仓库为准。直接运行下面四条命令，不要重新刷新清单。

```bash
python -m src.verify --mode archive --offline
python -m src.overlap
python -m src.actions --offline
python -m src.recheck --offline
```

从原始快照重新生成全部日线还需要下载原始 tar。

历史数据来自 [FREE_DATA_v0](https://github.com/noblechang/a-share-data/releases/tag/FREE_DATA_v0) 中的 BaoStock 原始日 K 和复权因子。下载后校验 SHA256，仅解出股票 Parquet 文件，不运行外部代码。按生效日期向前延续当日已知后复权因子，计算后复权四价。该路径生成的后复权价是推导值，须与行情软件另行对照。通达信盘后包复用仓库 `sources.astock_ported.tdx_daily_package`，按日补充观察。边界日保留两份数据交叉比对。正式历史表不追加通达信日包。

## 数据与报告

- `data/raw/aux` 保存日历、上市、退市、名称变更及指数原表。沪市退市表保留原始 STOCK_TYPE，避免将 B 股上市日归给 A 股。沪深代码前缀严格按规格配置。指数首选中证全指，覆盖不全才尝试沪深 300。
- `data/clean/calendar.parquet`、`listings.parquet`、`name_changes.parquet`、`index.parquet` 供辅助核查。日历从起始日前 120 个交易日开始，默认按北京时间 17 点 35 分保守截断。日历覆盖、指数终值和真实行情属于不同检查项。
- `data/clean/{direct,archive}/daily/六位代码.parquet` 分股票读取。字段含不复权及后复权 OHLC、成交量（手）、成交额（元）、换手率与涨幅（百分数）、复权因子、参考价、流通市值（元）、历史 ST 状态、来源和质量标记。代码按字符串处理。清洗逐股并行，默认两个进程。
- `factor = close_hfq / close`。参考价用上一个实际交易收盘价乘昨日因子除今日因子。真实停牌不打断序列，无法解释的缺日打断。首条及断点后不虚构参考价。参考价推算的百分数涨幅与上游原始涨幅比较，分母仅含两者都存在的记录。独立可比覆盖要求至少 99%，偏差超过 0.15 个百分点的比例严格低于 1%。
- 流通市值由不复权收盘价乘成交股数再除以换手率小数估计。零换手或异常换手留空。重复日全部隔离，非法四价、无成交及非交易日不进入清洗表。量增突变单独告警。不得跨 `segment` 计算滚动特征，`quality_ok=false` 行不得作为可交易信号依据。该字段通过也不代表整套数据库通过。
- `reports/*_stocks.csv` 与 `issues/` 可定位单股异常。汇总见 `*_quality.json`。核对样本与结果见 `metadata.json`、`sample_validation.csv`、`data_quality.md`、`acceptance.json`。CSV 用字符串导入代码列。
- `tdx_unverified` 独立存放不完整日包。覆盖见 `tdx_coverage.csv`。边界日全市场不复权收盘价见 `bridge.csv`，后续样本对照见 `tail_sample.csv` 和 `overlap.json`，均不代替后复权核验。

## 追溯与交叉核对

- 清单保留原始上市日期 `listed`。代码只在 `valid_from <= date < valid_until` 期间有效。空结束日期表示无已知终止日。新旧代码分别清洗，切换时重新预热。配置列明代码变更和末次交易日公告。300114 换码后的 302132 超出规格规定的前缀。
- `src.actions` 用 pytdx 1.72 读取通达信股本变迁包，以万股为单位。只取不晚于交易日的最近生效记录，冲突数据阻断沿用。分红送转配股按每十股计，用上一个交易日收盘价推算参考价。日包前收仅用于诊断，不能作为独立日涨幅。日包只对基准日原价一致或有新上市首日记录的股票建立推算序列。基准日缺历史因子时另取当时已生效的新浪因子，不回填历史库。遇到缺日停止推算。
- `src.recheck` 对中断的代码通过工作台已有的腾讯接口另抓原价和后复权。核对代码、日期、原始四价及后复权四价存在性。腾讯成交量不参与换手计算。每个代码和口径独立续传。失败代码见 `interruptions.json`。
- `data/clean/diagnostic` 下的两份表一律标记 `quality_ok=false`。详见 `reports/diagnostics.json`、`estimates_daily.csv`、`factor_diagnostics.csv`、`tdx_alerts.csv`、`anchors.csv`、`capital_control.csv` 和 `capital_exceptions.csv`。诊断程序不修改验收决定。联网更新时须按顺序重跑抓取、清洗、验收，辅助表刷新将作废旧结论。

## 本次验收与已知局限

1. 使用 AkShare 1.20.78。已取得交易日历、沪深证券表、中证全指、新浪和腾讯样本。东财日线请求未返回有效 JSON，BaoStock 直连返回 10002007。2015-07-08 至 2026-09-24 含预热期，历史备源处理 5,472 个代码、11,131,492 条日线。11,126,020 条可对照，212 条参考价告警，约 0.00191%。告警保留原始分母，避免通过过滤异常降低比例。
2. 恢复 000022、000043 和 300114 的历史身份。前两者重归属 1,622 条，后者净补 2,323 条。000022 在 2017-10-24 的收盘为 26.50 元，新浪与腾讯旧码均支持该价，001872 的回填序列为 26.48 元。前版 55 个缺口中 53 个为摘牌当日，600190 和 600656 的另两日已过最后交易日。按修订后有效期缺口为零。退市范围取决于上游清单，仍可能存在幸存者偏差。
3. 首个可用因子前的工作初值为 1，相关 316,314 行标记 `baostock_archive_unanchored`，禁止用于信号。212 条告警中 155 条位于首个可见因子日。换手原值有 14 条无效，另估股本只供核查。ST 优先取当日标志，缺失时以当日及之前已生效的深市名称变更近似，仍不明则记为未知。简称只作展示。
4. 固定种子抽主板 10、创业板 5、科创板 5。抽样限对照期开始前上市、当前可比的证券，不能验证退市股质量。从 2025-01-02 起对照新浪与腾讯。绝对价差容限 0.011 元，归一化相对误差上限 0.2%。603213 在 2025-08-20 的零量零额占位与快照停牌记录一致。两家原价及日期均 20 只通过。新浪后复权绝对价通过 5 只，相对走势通过 19 只，综合通过 4 只。腾讯综合通过 0 只。新浪因子乘原价可复现 8,402 个新浪后复权收盘价，属于同源核算，不能替代独立对照。
5. 2026-09-28 至 2026-12-14 另有 51 个交易日、266,003 行通达信价量。58 个中断代码的 1,583 条补充报价通过原始四价对照。各源后复权口径未统一，仍缺全市场独立日涨幅和直接后复权核验。近期推算与补充数据均未写入正式日线。
6. 现有快照无法证明历史发布版本与现在完全相同，股本生效日也不代表已核实的公告时间。未运行策略、收益比较或样本外回测。阶段 1 未通过。

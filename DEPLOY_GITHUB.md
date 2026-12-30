# GitHub Actions 零成本云端自动推送部署指南

将本仓库推送到你的 **GitHub 私有仓库** 后，即可脱离任何聊天软件和本地电脑，由 GitHub 官方服务器在每个工作日 **08:30（香港 / 北京时间）** 全自动完成：
1. 增量同步 A 股与汇率（Tushare Pro）+ 港美股（AkShare / yfinance）日线数据（使用 `actions/cache` 缓存本地 Parquet 仓库，后续每次仅耗时 ~40 秒）；
2. 计算最新持仓、ATR 追踪止损位、明日开盘调仓指令、核心 ETF 动量榜与卫星突破雷达；
3. 通过 Resend HTTPS API 发送排版清晰的 HTML 日报邮件至你的收件箱；
4. 自动输出摘要到 GitHub Actions Job Summary，并可选一键部署最新交互看板到 **GitHub Pages**。

---

## 5 步快速上线

### 第 1 步：确认收件箱配置
打开 [config/notify.yaml](config/notify.yaml)，默认已为你写好：
```yaml
enabled: true
to_email: "audientxxx@gmail.com"
from_email: "Quant Signal <onboarding@resend.dev>"
api_url: "https://api.resend.com/emails"
account_mode: "both"   # unified | bucketed | both
```
> 以后想换收件箱或只看双账户分池，直接改这个文件（或在 GitHub Variables 设置 `NOTIFY_EMAIL_TO`）即可。

### 第 2 步：在 GitHub 新建私有仓库并推送代码
```bash
cd quant_cross_market
git init -b main
git add .
git commit -m "init: cross-market quant framework with GitHub Actions daily email"
git remote add origin https://github.com/<你的用户名>/<仓库名>.git
git push -u origin main
```
> 项目内置 `.gitignore`，已自动屏蔽 `.venv/`、`.env*`、`data_store/` 等敏感或大文件，不会误传密钥。

### 第 3 步：在 GitHub 仓库填写 2 个加密 Secrets（所有密钥只在你自己的仓库里）
进入 GitHub 仓库 → **Settings → Secrets and variables → Actions → Secrets → New repository secret**：
- `TUSHARE_TOKEN`：你的 Tushare Pro Token
- `RESEND_API_KEY`：你在 Resend 控制台新建的 API Key（建议用 `audientxxx@gmail.com` 注册并重新生成一把新 Key）

*(可选)* 在同页面的 **Variables** 栏可配置：
- `NOTIFY_EMAIL_TO`：随时在网页端覆盖收件箱，无需改代码
- `ENABLE_GITHUB_PAGES`：设为 `true`（并在 Settings → Pages 把 Source 选为 `GitHub Actions`），每天自动发布一个专属 HTTPS 看板网址

### 第 4 步：一键手动实测发信
进入 GitHub 仓库 → **Actions → Daily Cross-Market Quant Signal → Run workflow**：
- 可直接点绿色按钮运行（也可在弹窗里临时指定测试收件箱、账户模式或切换 `akshare` / `yfinance` 数据源）。
- 约 1–2 分钟跑完后，检查 `audientxxx@gmail.com` 收件箱，并在该次运行的 **Summary** 页面直接查看纯文本清单和下载最新看板 HTML。

### 第 5 步：全自动每日运行
工作流 [.github/workflows/daily_signal.yml](.github/workflows/daily_signal.yml) 已配置：
- `cron: "30 0 * * 1-5"`（即每周一至周五 **08:30 香港 / 北京时间** 自动触发）
- 如需查看或下载最新回测对比看板，每次运行的 **Artifacts** 中都会保留 14 天最新的 `quant_dashboard.html`。

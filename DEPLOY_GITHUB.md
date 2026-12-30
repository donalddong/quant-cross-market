# GitHub Actions + GitHub Pages 一键部署指南

推送本仓库到 GitHub 后，即可零服务器全自动运行：
- **GitHub Actions**：每工作日 **08:30（香港/北京时间）** 增量同步三地行情（`actions/cache` 缓存 `data_store/`），计算持仓与 ATR 止损位并发送 HTML 日报到邮箱。
- **GitHub Pages**：每次 `git push` 或每日 08:30 自动构建独立暗/亮双主题交互看板并部署到 `https://<你的用户名>.github.io/<仓库名>/`。

---

## 3 步上线（一键推送即跑）

### 第 1 步：建仓并推送代码
- **若使用 GitHub 免费账号并需要 GitHub Pages**：请建 **Public（公开）** 仓库（GitHub Free 仅公开仓支持 Pages；所有密钥均不入库，若不想公开邮箱地址，可把 `config/notify.yaml` 里的 `to_email` 留空，改填到下面 Secrets 里的 `NOTIFY_EMAIL_TO`）。
- **若有 GitHub Pro / Team**：直接建 **Private（私有）** 仓库即可同时享受私有 Pages。

```bash
cd quant_cross_market
git remote add origin https://github.com/<你的用户名>/<仓库名>.git
git push -u origin main
```

### 第 2 步：在 GitHub 网页做 2 项一次性配置
1. **开启 GitHub Pages**：进入仓库 **Settings → Pages → Build and deployment → Source**，选择 **`GitHub Actions`**（仅此一步，无需建 `gh-pages` 分支）。
2. **添加 2 个加密 Secrets**：进入仓库 **Settings → Secrets and variables → Actions → Secrets**：
   - `TUSHARE_TOKEN`：你的 Tushare Pro Token
   - `RESEND_API_KEY`：你在 Resend 新建的 API Key（权限选 `Sending access`）
   - *(可选，公开仓库隐藏邮箱时填)* `NOTIFY_EMAIL_TO`：`audientxxx@gmail.com`

### 第 3 步：点击一次 Run workflow 立即验证
进入仓库 **Actions → Daily Cross-Market Quant Signal & Pages → Run workflow**：
- 跑完后（首次全量同步约 2 分钟，后续每日增量约 40 秒）：
  1. 邮箱收到排版完整的 HTML 日报（含动量前 10 名称、持仓止损与突破雷达）；
  2. `deploy-pages` 任务输出你的在线看板 URL，手机/电脑浏览器直接访问（自适应深色/浅色主题，支持国内及海外网络直连）。

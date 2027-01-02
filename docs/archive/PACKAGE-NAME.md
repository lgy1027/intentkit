> **历史快照** · 本文记录当时的设计或实验。当前用法见 [项目首页](../../README.md) 和 [API](../API.md)。

# 包名冲突核查记录（2026-12-14）

> 历史记录：PyPI 包名核查记录，为当时快照，不随版本更新；现状见 [PIPELINE.md](../PIPELINE.md) 与 [API.md](../API.md)。


发版前自查项：只记录现状供决策，本次不改名。

## 核查结果（PyPI JSON API，2026-12-14 查询）

| 包名 | 状态 | 占用方 | 最新版 |
|---|---|---|---|
| `intentkit` | **已被占用** | crestalnetwork/intentkit「Intent-based AI Agent Platform - Core Package」，GitHub 同名仓库约 6.5k Star；requires-python `==3.13.*` | 2.6.3 |
| `intentkit-py` | **已被占用** | Stephen-Collins-tech/intent-kit「intent classification and execution systems」 | 0.7.0 |

结论：两个最自然的名字都不可用。`pip install intentkit`
装到的是 crestalnetwork 的包，与本项目无关——README /
README.en / docs/USAGE 已改为 GitHub 安装并明示此事。

## 待决策（未定）

发布 PyPI 前需选差异化包名（导入名可与分发名不同，
如分发名加后缀、`import intentkit` 不变）。候选方向示例
（未核查可用性，决策时逐一查 PyPI）：

- 带定位后缀：`intentkit-nlu` / `intentkit-router`
- 带作者前缀：`lgy-intentkit`
- 全新名字 + 副标题突出 Intent Router / NLU 定位

在定名并发布之前，安装方式只有 GitHub / 源码两种，
文档不得出现 `pip install intentkit`。

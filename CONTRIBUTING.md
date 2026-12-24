# Contributing

感谢参与 intentkit。提交前请先读设计原则：[docs/DESIGN.md](docs/DESIGN.md)
与 [docs/DESIGN-v1.md](docs/DESIGN-v1.md)。核心约束：

- **框架场景无关**：场景差异只落在配置和数据（taxonomy / 槽位 / 风险 /
  标注集），不写每场景代码；
- **意图在内、工具在外**：工具定义不进框架，只保留可选 `tool` 引用；
- **核心零依赖**：`src/intentkit` 运行时不引入第三方包；provider 代码
  留在调用方，框架只吃 `chat_fn` 回调；
- **不静默失败**：识别不出的请求明示 fallback / unfulfilled，不猜、不吞。

## 开发

```bash
git clone https://github.com/lgy1027/intentkit.git
cd intentkit
PYTHONPATH=src python3 -m unittest discover -s tests   # 全部测试，零依赖
PYTHONPATH=src python3 examples/basic.py
# 自检闭环（可选装 dev 依赖后）：ruff 只卡 pyflakes，coverage 卡 85% 防回退；
# mypy 现状有存量错误，只看不卡门槛，修一处少一处。
pip install -e ".[dev]"
ruff check src tests
PYTHONPATH=src coverage run -m pytest tests -q && coverage report
PYTHONPATH=src mypy src/intentkit --ignore-missing-imports
```

改识别行为时请同时：

1. 加或改测试（`tests/`，unittest 风格）；
2. 跑三参照场景评估，数字变化要在 PR 里说明原因；
3. 涉及契约/state/taxonomy 格式的变更，同步更新 README 与 docs。

## 提交

- 一个 PR 做一件事，说明动机、行为变化与测试结果；
- 提交信息用祈使句，首行不超过 72 字符（如 `fix: 取消话术优先于自由文本填槽`）。

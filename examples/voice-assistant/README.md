# 语音助手参照场景

DESIGN-v1 §8 的三个参照场景之一(其余两个在 v0.2):短指令、强槽位、
多轮补槽,验证上下文机制、自由文本槽位和规则快通道。

- `intents.json`:10 个意图(播放/暂停/切歌/音量/天气/闹钟/家居开关/
  时间/新闻/闲聊),含槽位、风险、tool 引用、示例、关键词
- `dataset.jsonl`:124 条标注(中文),含 14 条 unknown、12 条带 state
  的多轮样本(补槽/取消/切换/确认)
- `run_eval.py`:规则后端评估,无外部模型依赖,可复现

```bash
PYTHONPATH=src python3 examples/voice-assistant/run_eval.py --errors
```

## 第一组数字(2026-12-13,规则后端)

```
total=124 accuracy=0.952 slot_recall=0.880 (44/50) unknown=14/14
action_accuracy=1.000 (11/11)
actions: clarify=13 execute=91 fallback=20
latency_ms p50=0.03 p95=0.05
  home_switch:   P=1.000 R=0.769
  play_music:    P=1.000 R=0.923
  query_time:    P=1.000 R=0.800
  其余 7 个意图:  P=1.000 R=1.000
  confusion: home_switch -> unknown x3
  confusion: query_time  -> unknown x2
  confusion: play_music  -> unknown x1
```

## 怎么读这组数字(别高兴太早)

**0.952 是乐观的。** 标注集和意图定义出自同一作者、同一时间,说法
天然贴着关键词写;真实用户日志的说法分布要散得多,这组数字只能当
回归基线,不能当线上预期。它的价值是:以后改定义、换后端,数字
涨跌有据可查。

6 条错误全部是 `-> unknown`,即规则没命中、走兜底,没有一条认错
意图(precision 全 1.0)。具体是关键词覆盖缺口:

- `把窗帘关上` / `开启热水器` / `开空调吧`:家居开关的说法是
  "关上/开启/开X",关键词只有"打开/关掉/关闭/开一下/关一下";
- `现在几点` / `告诉我现在的时间`:时间意图关键词是"几点了/什么时间",
  没覆盖"几点/时间";
- `我想听周杰伦`:只说歌手不说歌名,"听+歌手"不在任何关键词里。

这正是规则后端的定位:确定的指令零成本命中,长尾说法靠 LLM 主
后端补——补关键词能修这 6 条,但那是往标注集上过拟合,正确做法是
接 LLM 后端后用同一标注集对比,或从真实日志扩标注集再决定。

槽位准确率 0.880(44/50),6 个错槽位全部来自上面 3 条家居样本
(意图没识别,槽位自然全丢);意图识别对的样本,槽位全对。
action 分布 execute 91 / clarify 13 / fallback 20:clarify 主要是
缺城市、缺歌名等正常追问;fallback 20 = 14 条 unknown + 6 条漏识别。

阈值说明:规则分数(精确示例 1.0、正则 0.98、单关键词 0.86 等)
和策略阈值都是未校准的占位值,不是概率。

## 置信度校准(v0.2)

`run_eval.py` 现在附带 Platt 校准演示(`intentkit.tools.calibration`):

```
calibration (Platt a=1.782 b=0.400, predicted samples=104):
  mean confidence=0.932 accuracy_on_predicted=1.000
  ECE before=0.0681 after(in-sample)=0.0111
  ECE holdout before=0.0633 after=0.0111
```

克制地读:规则后端在这个集上**只要给出预测就从不错**
(6 条错误全是 unknown 漏识别,不进校准样本),所以校准本质是把
置信度整体往上推,ECE 变小不代表线上概率可信。机制是通的
(拟合/应用/ECE/holdout 都有),真实校准要等真实日志和会犯错的
后端(LLM)进来后再做。

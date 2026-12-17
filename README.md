# 心声之间 · KinVoice

KinVoice 是一个中文家庭沟通演练网页。想和家里聊考研、就业，或者想把谈话先停一停时，可以在「三思」里先练一轮。

## 三思怎么用

1. 选一个想练的目标，再选家人的反应，比如同意、有不同意见或继续追问。
2. 用自己的话回答模拟家长的问题。教练会标出这一句已经说清什么、还漏了什么。
3. 换种说法重练同一个问题，或者继续下一问。也可以暂停演练，之后接着练。

比如，先试一句「我想先就业」，再补上为什么想就业、这周打算做什么、什么时候愿意再聊，对照两次反馈。

除了演练，首页也可以用来倾诉、梳理想法和起草回复。偏好由你选择保存，也可以在个人空间里撤回。

## 本机启动

需要 Python 3.12。默认用本地规则运行，不需要模型权重或 API Key。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_kinvoice.py
```

在 Windows PowerShell 中用 `.venv\Scripts\Activate.ps1` 激活环境。启动后打开 <http://127.0.0.1:8770>，创建本机账号，再点「进入三思演练」。

## 项目结构

- `backend/app/ccare/`：FastAPI 接口、三思演练、个人空间及原生 JavaScript 网页。
- `backend/app/pipeline/`：支持对话的分阶段处理、检索和引用检查。
- `backend/app/kb/`：知识库的数据模型、加载和检索；仓库带有用于本机体验的精简示例。
- `configs/`：检索与对话流程配置。

三思用 LangGraph 串联情境识别、原话标记、资料检索和候选追问。账号及主动保存的偏好使用本机 SQLite。

## 测试

```bash
python -m pip install -r requirements-dev.txt
(cd backend && python -m pytest)
node --test tests/*.test.mjs
```

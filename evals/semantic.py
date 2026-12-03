"""L2 语义评测：反向生成 → 双模式答题 → 多裁判打分。

生成器与答题模型分离（qwen 反推问题、deepseek 答题），避免同一模型自洽偏差；
生成或裁判失败时案例标记执行失败，不计入通过率分母，不中断评测。
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor

GENERATE_SYSTEM_PROMPT = (
    "你是租房看房平台的用户。请根据客服的回答，反推出用户最可能提出的问题。"
    "只输出问题本身，一行以内，不要任何解释或标点装饰。"
)

ANSWER_SYSTEM_PROMPT = (
    "你是租房看房平台的客服管家。请仅依据给定资料回答用户问题；"
    "资料不足时如实说明，不要编造。"
)

JUDGE_SYSTEM_PROMPT = (
    "你是评测裁判。请从「{view}」视角，比较候选回答与参考答案，"
    "打 0~10 整数分（10=语义一致且要点齐全，0=完全无关），"
    "并给出一句打分理由。只输出 JSON：{{\"score\": 0, \"reason\": \"理由\"}}"
)

JUDGE_VIEWS = ("信息一致性", "完整性", "表述质量", "简洁性")


def _text_of(response) -> str:
    content = response.content
    if isinstance(content, str):
        return content.strip()
    return "".join(str(part) for part in content).strip()


class QuestionGenerator:
    """由金标回复反推问题；模型调用失败或输出为空返回 None（案例标记执行失败）。"""

    def __init__(self, model, model_name: str):
        self.model = model
        self.model_name = model_name

    def generate(self, answer: str) -> str | None:
        try:
            response = self.model.invoke(
                [
                    ("system", GENERATE_SYSTEM_PROMPT),
                    ("user", f"客服回答：{answer}\n\n请反推用户问题："),
                ]
            )
        except Exception:
            return None
        return _text_of(response) or None


class MockGenerator:
    """mock 确定性生成：由金标回复派生问题（无模型调用）。"""

    model_name = "mock-generator"

    def generate(self, answer: str) -> str | None:
        return f"请问：{answer[:24]}…"


class BareAnswerer:
    """裸单次调用：注入金标语料后一次 LLM 调用生成答案。"""

    def __init__(self, model, model_name: str):
        self.model = model
        self.model_name = model_name

    def answer(self, question: str, corpus: list[dict]) -> str | None:
        corpus_text = "\n\n".join(
            f"[资料 {i}] {item['text']}" for i, item in enumerate(corpus, 1)
        )
        try:
            response = self.model.invoke(
                [
                    ("system", ANSWER_SYSTEM_PROMPT),
                    ("user", f"资料：\n{corpus_text}\n\n用户问题：{question}"),
                ]
            )
        except Exception:
            return None
        return _text_of(response) or None


class MockBareAnswerer:
    """mock 确定性答题：回显注入语料首条文本（含金标回复）。"""

    model_name = "mock-answerer"

    def answer(self, question: str, corpus: list[dict]) -> str | None:
        return corpus[0]["text"] if corpus else None


class AgentAnswerer:
    """完整 agent 链路答题：经 chat 回调走真实检索与 loop；失败返回 None。"""

    model_name = "agent-pipeline"

    def __init__(self, chat):
        self._chat = chat

    async def answer(
        self, question: str, corpus=None
    ) -> tuple[str | None, list, str | None]:
        try:
            answer, sources, _cached, trace_id = await self._chat(question)
        except Exception:
            return None, [], None
        return answer or None, sources or [], trace_id


def _parse_judgement(text: str) -> dict | None:
    """从裁判输出解析 {score, reason}；格式非法返回 None（视为裁判不可用）。"""
    text = text.strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    if not isinstance(data, dict):
        return None
    score = data.get("score")
    if isinstance(score, bool):
        return None
    try:
        score = int(score)
    except (TypeError, ValueError):
        return None
    if not 0 <= score <= 10:
        return None
    reason = str(data.get("reason") or "").strip()
    if not reason:
        return None
    return {"score": score, "reason": reason}


class Judge:
    """qwen 单视角裁判：10 分制，输出分数与原因；调用失败返回 None。"""

    def __init__(self, model, model_name: str, view: str):
        self.model = model
        self.model_name = model_name
        self.view = view

    def score(self, golden: str, actual: str) -> dict | None:
        try:
            response = self.model.invoke(
                [
                    ("system", JUDGE_SYSTEM_PROMPT.format(view=self.view)),
                    ("user", f"参考答案：{golden}\n\n候选回答：{actual}"),
                ]
            )
        except Exception:
            return None
        return _parse_judgement(_text_of(response))


class MockJudge:
    """mock 确定性裁判：金标与候选互含则满分（裸调用路径成立），否则 0 分。"""

    def __init__(self, view: str):
        self.view = view
        self.model_name = "mock-judge"

    def score(self, golden: str, actual: str) -> dict | None:
        if not actual:
            return {"score": 0, "reason": "回答为空"}
        if golden in actual or actual in golden:
            return {"score": 10, "reason": "与参考答案一致"}
        return {"score": 0, "reason": "与参考答案不一致"}


def judge_all(golden: str, actual: str, judges: list, threshold: float) -> dict:
    """多裁判并行打分：全部打分成功且 ≥ 阈值才通过；任一失败标记执行失败。"""
    if not judges:
        return {"verdicts": [], "passed": False, "execution_failed": True}
    with ThreadPoolExecutor(max_workers=len(judges)) as pool:
        futures = [pool.submit(judge.score, golden, actual) for judge in judges]
        raw = [f.result() for f in futures]
    verdicts = []
    failed = False
    for judge, result in zip(judges, raw):
        if result is None:
            verdicts.append({"view": judge.view, "score": None, "reason": None})
            failed = True
        else:
            verdicts.append({"view": judge.view, **result})
    return {
        "verdicts": verdicts,
        "passed": (not failed)
        and all(v["score"] is not None and v["score"] >= threshold for v in verdicts),
        "execution_failed": failed,
    }

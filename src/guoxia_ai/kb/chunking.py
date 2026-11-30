"""三类语料切块：FAQ 只嵌问题、须知整条、政策文档按 ## 章节切块带标题前缀。

长文本硬切 600 字、相邻块重叠 50 字。
"""

from dataclasses import dataclass, field

HARD_LIMIT = 600
OVERLAP = 50


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)


def _hard_split(text: str) -> list[str]:
    if len(text) <= HARD_LIMIT:
        return [text]
    step = HARD_LIMIT - OVERLAP
    return [text[i : i + HARD_LIMIT] for i in range(0, len(text), step)]


def split_sections(content: str) -> list[tuple[str, str]]:
    """按 `## ` 行切章节，返回 (章节标题, 正文)；无标题则为单节。"""
    sections: list[tuple[str, str]] = []
    current_title = ""
    current_lines: list[str] = []
    for line in content.splitlines():
        if line.startswith("## "):
            if current_lines:
                sections.append((current_title, "\n".join(current_lines).strip()))
            current_title = line[3:].strip()
            current_lines = []
        else:
            current_lines.append(line)
    if current_lines or current_title:
        sections.append((current_title, "\n".join(current_lines).strip()))
    return [s for s in sections if s[1]] or [("", content.strip())]


def _chunk_doc(key: str, title: str, content: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    for sec_title, text in split_sections(content):
        prefix = f"《{title}》· {sec_title}" if sec_title else f"《{title}》"
        for piece in _hard_split(text):
            chunks.append(
                Chunk(
                    id=f"{key}:{len(chunks)}",
                    text=f"{prefix}\n{piece}",
                    metadata={
                        "type": "doc",
                        "key": key,
                        "title": title,
                        "section": sec_title,
                    },
                )
            )
    return chunks


def chunk_item(item: dict) -> list[Chunk]:
    item_type = item["type"]
    key = item["key"]
    if item_type == "faq":
        # FAQ 只对问题文本嵌入，答案放元数据
        return [
            Chunk(
                id=key,
                text=item["question"],
                metadata={"type": "faq", "key": key, "answer": item.get("answer", "")},
            )
        ]
    if item_type == "rule":
        title = item.get("title") or "看房须知"
        text = f"《{title}》\n{item.get('content', '')}"
        return [
            Chunk(
                id=key,
                text=text,
                metadata={"type": "rule", "key": key, "title": title},
            )
        ]
    if item_type == "doc":
        return _chunk_doc(key, item.get("title", ""), item.get("content", ""))
    raise ValueError(f"未知语料类型: {item_type}")

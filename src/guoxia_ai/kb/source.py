"""内容源客户端：经 guoxia_center 内部 REST 读取三类语料。

契约（guoxia_center 侧后续实现）：
GET {center_base_url}/api/internal/ai/knowledge?since=<水位ISO8601|空>
Header: X-Internal-Token
200 {"items": [{type: faq|rule|doc, key, question|title|content..., updated_at}],
     "deleted_keys": [source_key...], "server_time": "..."}
since 为包含式（>=），已处理条目重复下发时靠稳定 key 幂等覆盖。
"""

import logging

import httpx

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 10


class KnowledgeSource:
    def __init__(self, base_url: str, token: str, timeout: float = TIMEOUT_SECONDS):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    async def fetch(self, since: str = "") -> dict:
        url = f"{self.base_url}/api/internal/ai/knowledge"
        headers = {"X-Internal-Token": self.token}
        params = {"since": since} if since else {}
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.get(url, headers=headers, params=params)
            response.raise_for_status()
            data = response.json()
        return {
            "items": list(data.get("items") or []),
            "deleted_keys": list(data.get("deleted_keys") or []),
            "server_time": data.get("server_time", ""),
        }

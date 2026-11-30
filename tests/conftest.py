import os
import tempfile

# 在导入任何 guoxia_ai 模块前重定向数据目录，避免测试互扰与仓库污染
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="guoxia-ai-test-")

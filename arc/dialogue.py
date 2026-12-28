"""Text-only dialogue validation and local Qwen4 chat-template counting."""
import json
import subprocess
import threading
from . import download
from .hardware import RUNTIME, WIN, FLAGS, environment

COUNT = RUNTIME / ('arclume-count.exe' if WIN else 'arclume-count')
MAX_CHARS = 1_800_000


def messages(value):
    """Keep the old single-prompt API, and accept complete turns plus one user question."""
    if isinstance(value, str):
        value = [{'role': 'user', 'content': value}]
    if not isinstance(value, list) or not value or len(value) % 2 != 1:
        raise ValueError('请提供完整的历史问答和一条新问题')
    total = 0
    for i, item in enumerate(value):
        role = 'assistant' if i % 2 else 'user'
        if not isinstance(item, dict) or set(item) != {'role', 'content'} or item['role'] != role:
            raise ValueError('消息需要按用户和助手交替排列，最后一条应为用户问题')
        text = item['content']
        if not isinstance(text, str) or not text.strip():
            raise ValueError('消息内容不能为空')
        total += len(text)
        if total > MAX_CHARS:
            raise ValueError('对话超过网页文本上限，请缩短输入或新建对话')
    return value


class Counter:
    """Reuse one CPU tokenizer per web process. No prompts are written to disk."""
    def __init__(self):
        self.lock = threading.Lock()
        self.process = None
        self.closed = False

    def _stop(self):
        p, self.process = self.process, None
        if p is not None:
            try:
                p.stdin.close()
            except OSError:
                pass
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            p.stdout.close()

    def close(self):
        with self.lock:
            self.closed = True
            self._stop()

    def count(self, items):
        data = json.dumps(items, ensure_ascii=False, separators=(',', ':')).encode() + b'\n'
        with self.lock:
            if self.closed:
                raise RuntimeError('控制台已关闭')
            if not COUNT.is_file():
                raise RuntimeError('缺少分词组件，请按安装说明更新构建')
            try:
                if self.process is None or self.process.poll() is not None:
                    self._stop()
                    self.process = subprocess.Popen(
                        [str(COUNT)], cwd=download.MODELS/'bl-q4', env=environment(),
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                        creationflags=FLAGS)
                p = self.process
                p.stdin.write(data)
                p.stdin.flush()
                n = int(p.stdout.readline(32))
            except (OSError, ValueError) as exc:
                self._stop()
                raise RuntimeError('分词组件不可用，请检查主模型和编译环境') from exc
        if n < 0:
            raise ValueError('无法渲染当前对话，请检查消息内容')
        return n

"""OpenAI Chat Completions presets. Settings live on the host, clients send effort only."""
import copy
import json
import threading
import time
from .access import write_private

# Keys correspond to the DeepSeek Harness menu. The second tier uses native Qwen4 high.
LEVELS = {'off': 'none', 'low': 'low', 'medium': 'high', 'high': 'xhigh'}
ALIASES = {'none': 'off', 'off': 'off', 'false': 'off', '0': 'off', 'disabled': 'off',
           'minimal': 'low', 'low': 'low', 'medium': 'medium', 'high': 'medium',
           'xhigh': 'high', 'max': 'high', 'ultra': 'high'}


def preset(low, medium, high, temperature):
    return dict(low=low, medium=medium, high=high, temperature=temperature,
                top_p=0.95, top_k=20, reserve=1024)


FACTORY = {'fast': preset(1024, 4096, 8192, 0.7),
           'balanced': preset(2048, 8192, 16384, 1.0),
           'deep': preset(4096, 16384, 24576, 1.0)}
DEFAULT = dict(active='balanced', profiles=FACTORY)


def validate(cfg):
    if (not isinstance(cfg, dict) or set(cfg) != {'active', 'profiles'}
            or not isinstance(cfg['active'], str) or cfg['active'] not in FACTORY
            or not isinstance(cfg['profiles'], dict) or cfg['profiles'].keys() != FACTORY.keys()):
        raise ValueError('预设列表不完整')
    for v in cfg['profiles'].values():
        if not isinstance(v, dict) or v.keys() != FACTORY['balanced'].keys():
            raise ValueError('缺少思考或采样参数')
        for key in ('low', 'medium', 'high', 'top_k', 'reserve'):
            if type(v[key]) is not int:
                raise ValueError('预算、预留和 Top K 须为整数')
        if not 1 <= v['low'] <= v['medium'] <= v['high'] <= 65536:
            raise ValueError('预算须满足 1 ≤ Low ≤ Medium ≤ High ≤ 65,536')
        if not 1 <= v['top_k'] <= 512 or not 1 <= v['reserve'] <= 16384:
            raise ValueError('Top K 范围 1–512，回答预留范围 1–16,384')
        if type(v['temperature']) not in (float, int) or not 0 <= v['temperature'] <= 2:
            raise ValueError('温度范围 0–2')
        if type(v['top_p']) not in (float, int) or not 0.01 <= v['top_p'] <= 1:
            raise ValueError('Top P 范围 0.01–1')
    return copy.deepcopy(cfg)


def engine_options():
    # Enable the native closing logic but leave raw requests without a budget alone.
    # Per-request budgets from the gateway then take precedence over this table.
    return ['--thinking-budget', str(FACTORY['balanced']['high']), '--thinking-budget-table', 'default=-1']


def level_for(obj):
    kw = obj.get('chat_template_kwargs')
    kw = kw if isinstance(kw, dict) else {}
    rs = obj.get('reasoning')
    rs = rs if isinstance(rs, dict) else {}
    enabled = kw.get('enable_thinking', obj.get('enable_thinking'))
    effort = obj.get('reasoning_effort')
    if effort is None or effort == 'auto':
        effort = rs.get('effort') or kw.get('reasoning_effort')
    if enabled is False:
        return 'off'
    if effort is None:
        return 'medium' if enabled is True else None
    return ALIASES.get(str(effort).strip().lower())


class Thinking:
    def __init__(self, folder):
        self.file = folder / 'thinking.json'
        self.lock = threading.Lock()
        self.last = None
        self.config = copy.deepcopy(DEFAULT)
        self.revision = 0
        self.warning = ''
        if self.file.is_file():
            try:
                saved = json.loads(self.file.read_bytes())
                self.config = validate(saved['config'])
                self.revision = int(saved['revision'])
            except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError):
                self.warning = '无法读取预设，已暂用平衡方案。确认参数后保存可修复。'

    def info(self):
        with self.lock:
            return dict(config=self.config, revision=self.revision, factory=FACTORY,
                        levels=LEVELS, last=self.last, warning=self.warning)

    def save(self, config, revision):
        new = validate(config)
        with self.lock:
            if type(revision) is not int or revision != self.revision:
                raise ValueError('其他页面已更新预设，请刷新后再编辑')
            payload = dict(config=new, revision=self.revision+1)
            write_private(self.file, json.dumps(payload, allow_nan=False, indent=2)+'\n')
            self.config = new
            self.revision += 1
            self.warning = ''

    def apply(self, obj):
        level = level_for(obj)
        if level is None:
            return
        with self.lock:
            name = self.config['active']
            v = self.config['profiles'][name]
            rev = self.revision
        budget = 0
        if level == 'off':
            obj['enable_thinking'] = False
            obj.pop('thinking_token_budget', None)
        else:
            budget = v[level]
            requested = obj.get('thinking_token_budget')
            if requested is not None:
                if type(requested) is not int or requested < -1:
                    raise ValueError('thinking_token_budget must be an integer >= -1')
                if requested >= 0:
                    budget = min(requested, budget)
            limit = obj.get('max_completion_tokens')
            if limit is None:
                limit = obj.get('max_tokens')
            if type(limit) is int and limit > 0:
                # Reserve space for the final reply while keeping short requests useful.
                budget = min(budget, limit - min(v['reserve'], max(1, limit // 4)))
            if budget:
                obj['thinking_token_budget'] = budget
            else:
                obj['enable_thinking'] = False
                obj['reasoning_effort'] = 'none'
                obj.pop('thinking_token_budget', None)
            for field in ('temperature', 'top_p', 'top_k'):
                if obj.get(field) is None:
                    obj[field] = v[field]
        # Store no prompts, completions, IPs, credentials or arbitrary client strings.
        with self.lock:
            self.last = dict(level=level, budget=budget, profile=name, time=int(time.time()), revision=rev)


def harness_yaml(base):
    """A provider fragment without a secret or a second source of numerical budgets."""
    return f"""# Merge this provider only. Use the Models page to store a dedicated Arclume key.
- id: llm-pi-ai
  config:
    providers:
      arclume:
        displayName: Arclume
        apiKeyEnv: ARCLUME_API_KEY
        api: openai-completions
        baseURL: {base}
        reasoning: medium
        timeoutMs: 600000
        compat:
          maxTokensField: max_tokens
          supportsStore: false
          supportsDeveloperRole: false
          thinkingFormat: openai
          supportsReasoningEffort: true
          supportsThinkingTokenBudget: false
        models:
          - id: qwen4-35b-a3b
            name: Arclume Qwen4 35B A3B
            contextWindow: 262144
            maxTokens: 32768
            input: [text]
            reasoningEfforts:
              "off": "none"
              low: low
              medium: high
              high: xhigh
"""

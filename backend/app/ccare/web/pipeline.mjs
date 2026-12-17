// Pure helpers for arm selection, live progress, draft handling, and the
// demo-page technical record. Everything rendered in the technical record
// comes from response fields; missing fields stay empty.

export const ARMS = Object.freeze(['ccare', 'rag', 'mas', 'both', 'single_step']);
export const DEFAULT_ARM = 'both';

const ARM_LABELS = Object.freeze({
  ccare: '现有 C-CARE',
  rag: '检索增强',
  mas: '流程编排',
  both: '检索 + 流程编排',
  single_step: '单步对照',
});

const ROLE_LABELS = Object.freeze({ retrieval: '检索', dialogue: '对话', review: '复核' });
const ROLE_STATUS = Object.freeze({
  ok: '完成', skipped: '跳过', failed: '失败', rejected: '未通过', budget_exhausted: '预算用尽',
});
const PROVIDER_LABELS = Object.freeze({
  demo: 'demo（固定示例）',
  offline: 'offline（离线确定性）',
  remote: 'remote（外部模型）',
});
const STOP_LABELS = Object.freeze({
  verification_failed: '复核未通过（verification_failed）',
  budget_exhausted: '调用预算用尽（budget_exhausted）',
  turn_timeout: '本轮超时（turn_timeout）',
  cancelled: '已取消（cancelled）',
  provider_error: '提供方调用失败（provider_error）',
});

const clean = value => (typeof value === 'string' ? value.trim() : '');

export function parseArm(input) {
  let value = null;
  if (input instanceof URLSearchParams) {
    value = input.get('arm');
  } else if (typeof input === 'string') {
    const text = input.trim();
    if (/^[?&]?arm=/.test(text)) {
      try {
        value = new URLSearchParams(text.startsWith('?') || text.startsWith('&') ? text.slice(1) : text).get('arm');
      } catch {
        value = null;
      }
    } else {
      value = text;
    }
  }
  const arm = typeof value === 'string' ? value.trim().toLowerCase() : '';
  return ARMS.includes(arm) ? arm : DEFAULT_ARM;
}

export function armLabel(arm) {
  const code = ARMS.includes(arm) ? arm : DEFAULT_ARM;
  return { code, label: ARM_LABELS[code] };
}

export function armBadgeText(arm) {
  const { code, label } = armLabel(arm);
  return `arm：${code}（${label}）`;
}

// The backend advertises pipeline support in /ping. Until it does, the page
// still works but must not send an unknown `arm` field (the old request model
// rejects extra fields).
export function supportsArm(config) {
  if (!config || typeof config !== 'object') return false;
  if (Array.isArray(config.arms)) return config.arms.includes(DEFAULT_ARM);
  if (Array.isArray(config.progress_streams)) return config.progress_streams.includes('ccare-stream-v2');
  if (Array.isArray(config.stream_protocols)) return config.stream_protocols.includes('ccare-stream-v2');
  return typeof config.pipeline === 'string' && config.pipeline.length > 0;
}

export function supportsStreaming(config) {
  if (!config) return false;
  const protocols = ['ccare-stream-v1', 'ccare-stream-v2'];
  if (Array.isArray(config.progress_streams)) return config.progress_streams.some(value => protocols.includes(value));
  return protocols.includes(config.progress_stream);
}

export const PROGRESS_STEPS = Object.freeze([
  { key: 'understand', label: '理解你的意思' },
  { key: 'retrieval', label: '查找资料' },
  { key: 'draft', label: '起草' },
  { key: 'review', label: '复核' },
]);

export const PROGRESS_STATE_LABELS = Object.freeze({
  pending: '等待', active: '进行中', done: '完成', skipped: '跳过', failed: '未完成',
});

const ROLE_STEP = Object.freeze({ retrieval: 'retrieval', dialogue: 'draft', review: 'review' });
const STAGE_STEP = Object.freeze({ state: 'understand', generate: 'draft', rewrite: 'review', verify: 'review' });
const STEP_ORDER = Object.freeze(['understand', 'retrieval', 'draft', 'review']);

export function createProgress() {
  return { steps: PROGRESS_STEPS.map(step => ({ ...step, state: 'pending', detail: '' })) };
}

function cloneProgress(progress) {
  const source = progress?.steps?.length === PROGRESS_STEPS.length ? progress : createProgress();
  return { steps: source.steps.map(step => ({ ...step })) };
}

function stepOf(steps, key) {
  return steps.find(step => step.key === key);
}

function setStep(steps, key, state, detail = '') {
  const step = stepOf(steps, key);
  if (!step) return;
  step.state = state;
  if (detail) step.detail = clean(detail);
}

// Mark earlier steps deterministically when a later event starts: retrieval is
// the only step that can legitimately be skipped; the others must have run.
function advance(steps, key) {
  const target = STEP_ORDER.indexOf(key);
  for (let i = 0; i < target; i++) {
    const step = stepOf(steps, STEP_ORDER[i]);
    if (step && step.state !== 'done' && step.state !== 'skipped') {
      step.state = STEP_ORDER[i] === 'retrieval' ? 'skipped' : 'done';
    }
  }
}

export function applyProgressEvent(progress, event) {
  const next = cloneProgress(progress);
  if (!event || typeof event !== 'object') return next;
  const steps = next.steps;
  if (event.type === 'role') {
    const key = ROLE_STEP[event.role];
    if (!key) return next;
    if (event.status === 'started') {
      advance(steps, key);
      setStep(steps, key, 'active', event.detail);
    } else if (event.status === 'finished') {
      const current = stepOf(steps, key);
      setStep(steps, key, current?.state === 'failed' ? 'failed' : 'done', event.detail);
    }
    return next;
  }
  if (event.type === 'stage') {
    const key = STAGE_STEP[event.stage];
    if (!key) return next;
    if (event.event === 'started') {
      advance(steps, key);
      setStep(steps, key, 'active');
    } else if (event.event === 'finished') {
      setStep(steps, key, event.status === 'completed' ? 'done' : 'failed');
    }
    return next;
  }
  if (event.type === 'policy') {
    const step = stepOf(steps, 'understand');
    if (step && step.state === 'pending') step.state = 'done';
  }
  return next;
}

export function progressHint(progress) {
  const active = progress?.steps?.find(step => step.state === 'active');
  return active ? active.label : '';
}

export function isDraftReply(result) {
  if (!result || typeof result !== 'object') return false;
  const draftText = clean(result.draft_text);
  return draftText.length > 0 || result.strategy === 'draft';
}

export function draftTextOf(result, fallback = '') {
  const draftText = clean(result?.draft_text);
  return draftText || String(fallback ?? '');
}

export function formatStopReason(value) {
  if (value === null || value === undefined || value === '') return '无（正常结束）';
  return STOP_LABELS[value] || String(value);
}

function roleRows(roles) {
  if (!Array.isArray(roles)) return [];
  return roles.filter(role => role && typeof role === 'object').map(role => ({
    role: ROLE_LABELS[role.role] || clean(role.role) || '未提供',
    status: ROLE_STATUS[role.status] || clean(role.status) || '未提供',
    detail: clean(role.detail),
    policy: clean(role.policy_reason),
    elapsed: Number.isInteger(role.elapsed_ms) ? `${role.elapsed_ms} ms` : '',
    calls: Number.isInteger(role.calls) ? String(role.calls) : '',
  }));
}

export function technicalRecord(result) {
  if (!result || typeof result !== 'object') return { available: false, basic: [], roles: [] };
  const basic = [];
  const push = (label, value) => {
    if (value === null || value === undefined || value === '') return;
    basic.push({ label, value: String(value) });
  };

  if (typeof result.arm === 'string' && result.arm) push('arm', `${result.arm}（${armLabel(result.arm).label}）`);
  if (typeof result.provider_kind === 'string' && result.provider_kind) {
    push('提供方', PROVIDER_LABELS[result.provider_kind] || result.provider_kind);
  }

  const budget = result.budget && typeof result.budget === 'object' ? result.budget : null;
  if (budget && Number.isInteger(budget.used_calls)) {
    push('调用次数', Number.isInteger(budget.max_calls) ? `${budget.used_calls} / ${budget.max_calls}` : String(budget.used_calls));
  } else if (Number.isInteger(result.model_calls)) {
    push('调用次数', String(result.model_calls));
  }

  const rewrites = Number.isInteger(result.rewrites)
    ? result.rewrites
    : (budget && Number.isInteger(budget.used_rewrites) ? budget.used_rewrites : null);
  if (rewrites !== null) push('是否重写', rewrites > 0 ? `是（${rewrites} 次）` : '否');

  const retrieval = result.retrieval && typeof result.retrieval === 'object' ? result.retrieval : null;
  if (retrieval && Array.isArray(retrieval.used_ids)) {
    push('采用资料', retrieval.used_ids.filter(Boolean).join('、') || '无');
  } else if (Array.isArray(result.sources)) {
    push('采用资料', result.sources.map(source => clean(source?.id)).filter(Boolean).join('、') || '无');
  }
  if (retrieval && Array.isArray(retrieval.hit_ids)) push('检索命中', retrieval.hit_ids.filter(Boolean).join('、') || '无');

  const blocks = [];
  const citation = result.citation && typeof result.citation === 'object' ? result.citation : null;
  if (citation) {
    if (citation.ok === false) {
      const problems = Array.isArray(citation.problems) ? citation.problems.map(clean).filter(Boolean) : [];
      const invalid = Array.isArray(citation.invalid_ids) ? citation.invalid_ids.map(clean).filter(Boolean) : [];
      const forbidden = Array.isArray(citation.forbidden_hits) ? citation.forbidden_hits.map(clean).filter(Boolean) : [];
      if (problems.length) blocks.push(`引用校验未通过：${problems.join('；')}`);
      if (invalid.length) blocks.push(`无效引用：${invalid.join('、')}`);
      if (forbidden.length) blocks.push(`禁用情境命中：${forbidden.join('、')}`);
      if (!blocks.length) blocks.push('引用校验未通过');
    } else if (citation.ok === true) {
      blocks.push('引用校验通过');
    }
  }
  const roles = roleRows(result.roles);
  const hasRejection = (Array.isArray(result.roles) ? result.roles : []).some(role => role?.status === 'rejected');
  for (const role of Array.isArray(result.roles) ? result.roles : []) {
    if (role?.status !== 'rejected') continue;
    const reason = clean(role.policy_reason) || clean(role.detail);
    blocks.push(reason ? `复核未通过：${reason}` : '复核未通过');
  }
  if (citation || hasRejection) push('规则拦截', blocks.length ? [...new Set(blocks)].join('；') : '无');

  if (Object.prototype.hasOwnProperty.call(result, 'stop_reason')) push('停止原因', formatStopReason(result.stop_reason));
  if (Number.isInteger(result.elapsed_ms)) push('后端耗时', `${result.elapsed_ms} ms`);

  return { available: basic.length > 0 || roles.length > 0, basic, roles };
}
export const ROLE_TRANSCRIPT_LABELS = Object.freeze({retrieval: '检索角色', dialogue: '对话角色', review: '审核角色'});

// Render only what the backend put in role_messages: no prompt, no reasoning,
// no rejected draft. Unknown roles or empty text are dropped instead of guessed.
export function roleTranscript(result) {
  const rows = Array.isArray(result?.role_messages) ? result.role_messages : [];
  return rows
    .filter(row => row && ROLE_TRANSCRIPT_LABELS[row.role] && typeof row.text === 'string' && row.text.trim())
    .map(row => ({role: row.role, label: ROLE_TRANSCRIPT_LABELS[row.role], text: row.text.trim()}));
}

export const TRACE_STEP_LABELS = Object.freeze({
  state: '理解', policy: '策略', retrieval: '资料', dialogue: '起草', review: '审核', budget: '预算',
});

// The auditable trace always comes from response fields. Raw reasoning is only
// shown when the provider actually returned it; nothing is invented here.
export function thinkingView(result) {
  const steps = (Array.isArray(result?.decision_trace) ? result.decision_trace : [])
    .filter(row => row && TRACE_STEP_LABELS[row.step] && clean(row.detail))
    .map(row => ({step: row.step, label: TRACE_STEP_LABELS[row.step],
                  title: clean(row.title) || TRACE_STEP_LABELS[row.step], detail: clean(row.detail)}));
  const raw = (Array.isArray(result?.thinking) ? result.thinking : [])
    .filter(row => row && typeof row.text === 'string' && row.text.trim())
    .map(row => ({stage: clean(row.stage), text: row.text.trim().slice(0, 4000)}));
  return {available: steps.length > 0 || raw.length > 0, steps, raw,
          offline: result?.provider_kind === 'offline'};
}

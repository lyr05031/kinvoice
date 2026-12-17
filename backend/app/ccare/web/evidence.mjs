// Pure view-model helpers for the "查看依据" panel. No DOM access here, so the
// rendering rules can be unit-tested with node --test.

export const MISSING_REASON_TEXT = Object.freeze({
  no_match: '资料库里没有找到与这句话直接相关的条目。',
  below_threshold: '资料与本轮需求的匹配分较低，暂不引用。',
  all_filtered: '找到了条目，但按适用条件与禁用情境排除后没有可用内容。',
  not_needed: '这一轮不需要引用资料，先把注意力放在你的感受上。',
});

export const MISSING_HEADING = '暂无可核实的资料';

const REVIEW_LABELS = Object.freeze({
  source_verified: '来源与原文已核对',
  expert_reviewed: '已有专家审阅',
  unreviewed: '尚未审阅',
});

const clean = value => (typeof value === 'string' ? value.trim() : '');

export function missingReasonText(reason) {
  if (!reason) return null;
  return MISSING_REASON_TEXT[reason] || '这一轮没有可展示的来源。';
}

export function reviewStatusLabel(status) {
  return REVIEW_LABELS[status] || '审阅状态未提供';
}

export function safeHttpsUrl(value) {
  try {
    const url = new URL(String(value));
    return url.protocol === 'https:' ? url.href : null;
  } catch {
    return null;
  }
}

function stringList(value) {
  if (!Array.isArray(value)) return [];
  return value.map(clean).filter(Boolean);
}

// Turn a response SourceCard into display fields. Only fields present in the
// response are used; no publisher, title, date, or link is ever invented.
export function sourceView(source) {
  if (!source || typeof source !== 'object') return null;
  const title = clean(source.title);
  const text = clean(source.text);
  if (!title && !text) return null;
  const publisher = clean(source.publisher);
  const sourceTitle = clean(source.source_title) || clean(source.source?.title);
  const published = clean(source.published);
  const locator = clean(source.locator);
  const sourceLine = [publisher, sourceTitle, published, locator].filter(Boolean).join(' · ') || '来源信息未提供';
  const appliesTo = stringList(source.applies_to);
  const notApplicable = stringList(source.not_applicable_when);
  return {
    id: clean(source.id),
    title: title || '未命名片段',
    sourceLine,
    text,
    appliesTo: appliesTo.length ? appliesTo : ['未标注'],
    notApplicable: notApplicable.length ? notApplicable : ['未标注'],
    review: reviewStatusLabel(source.review_status),
    url: safeHttpsUrl(source.url),
  };
}

// Decide what the reply should show for its evidence: a source list, a neutral
// "no verifiable material" note, or nothing (older responses without fields).
export function evidenceView(result) {
  const hidden = { kind: 'hidden', items: [], missingReason: null, missingText: null };
  if (!result || typeof result !== 'object') return hidden;
  const sources = Array.isArray(result.sources) ? result.sources.map(sourceView).filter(Boolean) : [];
  if (sources.length) return { kind: 'sources', items: sources, missingReason: null, missingText: null };
  // Safety replies and ordinary listening do not need a materials panel; only a
  // real retrieval gap gets the neutral note.
  if (result.mode === 'safety_template') return hidden;
  const reason = result.retrieval?.missing_reason ?? result.missing_reason ?? null;
  if (!reason || reason === 'not_needed') return hidden;
  return { kind: 'missing', items: [], missingReason: reason, missingText: missingReasonText(reason) };
}

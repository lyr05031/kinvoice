import test from 'node:test';
import assert from 'node:assert/strict';
import { evidenceView, missingReasonText, reviewStatusLabel, safeHttpsUrl, MISSING_HEADING } from '../backend/app/ccare/web/evidence.mjs';
import { CORRECTION_TEMPLATE, buildCorrectionMessage, correctionPrefill, isCorrectionMessage } from '../backend/app/ccare/web/correction.mjs';
import {
  parseArm, armLabel, armBadgeText, supportsArm, supportsStreaming,
  createProgress, applyProgressEvent, progressHint, isDraftReply, draftTextOf,
  technicalRecord, formatStopReason, roleTranscript, thinkingView,
} from '../backend/app/ccare/web/pipeline.mjs';

const stepOf = (progress, key) => progress.steps.find(step => step.key === key);

const sourceCard = {
  id: 'KB-LST-001',
  title: '先确认对方是否需要建议',
  category: 'listening',
  text: '先问一句“你想让我听着，还是想一起想办法？”',
  publisher: '世界卫生组织',
  url: 'https://example.org/guide',
  published: '2023',
  locator: '第 2 章 / p.12',
  license: 'CC BY-NC-SA 3.0 IGO',
  authorization: 'public_citation',
  applies_to: ['大学生', '日常倾诉'],
  not_applicable_when: ['急性风险', '家庭暴力'],
  review_status: 'source_verified',
};

test('evidence panel shows every source field from the response', () => {
  const view = evidenceView({ sources: [sourceCard], retrieval: { missing_reason: null } });
  assert.equal(view.kind, 'sources');
  assert.equal(view.items.length, 1);
  const item = view.items[0];
  assert.equal(item.title, '先确认对方是否需要建议');
  assert.match(item.sourceLine, /世界卫生组织/);
  assert.match(item.sourceLine, /2023/);
  assert.match(item.sourceLine, /第 2 章/);
  assert.equal(item.text, sourceCard.text);
  assert.deepEqual(item.appliesTo, ['大学生', '日常倾诉']);
  assert.deepEqual(item.notApplicable, ['急性风险', '家庭暴力']);
  assert.equal(item.review, '来源与原文已核对');
  assert.equal(item.url, 'https://example.org/guide');
});

test('a non-https or missing url is never turned into a link', () => {
  assert.equal(safeHttpsUrl('http://example.org/a'), null);
  assert.equal(safeHttpsUrl('javascript:alert(1)'), null);
  assert.equal(safeHttpsUrl(''), null);
  assert.equal(safeHttpsUrl('https://example.org/a'), 'https://example.org/a');
  const view = evidenceView({ sources: [{ ...sourceCard, url: 'http://example.org/a' }] });
  assert.equal(view.items[0].url, null);
});

test('a source without publisher shows a neutral note instead of a blank line', () => {
  const item = evidenceView({ sources: [{ ...sourceCard, publisher: '', published: '', locator: '' }] }).items[0];
  assert.equal(item.sourceLine, '来源信息未提供');
  assert.equal(reviewStatusLabel('unreviewed'), '尚未审阅');
  assert.equal(reviewStatusLabel('expert_reviewed'), '已有专家审阅');
  assert.equal(reviewStatusLabel('unknown-value'), '审阅状态未提供');
});

test('missing_reason gives the heading and a reason-specific neutral note', () => {
  assert.equal(MISSING_HEADING, '暂无可核实的资料');
  for (const reason of ['no_match', 'below_threshold', 'all_filtered']) {
    const view = evidenceView({ sources: [], retrieval: { missing_reason: reason } });
    assert.equal(view.kind, 'missing');
    assert.equal(view.missingReason, reason);
    assert.ok(view.missingText.length > 0);
  }
  assert.notEqual(missingReasonText('no_match'), missingReasonText('all_filtered'));
  assert.equal(missingReasonText('not_needed'), '这一轮不需要引用资料，先把注意力放在你的感受上。');
  assert.equal(missingReasonText('unknown-reason'), '这一轮没有可展示的来源。');
  assert.equal(missingReasonText(''), null);
});

test('ordinary listening and safety replies have no evidence panel', () => {
  assert.equal(evidenceView({ retrieval: { missing_reason: 'not_needed' } }).kind, 'hidden');
  assert.equal(evidenceView({ mode: 'safety_template', retrieval: { missing_reason: 'not_needed' } }).kind, 'hidden');
  assert.equal(evidenceView({ mode: 'safety_template', sources: [sourceCard] }).kind, 'sources');
});

test('no sources and no missing reason hides the panel instead of showing an empty one', () => {
  assert.equal(evidenceView({}).kind, 'hidden');
  assert.equal(evidenceView({ sources: [{ text: '' }], retrieval: {} }).kind, 'hidden');
  assert.equal(evidenceView(null).kind, 'hidden');
  const partial = evidenceView({ sources: [{ ...sourceCard, title: '', text: '只有原文' }] });
  assert.equal(partial.kind, 'sources');
  assert.equal(partial.items[0].title, '未命名片段');
});

test('correction template keeps a trigger phrase and empty input stays empty', () => {
  assert.match(CORRECTION_TEMPLATE, /^你理解错了：/);
  assert.equal(correctionPrefill(), CORRECTION_TEMPLATE);
  assert.equal(isCorrectionMessage(CORRECTION_TEMPLATE), true);
  assert.equal(isCorrectionMessage('你误会了，我不是难过'), true);
  assert.equal(isCorrectionMessage('我没有生气'), true);
  assert.equal(isCorrectionMessage('今天天气不错'), false);
  assert.equal(buildCorrectionMessage('  只是有点累  '), '你理解错了：只是有点累');
  assert.equal(buildCorrectionMessage('我没有生气，只是累了'), '我没有生气，只是累了');
  assert.equal(buildCorrectionMessage('   '), '');
});

test('arm is parsed from the URL and defaults to both; unsupported backends are detected', () => {
  assert.equal(parseArm('?arm=ccare'), 'ccare');
  assert.equal(parseArm('?arm=rag'), 'rag');
  assert.equal(parseArm('?arm=MAS'), 'mas');
  assert.equal(parseArm('arm=single_step'), 'single_step');
  assert.equal(parseArm(new URLSearchParams('arm=both')), 'both');
  assert.equal(parseArm('?arm=bogus'), 'both');
  assert.equal(parseArm(''), 'both');
  assert.equal(parseArm(undefined), 'both');
  assert.equal(armLabel('both').label, '检索 + 流程编排');
  assert.match(armBadgeText('rag'), /rag/);
  assert.equal(supportsArm({ pipeline: 'rag-mas-1.0' }), true);
  assert.equal(supportsArm({ arms: ['ccare', 'both'] }), true);
  assert.equal(supportsArm(null), false);
  assert.equal(supportsArm({}), false);
  assert.equal(supportsStreaming({ progress_stream: 'ccare-stream-v2' }), true);
  assert.equal(supportsStreaming({ progress_stream: 'ccare-stream-v1' }), true);
  assert.equal(supportsStreaming({ progress_streams: ['ccare-stream-v1', 'ccare-stream-v2'] }), true);
  assert.equal(supportsStreaming({ progress_streams: ['ccare-stream-v1'] }), true);
  assert.equal(supportsStreaming({ progress_streams: ['something-else'] }), false);
  assert.equal(supportsStreaming({}), false);
  assert.equal(supportsArm({ progress_streams: ['ccare-stream-v1', 'ccare-stream-v2'] }), true);
  assert.equal(supportsArm({ progress_streams: ['ccare-stream-v1'] }), false);
});

test('v2 role events drive the four-step progress without inventing steps', () => {
  let progress = createProgress();
  assert.deepEqual(progress.steps.map(step => step.label), ['理解你的意思', '查找资料', '起草', '复核']);
  progress = applyProgressEvent(progress, { type: 'role', role: 'retrieval', status: 'started' });
  assert.equal(stepOf(progress, 'understand').state, 'done');
  assert.equal(stepOf(progress, 'retrieval').state, 'active');
  progress = applyProgressEvent(progress, { type: 'role', role: 'retrieval', status: 'finished', detail: '找到 2 条' });
  assert.equal(stepOf(progress, 'retrieval').state, 'done');
  assert.equal(stepOf(progress, 'retrieval').detail, '找到 2 条');
  progress = applyProgressEvent(progress, { type: 'role', role: 'dialogue', status: 'started' });
  assert.equal(stepOf(progress, 'draft').state, 'active');
  assert.equal(progressHint(progress), '起草');
  progress = applyProgressEvent(progress, { type: 'role', role: 'review', status: 'started' });
  assert.equal(stepOf(progress, 'draft').state, 'done');
  assert.equal(stepOf(progress, 'review').state, 'active');
  assert.equal(progressHint(progress), '复核');
  progress = applyProgressEvent(progress, { type: 'role', role: 'review', status: 'finished' });
  assert.equal(stepOf(progress, 'review').state, 'done');
  assert.equal(progressHint(progress), '');
});

test('ordinary listening skips retrieval; v1 stage events still advance progress', () => {
  let progress = applyProgressEvent(createProgress(), { type: 'role', role: 'dialogue', status: 'started' });
  assert.equal(stepOf(progress, 'understand').state, 'done');
  assert.equal(stepOf(progress, 'retrieval').state, 'skipped');
  assert.equal(stepOf(progress, 'draft').state, 'active');

  let v1 = applyProgressEvent(createProgress(), { type: 'stage', stage: 'state', event: 'started' });
  assert.equal(stepOf(v1, 'understand').state, 'active');
  v1 = applyProgressEvent(v1, { type: 'stage', stage: 'state', event: 'finished', status: 'completed' });
  assert.equal(stepOf(v1, 'understand').state, 'done');
  v1 = applyProgressEvent(v1, { type: 'stage', stage: 'generate', event: 'started' });
  assert.equal(stepOf(v1, 'draft').state, 'active');
  v1 = applyProgressEvent(v1, { type: 'stage', stage: 'verify', event: 'started' });
  assert.equal(stepOf(v1, 'draft').state, 'done');
  assert.equal(stepOf(v1, 'review').state, 'active');
});

test('progress updates are pure and unknown events are ignored', () => {
  const initial = createProgress();
  const next = applyProgressEvent(initial, { type: 'role', role: 'unknown', status: 'started' });
  assert.equal(initial.steps[0].state, 'pending');
  assert.equal(next.steps[0].state, 'pending');
  const after = applyProgressEvent(initial, { type: 'heartbeat' });
  assert.deepEqual(after.steps, initial.steps);
  assert.equal(stepOf(applyProgressEvent(initial, { type: 'stage', stage: 'state', event: 'finished', status: 'failed' }), 'understand').state, 'failed');
});

test('draft replies are detected and prefer draft_text over reply text', () => {
  assert.equal(isDraftReply({ strategy: 'draft' }), true);
  assert.equal(isDraftReply({ draft_text: '可编辑的一段话' }), true);
  assert.equal(isDraftReply({ strategy: 'listen', draft_text: '   ' }), false);
  assert.equal(isDraftReply(null), false);
  assert.equal(draftTextOf({ draft_text: '草稿正文' }, '回复正文'), '草稿正文');
  assert.equal(draftTextOf({ draft_text: '' }, '回复正文'), '回复正文');
});

test('technical record renders only fields the response provides', () => {
  const result = {
    arm: 'both',
    provider_kind: 'offline',
    model_calls: 3,
    rewrites: 1,
    budget: { max_calls: 6, used_calls: 3, max_rewrites: 1, used_rewrites: 1, stop_reason: 'verification_failed' },
    retrieval: { route: { needs_retrieval: true }, hit_ids: ['KB-LST-001', 'KB-BND-002'], used_ids: ['KB-LST-001'], missing_reason: null, elapsed_ms: 12 },
    citation: { ok: false, cited_ids: ['KB-XXX-001'], invalid_ids: ['KB-XXX-001'], forbidden_hits: ['家暴'], problems: ['引用不在本轮检索结果'] },
    roles: [
      { role: 'retrieval', status: 'ok', detail: '找到 2 条', policy_reason: '', elapsed_ms: 12, calls: 0 },
      { role: 'dialogue', status: 'ok', detail: '按倾听策略生成', policy_reason: '', elapsed_ms: 30, calls: 1 },
      { role: 'review', status: 'rejected', detail: '引用未通过', policy_reason: 'citation_invalid', elapsed_ms: 5, calls: 1 },
    ],
    stop_reason: 'verification_failed',
    elapsed_ms: 88,
    prompt: 'secret system prompt',
  };
  const record = technicalRecord(result);
  assert.equal(record.available, true);
  const basic = Object.fromEntries(record.basic.map(row => [row.label, row.value]));
  assert.match(basic.arm, /both/);
  assert.match(basic.提供方, /offline/);
  assert.equal(basic.调用次数, '3 / 6');
  assert.equal(basic.是否重写, '是（1 次）');
  assert.equal(basic.采用资料, 'KB-LST-001');
  assert.equal(basic.检索命中, 'KB-LST-001、KB-BND-002');
  assert.match(basic.规则拦截, /引用校验未通过/);
  assert.match(basic.规则拦截, /无效引用：KB-XXX-001/);
  assert.match(basic.规则拦截, /禁用情境命中：家暴/);
  assert.match(basic.规则拦截, /复核未通过/);
  assert.match(basic.停止原因, /verification_failed/);
  assert.equal(basic.后端耗时, '88 ms');
  assert.equal(record.roles.length, 3);
  assert.deepEqual(record.roles.map(role => role.role), ['检索', '对话', '复核']);
  assert.equal(record.roles[2].status, '未通过');
  assert.ok(!JSON.stringify(record).includes('secret system prompt'));
});

test('technical record does not invent fields that are missing', () => {
  const empty = technicalRecord({});
  assert.equal(empty.available, false);
  const armOnly = technicalRecord({ arm: 'ccare' });
  const labels = armOnly.basic.map(row => row.label);
  assert.deepEqual(labels, ['arm']);
  assert.ok(!labels.includes('是否重写'));
  assert.ok(!labels.includes('停止原因'));
  const nullStop = technicalRecord({ stop_reason: null });
  assert.equal(nullStop.basic.find(row => row.label === '停止原因').value, '无（正常结束）');
  assert.equal(formatStopReason('turn_timeout'), '本轮超时（turn_timeout）');
  assert.equal(formatStopReason('provider_error'), '提供方调用失败（provider_error）');
  assert.equal(formatStopReason(null), '无（正常结束）');
  const noCitation = technicalRecord({ roles: [{ role: 'dialogue', status: 'ok' }] });
  assert.equal(noCitation.basic.find(row => row.label === '规则拦截'), undefined);
});

test('role transcript keeps one labeled line per role and drops junk', () => {
  const result = {role_messages: [
    {role: 'retrieval', text: '我查到 2 条可核实的资料（KB-BND-001、KB-BND-002）。'},
    {role: 'dialogue', text: '我理解你想被听见。\n我听到了。'},
    {role: 'review', text: '都通过，可以发出。'},
    {role: 'unknown', text: '不应出现'},
    {role: 'review', text: '   '},
  ]};
  const rows = roleTranscript(result);
  assert.equal(rows.length, 3);
  assert.deepEqual(rows.map(row => row.role), ['retrieval', 'dialogue', 'review']);
  assert.equal(rows[1].label, '对话角色');
  assert.match(rows[1].text, /我听到了/);
});

test('role transcript is empty for old responses and single-step arms', () => {
  assert.deepEqual(roleTranscript({}), []);
  assert.deepEqual(roleTranscript(null), []);
  assert.deepEqual(roleTranscript({role_messages: []}), []);
});

test('thinking view renders the deterministic trace and labels raw provider thinking', () => {
  const view = thinkingView({provider_kind: 'offline', decision_trace: [
    {step: 'state', title: '我理解到的状态', detail: '情绪：累'},
    {step: 'review', title: '谁放行的', detail: '规则审核通过'},
    {step: 'junk', title: '不应出现', detail: 'x'},
  ], thinking: [{stage: 'generate', text: '规则替身起草：strategy=draft'}]});
  assert.equal(view.steps.length, 2);
  assert.equal(view.steps[0].label, '理解');
  assert.equal(view.raw.length, 1);
  assert.equal(view.offline, true);
});

test('thinking view stays empty when the response has neither field', () => {
  assert.equal(thinkingView({}).available, false);
  assert.deepEqual(thinkingView(null).steps, []);
});
